"""SAIL V4 Flash decode. Supports 1, 2, 4, 8 or 16 local rows.

The model owns packed weights and a single workspace. Graphs must execute
serially. Only full attention heads and FP4 indexing are supported.
"""

import logging
import subprocess

import torch

from sglang.kernels.jit.dsv4_flash_decode import DECODE_ROWS
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import is_allocation_symmetric
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.runtime_context import get_exec, get_lora, get_parallel, get_spec

logger = logging.getLogger(__name__)


def _matches(t, shape, dtype):
    return (
        isinstance(t, torch.Tensor)
        and t.shape == shape
        and t.dtype == dtype
        and t.is_contiguous()
        and t.is_cuda
        and t.device.index == torch.cuda.current_device()
    )


def _channel_fp8(op, n, k):
    s = getattr(op, "weight_scale", None)
    return (
        op.weight.ndim == 2
        and _matches(op.weight.t(), (n, k), torch.float8_e4m3fn)
        and s is not None
        and _matches(s, s.shape, torch.float32)
        and s.numel() == n
        and getattr(op, "bias", None) is None
        and getattr(op, "input_scale", None) is None
    )


def _supported(m):
    if not (
        m.attn_tp_size == 1
        and not m.is_dsv41
        and m.hidden_size == 4096
        and m.q_lora_rank == 1024
        and m.eps == 1e-6
        and m.n_local_heads == 64
        and m.head_dim == 512
        and m.n_local_groups == 8
        and m.o_lora_rank == 1024
        and m.qk_rope_head_dim == 64
        and m.wo_a_fp8
        and not m.use_mega_attention
        and _matches(m.freqs_cis, (m.freqs_cis.shape[0], 32), torch.complex64)
        and _channel_fp8(m.wo_a, 8192, 4096)
        and _channel_fp8(m.wo_b, 4096, 8192)
    ):
        return False
    if m.compress_ratio not in (4, 128):
        return True
    if not (
        m.fuse_wqa_wkv
        and m.q_head_norm
        and m.q_norm.weight.numel() == 1024
        and m.kv_norm.weight.numel() == 512
        and m.compressor.norm.weight.numel() == 512
        and _channel_fp8(m.wqkv_a, 1536, 4096)
        and _channel_fp8(m.wq_b, 32768, 1024)
    ):
        return False
    if m.compress_ratio == 128:
        return (
            m.indexer is None
            and m.compressor.ape.numel() == 128 * 512
            and _matches(m.compressor.wkv_gate.weight, (1024, 4096), torch.bfloat16)
            and _matches(m.kv_norm.weight, (512,), torch.bfloat16)
        )
    idx = m.indexer
    return (
        idx is not None
        and idx.use_fp4_indexer
        and m.compressor.ape.numel() == 8 * 512
        and idx.compressor.ape.numel() == 8 * 128
        and idx.compressor.norm.weight.numel() == 128
        and _channel_fp8(idx.wq_b, 8192, 1024)
        and _matches(m.compressor.wkv_gate.weight, (2048, 4096), torch.bfloat16)
        and _matches(idx.compressor.wkv_gate.weight, (512, 4096), torch.bfloat16)
        and _matches(idx.weights_proj.weight, (64, 4096), torch.bfloat16)
    )


def _weight_rows(op, k):
    # During reload the quantization hook may not have transposed the weights yet.
    return op.weight if op.weight.shape[1] == k else op.weight.t()


def _pack(m):
    a, q, c = m.wqkv_a, m.wq_b, m.compressor
    common = {
        "w_qkv": _weight_rows(a, 4096),
        "s_qkv": a.weight_scale,
        "gamma": m.q_norm.weight.float().contiguous(),
        "freqs": torch.view_as_real(m.freqs_cis).flatten(1),
        "main_norm": c.norm.weight.float().contiguous(),
        "main_ape": c.ape.float().contiguous(),
    }
    if m.compress_ratio == 128:
        return dict(
            common,
            w_qb=_weight_rows(q, 1024),
            w_compress=c.wkv_gate.weight,
            s_qb=q.weight_scale,
            win_norm=m.kv_norm.weight,
        )
    idx = m.indexer
    iq = idx.wq_b
    return dict(
        common,
        w_query=torch.cat((_weight_rows(iq, 1024), _weight_rows(q, 1024))),
        s_query=torch.cat((iq.weight_scale.flatten(), q.weight_scale.flatten())),
        w_compress=torch.cat(
            (c.wkv_gate.weight, idx.compressor.wkv_gate.weight, idx.weights_proj.weight)
        ),
        win_norm=m.kv_norm.weight.float().contiguous(),
        index_norm=idx.compressor.norm.weight.float().contiguous(),
        index_ape=idx.compressor.ape.float().contiguous(),
    )


@torch.no_grad()
def maybe_init_flash_decode(layers):
    # One workspace is shared by serial, full-graph decode steps.
    parallel = get_parallel()
    if (
        len(layers) != 43
        or parallel.attn_dp_size != 8
        or parallel.tp_size != 8
        or parallel.pp_size != 1
        or get_spec().speculative_algorithm is not None
        or get_lora().enable_lora
        or get_exec().features.enable_memory_saver
        or get_exec().overlap.enable_two_batch_overlap
        or get_exec().deterministic.enable_deterministic_inference
        or not check_cuda_graph_backend(Phase.DECODE, Backend.FULL)
        or not envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
        or not envs.SGLANG_SAIL_DEEPGEMM_DENSE.get()
        or envs.SGLANG_OPT_USE_ONLINE_COMPRESS.get()
    ):
        return None

    from sglang.srt.layers.attention.dsv4.unified_kv_gate import is_unified_kv_triton

    if (
        is_unified_kv_triton()
        or torch.cuda.get_device_capability() != (8, 9)
        or torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        != 39
    ):
        return None

    attention = [layer.self_attn for layer in layers]
    for i, m in enumerate(attention):
        ratio = 0 if i < 2 else (4 if i % 2 == 0 else 128)
        if m.layer_id != i or m.compress_ratio != ratio or not _supported(m):
            return None
    try:
        state = DecodeState(attention)
    except (ImportError, OSError, subprocess.CalledProcessError) as exc:
        logger.warning(
            "Cannot build DeepSeek V4 Flash decode kernels, using standard decode. %s",
            exc,
        )
        return None
    for m in attention:
        m.flash_decode = state
    return state


def _decode(fb, x, pos, shape):
    return (
        fb.forward_mode.is_decode()
        and _matches(x, shape, torch.bfloat16)
        and _matches(pos, (shape[0],), torch.int64)
        and torch.cuda.is_current_stream_capturing()
    )


def _valid_locations(plan, rows, *locations):
    # DecodePlan is four int32 fields, exposed by the JIT as raw bytes.
    return (
        _matches(plan, (rows, 16), torch.uint8)
        or _matches(plan, (rows, 4), torch.int32)
    ) and all(
        isinstance(t, torch.Tensor)
        and t.dtype in (torch.int32, torch.int64)
        and t.numel() == rows
        and _matches(t, t.shape, t.dtype)
        for t in locations
    )


def _valid_pages(t, page_bytes):
    return (
        t.ndim >= 2
        and t.stride(0) * t.element_size() == page_bytes
        and _matches(t, t.shape, t.dtype)
    )


class DecodeState:
    def __init__(self, layers):
        from sglang.kernels.ops.attention.dsv4.flash_decode import DecodeWorkspace

        self.ops = DecodeWorkspace()
        self.packed = {
            m.layer_id: _pack(m) for m in layers if m.compress_ratio in (4, 128)
        }
        self.metadata = {}

    @torch.no_grad()
    def refresh(self, m):
        # Captured graphs keep the original pointers across weight updates.
        if m.layer_id in self.packed:
            for name, value in _pack(m).items():
                target = self.packed[m.layer_id][name]
                if target.data_ptr() != value.data_ptr():
                    target.copy_(value.view_as(target))

    def project(self, m, x, pos, fb):
        rows = x.shape[0]
        if rows not in DECODE_ROWS or not _decode(fb, x, pos, (rows, 64, 512)):
            return None
        wa, sa, _ = m._get_wo_a_channel_einsum_args(8, 1024, 4096)
        return self.ops.project(
            x, pos, m.freqs_cis, wa, sa, m.wo_b.weight.t(), m.wo_b.weight_scale
        )

    def prepare(self, m, x, pos, fb, b):
        i = m.layer_id
        n = x.shape[0]
        if (
            i not in self.packed
            or n not in DECODE_ROWS
            or not _decode(fb, x, pos, (n, 4096))
        ):
            return None
        pool = b.token_to_kv_pool
        ratio = m.compress_ratio
        if i in (2, 3):
            self.metadata.pop(ratio, None)
        if (
            pool.request_window is not None
            or pool.uniform_fp8
            or b.pre_kv_store_hook is not None
            or pool.get_swa_key_page_size() != 256
            or pool.get_extra_key_page_size(i) != 256 // ratio
            or hasattr(pool.layer_mapping[i][2], "translate_loc_to_hisparse_device")
        ):
            return None
        main = pool.get_extra_key_buffer(i)
        window = pool.get_swa_key_buffer_radix(i)
        state = m.compressor.get_state_pool(b).kv_score_buffer.kv_score
        if (
            not _valid_pages(main, 37440 if ratio == 4 else 1728)
            or not _valid_pages(window, 149760)
            or not _matches(state, state.shape, torch.float32)
            or state.shape[-1] != (2048 if ratio == 4 else 1024)
        ):
            return None
        if ratio == 4:
            im = b.forward_metadata.indexer_metadata
            cm = b.forward_metadata.core_metadata
            if (
                pool.get_index_k_page_size(4) != 64
                or not b.enable_deepseek_v4_fp4_indexer
                or im is None
                or im.compressed_page_size != 64
                or not _matches(im.request_indices, (n,), torch.int32)
                or isinstance(im.deep_gemm_metadata, list)
                or cm.c4_sparse_raw_indices is not None
            ):
                return None
            lens, table, out = (
                im.compressed_seq_lens,
                im.page_table,
                cm.c4_sparse_page_indices,
            )
            index = pool.get_index_k_with_scale_buffer(i)
            istate = m.indexer.compressor.get_state_pool(b).kv_score_buffer.kv_score
            if (
                not _valid_pages(index, 4352)
                or not _matches(istate, istate.shape, torch.float32)
                or istate.shape[-1] != 512
                or not _matches(out, (n, 512), torch.int32)
                or not _matches(lens, lens.shape, torch.int32)
                or lens.numel() != n
                or not _matches(table, table.shape, torch.int32)
                or table.ndim != 2
                or table.shape[0] != n
            ):
                return None
        plan = getattr(b._get_paged_compress_metadata(ratio), "plan_d", None)
        dst = b._get_out_loc(ratio)
        swa = b.get_swa_out_cache_loc(fb)
        if not _valid_locations(plan, n, dst, swa, fb.out_cache_loc):
            return None
        plan = plan.view(torch.int32).view(n, 4)
        dst, swa = dst.view(n), swa.view(n)
        # Reuse the masked locations across layers of the same ratio. Padded graph rows must
        # not update the compression state or write to either KV pool.
        key = (
            n,
            plan.data_ptr(),
            dst.data_ptr(),
            swa.data_ptr(),
            fb.out_cache_loc.data_ptr(),
        )
        first = i in (2, 3)
        if first:
            live = fb.out_cache_loc.view(n) != 0
            p = torch.where(live[:, None], plan, -1)
            loc = torch.where(live, dst, -1)
            self.metadata[ratio] = (
                key,
                p,
                p[:, 1].contiguous(),
                loc.int() if ratio == 4 else loc.long(),
                torch.where(live, swa, -1).int(),
            )
        if ratio not in self.metadata or key != self.metadata[ratio][0]:
            return None
        _, p, rows, loc, sw = self.metadata[ratio]
        d = dict(
            self.packed[i],
            hidden=x,
            main_cache=main.view(torch.uint8),
            swa_cache=window.view(torch.uint8),
            swa_dst=sw,
            plan=p,
            state_rows=rows,
            dst=loc,
            positions=pos,
            main_state=state,
        )
        if ratio == 128:
            return self.ops.prepare_c128(d, m.freqs_cis, m.alt_streams[0])
        d.update(
            index_state=istate,
            index_cache=index.view(torch.uint8),
        )
        from sglang.srt.layers.attention.mqa_logits_utils import sail_paged_mqa_logits

        def score(q, cache, weights):
            return sail_paged_mqa_logits(
                q,
                cache,
                weights,
                lens,
                table,
                im.deep_gemm_metadata,
                im.max_compressed_seq_len,
                indices=im.request_indices,
            )

        return self.ops.prepare_c4(d, lens, table, out, score, m.alt_streams[0])


def boundary(
    x,
    residual,
    post,
    comb,
    fn,
    scale,
    base,
    mult,
    rms_eps,
    hc_eps,
    post_mult,
    iters,
    gamma,
    norm_eps,
    *,
    fn_transpose,
):
    from sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc import (
        apply_mhc_post_pre_boundary,
    )

    rows = x.shape[0]
    if (
        rows in DECODE_ROWS
        and mult == 4
        and rms_eps == hc_eps == norm_eps == 1e-6
        and post_mult == 2.0
        and iters == 20
        and _matches(x, (rows, 4096), torch.bfloat16)
        and _matches(residual, (rows, 4, 4096), torch.bfloat16)
        and _matches(gamma, (4096,), torch.bfloat16)
        and _matches(fn, (24, 16384), torch.float32)
        and _matches(scale, (3,), torch.float32)
        and _matches(base, (24,), torch.float32)
        and (
            _matches(post, (rows, 4), torch.float32)
            or _matches(post, (rows, 4, 1), torch.float32)
        )
        and _matches(comb, (rows, 4, 4), torch.float32)
    ):
        from sglang.kernels.ops.layernorm.dsv4_flash_decode import post_pre

        # The following in-place MoE path may use the activation for all-reduce.
        with use_symmetric_memory(
            get_parallel().tp_group, disabled=not is_allocation_symmetric()
        ):
            layer_out = torch.empty_like(x)
        return post_pre(x, residual, post, comb, fn, scale, base, gamma, layer_out)
    return apply_mhc_post_pre_boundary(
        x,
        residual,
        post,
        comb,
        fn,
        scale,
        base,
        mult,
        rms_eps,
        hc_eps,
        post_mult,
        iters,
        gamma,
        norm_eps,
        fn_transpose=fn_transpose,
    )
