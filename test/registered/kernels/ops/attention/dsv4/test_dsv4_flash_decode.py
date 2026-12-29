"""Layout and graph replay checks for SAIL V4 Flash decode."""

import re
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")


class TestDeepSeekV4FlashDecode(CustomTestCase):
    def test_buffer_order(self):
        from sglang.kernels.jit.dsv4_flash_decode import _ROOT
        from sglang.kernels.ops.attention.dsv4.flash_decode import _C4, _C128

        for group, fields in (("c4", _C4), ("c128", _C128)):
            source = (_ROOT / group / "common.h").read_text()
            struct = source.split("struct Buffers {")[1].split("};")[0]
            self.assertEqual(tuple(re.findall(r"void\* (\w+);", struct)), fields)

    def test_unsupported_deployments(self):
        from sglang.srt.models import deepseek_v4_flash_decode as decode

        self.assertFalse(
            decode._supported(SimpleNamespace(attn_tp_size=1, is_dsv41=True))
        )
        parallel = SimpleNamespace(attn_dp_size=8, tp_size=8, pp_size=1)
        with patch.object(decode, "get_parallel", return_value=parallel):
            self.assertIsNone(decode.maybe_init_flash_decode([]))
            parallel.attn_dp_size = 1
            self.assertIsNone(decode.maybe_init_flash_decode([None] * 43))
            parallel.attn_dp_size = 8
            with patch.object(
                decode,
                "get_spec",
                return_value=SimpleNamespace(speculative_algorithm="EAGLE"),
            ):
                self.assertIsNone(decode.maybe_init_flash_decode([None] * 43))

    def test_refresh_preserves_graph_addresses(self):
        from sglang.srt.models.deepseek_v4_flash_decode import DecodeState, _pack

        def linear(k):
            return SimpleNamespace(
                weight=torch.zeros(k, 2), weight_scale=torch.zeros(2)
            )

        compressor = SimpleNamespace(
            norm=linear(2), ape=torch.zeros(2), wkv_gate=linear(2)
        )
        layer = SimpleNamespace(
            layer_id=2,
            compress_ratio=4,
            q_norm=linear(2),
            kv_norm=linear(2),
            freqs_cis=torch.ones(2, 2, dtype=torch.complex64),
            wqkv_a=linear(4096),
            wq_b=linear(1024),
            compressor=compressor,
            indexer=SimpleNamespace(
                compressor=compressor, wq_b=linear(1024), weights_proj=linear(2)
            ),
        )
        packed = _pack(layer)
        addresses = {k: v.data_ptr() for k, v in packed.items()}
        # Reload in checkpoint layout before the quantization hook transposes it.
        layer.wq_b.weight = torch.ones(2, 1024)
        layer.indexer.wq_b.weight_scale.fill_(3)
        layer.indexer.weights_proj.weight.fill_(5)
        DecodeState.refresh(SimpleNamespace(packed={2: packed}), layer)
        self.assertEqual(addresses, {k: v.data_ptr() for k, v in packed.items()})
        self.assertTrue((packed["w_query"][:2] == 0).all())
        self.assertTrue((packed["w_query"][2:] == 1).all())
        self.assertTrue((packed["s_query"][:2] == 3).all())
        self.assertTrue((packed["w_compress"][-2:] == 5).all())

    def test_decode_gate(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models.deepseek_v4_flash_decode import _decode

        shape = (8, 4096)
        pos = torch.arange(8)
        for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
            batch = SimpleNamespace(forward_mode=mode)
            x = torch.empty(shape, dtype=torch.bfloat16)
            self.assertFalse(_decode(batch, x, pos, shape))
        if not torch.cuda.is_available():
            return
        x, pos = x.cuda(), pos.cuda()
        self.assertFalse(_decode(batch, x, pos, shape))
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            x.zero_()
            self.assertTrue(_decode(batch, x, pos, shape))
            self.assertFalse(_decode(batch, x[:7], pos, shape))
            self.assertFalse(_decode(batch, x, pos[:7], shape))
            batch.forward_mode = ForwardMode.EXTEND
            self.assertFalse(_decode(batch, x, pos, shape))

    def _require_sail(self):
        from sglang.srt.utils.device import is_sail

        if not is_sail() or not torch.cuda.is_available():
            self.skipTest("SAIL GPU required")
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        if (props.major, props.minor, props.multi_processor_count) != (8, 9, 39):
            self.skipTest("Requires a 39-CU SM89 SAIL PPU")

    def test_topk_local_bin_overflow(self):
        self._require_sail()
        from sglang.kernels.ops.attention.dsv4.flash_decode import DecodeWorkspace

        ops = DecodeWorkspace()
        scores = torch.empty(16, 8192, dtype=torch.bfloat16, device="cuda")
        for rows in (8, 1, 16, 2, 4, 8):
            lens = torch.full((rows,), 8192, dtype=torch.int32, device="cuda")
            table = torch.arange(128, device="cuda", dtype=torch.int32).repeat(rows, 1)
            result = torch.empty((rows, 512), device="cuda", dtype=torch.int32)
            # The highest scores share a coarse bin with the other candidates.
            # Exercise CTA-local overflow, global overflow and a regular row.
            for count in (1520, 5200, 512):
                scores.fill_(-8)
                scores[:, :count] = -2.25
                scores[:, count - 512 : count] = -2.0625
                ops.topk(scores[:rows], lens, table, result)
                expected = torch.arange(
                    count - 512, count, device="cuda", dtype=torch.int32
                )
                self.assertTrue(
                    torch.equal(result.sort(dim=1).values, expected.expand_as(result))
                )

    def test_decode_layout(self):
        self._require_sail()
        from sglang.srt.models.deepseek_v4_flash_decode import (
            _valid_locations,
            _valid_pages,
        )

        plan = torch.zeros(2, 16, dtype=torch.uint8, device="cuda")
        loc = torch.arange(2, device="cuda")
        self.assertTrue(_valid_locations(plan, 2, loc))
        self.assertTrue(_valid_locations(plan.view(torch.int32), 2, loc.int()))
        self.assertFalse(_valid_locations(plan[:, :8], 2, loc))
        self.assertFalse(_valid_locations(plan, 2, loc.float()))
        self.assertFalse(_valid_locations(plan, 2, loc[:1]))
        self.assertFalse(_valid_locations(plan, 2, plan[:, 0].view(torch.uint8)))
        self.assertFalse(_valid_pages(plan.t(), 16))
        self.assertFalse(_valid_pages(plan, 32))

    def test_padded_compression(self):
        self._require_sail()
        from sglang.kernels.ops.attention.dsv4.flash_decode import DecodeWorkspace
        from sglang.srt.layers.attention.mqa_logits_utils import (
            sail_paged_mqa_logits,
            sail_paged_mqa_metadata,
        )

        ops = DecodeWorkspace()
        aux = torch.cuda.Stream()
        with torch.device("cuda"):
            bf = torch.bfloat16
            fp8 = torch.float8_e4m3fn
            freqs = torch.ones(128, 32, dtype=torch.complex64)
            pos = torch.full((2,), 127, dtype=torch.int64)

            # A one-hot projection makes the normalized query constant.
            def weight(n, k):
                w = torch.zeros(n, k, dtype=bf)
                w[:, 0] = 1
                return w.to(fp8)

            w_qkv = weight(1536, 4096)
            w_query = weight(40960, 1024)
            x = torch.ones(2, 4096, dtype=bf)
            lens = torch.tensor([[32], [0]], dtype=torch.int32)
            table = torch.tensor([[0], [1]], dtype=torch.int32)
            out = torch.empty(2, 512, dtype=torch.int32)
            owners = torch.arange(2, dtype=torch.int32)
            meta = sail_paged_mqa_metadata(lens, 64, 64, 128, torch.int8, owners)

            def score(q, kv, weights):
                return sail_paged_mqa_logits(
                    q, kv, weights, lens, table, meta, 64, indices=owners
                )

            for ratio in (4, 128):
                c4 = ratio == 4
                plan = torch.tensor(
                    [[128, 7, 0, 1] if c4 else [128, 127, -1, 0], [-1] * 4],
                    dtype=torch.int32,
                )
                rows = plan[:, 1].contiguous()
                state = torch.zeros(2, 8 if c4 else 128, 2048 if c4 else 1024)
                main = torch.full((2, 37440 if c4 else 1728), 165, dtype=torch.uint8)
                swa = torch.full((2, 149760), 165, dtype=torch.uint8)
                d = dict(
                    hidden=x,
                    main_state=state,
                    state_rows=rows,
                    plan=plan,
                    positions=pos,
                    s_qkv=torch.ones(1536),
                    w_qkv=w_qkv,
                    gamma=torch.ones(1024),
                    main_norm=torch.ones(512),
                    main_ape=torch.zeros(8 if c4 else 128, 512),
                    win_norm=torch.ones(512, dtype=torch.float32 if c4 else bf),
                    freqs=torch.view_as_real(freqs).flatten(1),
                    main_cache=main,
                    swa_cache=swa,
                    swa_dst=torch.tensor([127, -1], dtype=torch.int32),
                )
                protected = [state, main, swa]
                if c4:
                    dst = torch.tensor([31, -1], dtype=torch.int32)
                    d.update(
                        w_compress=torch.ones(2624, 4096, dtype=bf),
                        w_query=w_query,
                        s_query=torch.ones(40960),
                        index_norm=torch.ones(128),
                        index_ape=torch.zeros(8, 128),
                        dst=dst,
                        index_state=torch.zeros(2, 8, 512),
                        index_cache=torch.zeros(2, 4352, dtype=torch.uint8),
                    )
                    protected.extend([d["index_state"], d["index_cache"]])
                else:
                    d.update(
                        w_compress=torch.ones(1024, 4096, dtype=bf),
                        w_qb=w_query[8192:],
                        s_qb=torch.ones(32768),
                        dst=torch.tensor([0, -1], dtype=torch.int64),
                    )

                def run():
                    if c4:
                        return ops.prepare_c4(d, lens, table, out, score, aux)
                    return ops.prepare_c128(d, freqs, aux)

                saved = [t[1].clone() for t in protected]
                run()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    query = run()
                for sign in (1, -1):
                    x.fill_(sign)
                    graph.replay()
                    torch.testing.assert_close(query, torch.full_like(query, sign))
                    for t, pad in zip(protected, saved):
                        self.assertTrue(torch.equal(t[1], pad))
                        self.assertFalse(torch.equal(t[0], pad))
                    if c4:
                        self.assertTrue(
                            torch.equal(
                                out[0, :32], torch.arange(32, dtype=torch.int32)
                            )
                        )
                        self.assertTrue((out[0, 32:] == -1).all())
                        self.assertTrue((out[1] == -1).all())
                x.fill_(1)

    def test_graph_replay(self):
        self._require_sail()
        from sglang.kernels.ops.attention.dsv4.flash_decode import DecodeWorkspace

        ops = DecodeWorkspace()
        device = torch.device("cuda")
        freqs = torch.ones(16, 32, dtype=torch.complex64, device=device)

        # Pick one component per group, then one per output channel.
        def weights(n, k):
            w = torch.zeros(n, k, device=device, dtype=torch.bfloat16)
            w[:, 0] = 1
            return w.to(torch.float8_e4m3fn), torch.ones(n, device=device)

        a, sa = weights(8192, 4096)
        b, sb = weights(4096, 8192)
        graphs = {}
        for rows in (1, 2, 4, 8, 16):
            self.assertIn(rows, ops.libs["wo"].supported_rows)
            graphs[rows] = self._capture(ops, rows, freqs, a, sa, b, sb)

        # Interleave shapes on a shared workspace. Distinct signs and magnitudes
        # expose stale scale rows and missing work in the second half of M16.
        for sign in (1, -1):
            for rows in (16, 1, 8, 2, 4):
                graph, x, _inputs, outputs = graphs[rows]
                y, out, norm, mix, matrix = outputs
                values = (torch.arange(rows, device=device) + 1) * sign
                values = values.to(x.dtype).view(rows, 1, 1)
                x.copy_(values.expand_as(x))
                graph.replay()
                self.assertTrue(torch.equal(y, values.view(rows, 1).expand_as(y)))
                self.assertTrue(torch.equal(out, values.expand_as(out)))
                torch.testing.assert_close(mix, torch.ones_like(mix))
                torch.testing.assert_close(matrix, torch.full_like(matrix, 0.25))
                torch.testing.assert_close(norm, torch.full_like(norm, sign))

    def _capture(self, ops, rows, freqs, a, sa, b, sb):
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models import deepseek_v4_flash_decode as mhc
        from sglang.srt.models.deepseek_v4_flash_decode import DecodeState, boundary

        device = freqs.device
        x = torch.ones(rows, 64, 512, dtype=torch.bfloat16, device=device)
        pos = torch.arange(rows, device=device)
        res = torch.zeros(rows, 4, 4096, dtype=x.dtype, device=device)
        post = torch.ones(rows, 4, device=device)
        comb = torch.zeros(rows, 4, 4, device=device)
        fn = torch.zeros(24, 16384, device=device)
        scale = torch.ones(3, device=device)
        base = torch.zeros(24, device=device)
        gamma = torch.ones(4096, device=device, dtype=x.dtype)
        layer = SimpleNamespace(
            freqs_cis=freqs,
            wo_b=SimpleNamespace(weight=b.t(), weight_scale=sb),
            _get_wo_a_channel_einsum_args=lambda *_: (a, sa, None),
        )
        state = SimpleNamespace(ops=ops)
        fb = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        graph = torch.cuda.CUDAGraph()
        # Only the distributed allocator needs a stand-in for this one-card test.
        with (
            patch.object(
                mhc, "get_parallel", return_value=SimpleNamespace(tp_group=None)
            ),
            patch.object(mhc, "is_allocation_symmetric", return_value=False),
            patch.object(mhc, "use_symmetric_memory", return_value=nullcontext()),
            torch.cuda.graph(graph),
        ):
            y = DecodeState.project(state, layer, x, pos, fb)
            self.assertIsNotNone(y)
            self.assertIsNone(DecodeState.project(state, layer, x[:0], pos[:0], fb))
            if rows == 16:
                self.assertIsNone(
                    DecodeState.project(state, layer, x[:12], pos[:12], fb)
                )
            out, norm, mix, matrix, fused = boundary(
                y,
                res,
                post,
                comb,
                fn,
                scale,
                base,
                4,
                1e-6,
                1e-6,
                2.0,
                20,
                gamma,
                1e-6,
                fn_transpose=False,
            )
            self.assertTrue(fused)
        inputs = (pos, res, post, comb, fn, scale, base, gamma)
        return graph, x, inputs, (y, out, norm, mix, matrix)


if __name__ == "__main__":
    unittest.main()
