"""Shape-specialized SAIL kernels for V4 Flash decode graphs."""

import ctypes as C

import torch

from sglang.kernels.jit.dsv4_flash_decode import DECODE_ROWS, check, load
from sglang.kernels.ops.attention.dsv4.norm_rope import fused_q_norm_rope

# Pointer order matches the two Buffers structs in the private CUDA headers.
_C4 = (
    "hidden",
    "w_qkv",
    "s_qkv",
    "w_compress",
    "w_query",
    "s_query",
    "gamma",
    "win_norm",
    "index_norm",
    "main_norm",
    "main_ape",
    "index_ape",
    "freqs",
    "positions",
    "plan",
    "state_rows",
    "dst",
    "swa_dst",
    "hidden_fp8",
    "hidden_scale",
    "projection_out",
    "win",
    "weights",
    "main_state",
    "index_state",
    "q_fp8",
    "q_scale",
    "query_out",
    "iq_fp4",
    "iq_scale",
    "query",
    "index_cache",
    "main_cache",
    "swa_cache",
    "compressed_main",
    "compressed_index",
    "event",
)
_C128 = (
    "hidden",
    "hidden_fp8",
    "hidden_scale",
    "w_qkv",
    "s_qkv",
    "w_compress",
    "gamma",
    "win_norm",
    "main_ape",
    "main_norm",
    "freqs",
    "positions",
    "plan",
    "state_rows",
    "dst",
    "swa_dst",
    "projection_out",
    "win",
    "q_fp8",
    "q_scale",
    "main_state",
    "main_cache",
    "swa_cache",
    "event",
    "scratch",
    "done",
)


class _TopKArgs(C.Structure):
    _fields_ = [
        ("buffers", C.c_void_p * 8),
        ("score_stride", C.c_int),
        ("table_stride", C.c_int),
    ]


def _ptrs(*args):
    return (C.c_void_p * len(args))(*(t.data_ptr() for t in args))


def _empty(*shape, dtype=torch.float32):
    return torch.empty(shape, dtype=dtype, device="cuda")


class DecodeWorkspace:
    """Owned by one model. The two branches rejoin before reusing any storage."""

    def __init__(self):
        self.libs = load()
        self.shared = {
            "hidden_fp8": _empty(16, 4096, dtype=torch.float8_e4m3fn),
            "hidden_scale": _empty(16),
            "projection_out": _empty(16, 4160, dtype=torch.bfloat16),
            "win": _empty(16, 512),
            "q_fp8": _empty(16, 1024, dtype=torch.float8_e4m3fn),
            "q_scale": _empty(16),
            "query": _empty(16, 64, 512, dtype=torch.bfloat16),
            "event": torch.zeros(4, device="cuda", dtype=torch.int32),
        }
        query_out = _empty(16, 40960, dtype=torch.bfloat16)
        self.c128 = {
            "query_out": query_out.flatten()[: 16 * 32768].view(16, 32768),
            "scratch": _empty(16, 2, 3, 256, 2),
            "done": torch.zeros(16, device="cuda", dtype=torch.int32),
        }
        self.c4 = {
            "query_out": query_out,
            "weights": _empty(16, 64, dtype=torch.bfloat16),
            "iq_fp4": _empty(16, 64, 64, dtype=torch.uint8),
            "iq_scale": _empty(16, 64, dtype=torch.int32),
            "compressed_main": _empty(16, 512),
            "compressed_index": _empty(16, 128),
        }
        # Alternating graph sizes must not reuse each other's histogram banks.
        self.topk_state = {
            m: (
                torch.zeros((2, m, 2048), device="cuda", dtype=torch.uint32),
                torch.zeros(39, device="cuda", dtype=torch.uint32),
                torch.zeros(10 * m, device="cuda", dtype=torch.uint32),
            )
            for m in DECODE_ROWS
        }
        self.tie = _empty(16, 4096, dtype=torch.int64)
        self.aq = _empty(16, 8, 4096, dtype=torch.uint8)
        self.sa = _empty(16, 8)
        self.bq = _empty(16, 8192, dtype=torch.uint8)
        self.sb = _empty(16)
        self.partial_max = _empty(16, 64, dtype=torch.uint16)

    def topk(self, scores, lens, table, indices):
        rows = indices.shape[0]
        hist, epochs, meta = self.topk_state[rows]
        args = _TopKArgs(
            _ptrs(scores, lens, table, indices, hist, epochs, self.tie, meta),
            scores.stride(0),
            table.stride(0),
        )
        check(
            self.libs["c4"].topk_launch(
                C.byref(args), torch.cuda.current_stream().cuda_stream, rows
            )
        )

    def prepare_c4(self, d, lens, table, indices, score, aux):
        lib = self.libs["c4"]
        rows = d["hidden"].shape[0]
        d.update({k: v[:rows] if k != "event" else v for k, v in self.shared.items()})
        d.update(self.c4)
        buf = _ptrs(*(d[k] for k in _C4))
        main = torch.cuda.current_stream()
        st = main.cuda_stream
        check(lib.launch_projection(buf, st, rows))
        aux.wait_stream(main)
        check(lib.launch_index_query(buf, st, rows))
        check(lib.launch_main_query(buf, aux.cuda_stream, rows))
        check(lib.launch_query_norm_cache(buf, aux.cuda_stream, rows))
        # Use the indexer's grouped BF16 reduction and existing request schedule.
        scores = score(
            (
                d["iq_fp4"][:rows].view(rows, 1, 64, 64),
                d["iq_scale"][:rows].view(rows, 1, 64),
            ),
            d["index_cache"].view(-1, 64, 1, 68),
            d["weights"][:rows],
        )
        self.topk(scores, lens, table, indices)
        main.wait_stream(aux)
        return d["query"]

    def prepare_c128(self, d, freqs, aux):
        import deep_gemm

        lib = self.libs["c128"]
        rows = d["hidden"].shape[0]
        d.update({k: v[:rows] if k != "event" else v for k, v in self.shared.items()})
        d.update({k: v[:rows] for k, v in self.c128.items()})
        buf = _ptrs(*(d[k] for k in _C128))
        main = torch.cuda.current_stream()
        check(lib.launch_projection(buf, main.cuda_stream, rows))
        aux.wait_stream(main)
        check(lib.launch_compressed_kv(buf, aux.cuda_stream, rows))
        deep_gemm.fp8_gemm_nt(
            (d["q_fp8"], d["q_scale"].view(-1, 1)),
            (d["w_qb"], d["s_qb"].view(-1, 1)),
            d["query_out"],
        )
        fused_q_norm_rope(
            d["query_out"].view(rows, 64, 512), d["query"], 1e-6, freqs, d["positions"]
        )
        main.wait_stream(aux)
        return d["query"]

    def project(self, x, pos, freqs, wo_a, scale_a, wo_b, scale_b):
        rows = x.shape[0]
        if rows not in self.libs["wo"].supported_rows:
            return None
        out = x.new_empty(max(8, rows), 4096)
        buf = _ptrs(
            x,
            pos,
            freqs,
            self.aq,
            self.sa,
            wo_a,
            scale_a,
            self.bq,
            self.sb,
            wo_b,
            scale_b,
            out,
            self.partial_max,
        )
        check(
            self.libs["wo"].wo_launch(
                buf, torch.cuda.current_stream().cuda_stream, rows
            )
        )
        return out[:rows]
