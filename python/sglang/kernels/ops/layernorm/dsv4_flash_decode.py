"""SAIL V4 Flash post/pre boundary, including the following RMSNorm."""

import torch

from sglang.kernels.jit.dsv4_flash_decode import check, load


def post_pre(x, residual, post, comb, fn, scale, base, gamma, layer_out):
    res_out = torch.empty_like(residual)
    post_out = torch.empty_like(post)
    comb_out = torch.empty_like(comb)
    rows = x.shape[0]
    workspace = x.new_empty((rows, 25, 32), dtype=torch.float32)
    args = (
        x,
        residual,
        post,
        comb,
        fn,
        scale,
        base,
        gamma,
        res_out,
        post_out,
        comb_out,
        layer_out,
        workspace,
    )
    check(
        load()["mhc"].mhc_launch(
            *(t.data_ptr() for t in args),
            torch.cuda.current_stream().cuda_stream,
            rows,
        )
    )
    return res_out, layer_out, post_out.view(rows, 4), comb_out, True
