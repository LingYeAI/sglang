"""Build the fixed-shape SAIL decode kernels before graph capture.

Compile translation units separately. Only the mHC kernels use fast math.
"""

import ctypes
import hashlib
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from filelock import FileLock

_ROOT = Path(__file__).parent / "csrc/deepseek_v4/flash_decode"
DECODE_ROWS = (1, 2, 4, 8, 16)


def _build(cache, compiler, dg, ffi):
    flags = [
        "-O3",
        "-std=c++20",
        "-DSGL_CUDA_ARCH=890",
        "-gencode=arch=compute_89,code=sm_89",
        "-Xcompiler=-fPIC",
    ]
    include = [
        _ROOT,
        dg / "deep_gemm/impls",
        dg / "actlize_v1.0.0",
        dg,
        _ROOT.parents[2] / "include",
        ffi / "include",
        ffi / "3rdparty/dlpack/include",
    ]
    flags.extend(f"-I{path}" for path in include)

    def compile_file(src):
        extra = {"wo": ["-DENABLE_AIU=1"], "mhc": ["-use_fast_math"]}.get(
            src.parent.name, []
        )
        obj = cache / (src.parent.name + src.stem + ".o")
        subprocess.run([compiler, "-c", src, *flags, *extra, "-o", obj], check=True)
        return obj

    sources = sorted(_ROOT.glob("*/*.cu"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        objects = list(pool.map(compile_file, sources))
    for group in ("c4", "c128", "wo", "mhc"):
        group_objects = [
            obj for src, obj in zip(sources, objects) if src.parent.name == group
        ]
        subprocess.run(
            [compiler, "-shared", *group_objects, "-o", cache / f"{group}.so"],
            check=True,
        )
    for obj in objects:
        obj.unlink()


def check(status):
    if status:
        raise RuntimeError(
            f"DeepSeek V4 Flash decode kernel failed with CUDA error {status}"
        )


def load():
    import torch

    return _load(torch.cuda.current_device())


@lru_cache(maxsize=None)
def _load(device_id):
    import deep_gemm
    import tvm_ffi

    dg = Path(deep_gemm.__file__).parent / "include"
    ffi = Path(tvm_ffi.__file__).parent
    compiler = shutil.which("nvcc")
    if not compiler:
        raise FileNotFoundError("DeepSeek V4 Flash decode requires nvcc")
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(subprocess.check_output([compiler, "--version"]))
    # Include the vendor and SGLang headers used by these translation units.
    for base, pattern in (
        (dg / "deep_gemm", "**/*.cuh"),
        (_ROOT.parents[2] / "include/sgl_kernel", "**/*.cuh"),
    ):
        for header in sorted(base.glob(pattern)):
            digest.update(str(header.relative_to(base)).encode())
            digest.update(header.read_bytes())
    for file in sorted(_ROOT.rglob("*")):
        if file.is_file():
            digest.update(str(file.relative_to(_ROOT)).encode())
            digest.update(file.read_bytes())
    root = Path.home() / ".cache/sglang/dsv4_flash_decode"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    cache = root / digest.hexdigest()
    with FileLock(str(cache) + ".lock"):
        if not cache.exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                _build(Path(tmp), compiler, dg, ffi)
                Path(tmp).rename(cache)
    result = {}
    for group, functions in {
        "c4": {
            "init_projection": 0,
            "init_query": 0,
            "launch_projection": 2,
            "launch_index_query": 2,
            "launch_main_query": 2,
            "launch_query_norm_cache": 2,
            "topk_launch": 2,
        },
        "c128": {
            "init_projection": 0,
            "launch_projection": 2,
            "launch_compressed_kv": 2,
        },
        "wo": {"wo_launch": 2},
        "mhc": {"mhc_launch": 14},
    }.items():
        lib = ctypes.CDLL(str(cache / f"{group}.so"))
        for name, count in functions.items():
            fn = getattr(lib, name)
            args = [ctypes.c_void_p] * count
            if count:
                args.append(ctypes.c_int)
            fn.argtypes = args
            fn.restype = ctypes.c_int
            if count == 0:
                check(fn())
        if group == "wo":
            lib.wo_init.argtypes = [ctypes.c_int]
            lib.wo_init.restype = ctypes.c_int
            # A cooperative grid must fit on the device in a single wave.
            lib.supported_rows = set()
            for rows in DECODE_ROWS:
                status = lib.wo_init(rows)
                if status == -1:
                    continue
                check(status)
                lib.supported_rows.add(rows)
        result[group] = lib
    return result
