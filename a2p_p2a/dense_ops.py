import os
import shutil
import sys
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parent
BUILD_DIR = ROOT / "build"
BUILD_DIR.mkdir(parents=True, exist_ok=True)


def _ensure_ninja() -> None:
    if shutil.which("ninja") is not None:
        return
    candidates = [
        Path(sys.executable).parent / "ninja",
        Path(sys.prefix) / "bin" / "ninja",
        Path("/home/yaojun/workspace/venv-vllm/bin/ninja"),
    ]
    for cand in candidates:
        if cand.exists():
            os.environ["PATH"] = str(cand.parent) + os.pathsep + os.environ.get("PATH", "")
            return
    raise RuntimeError(
        "ninja not found. Either install it (pip install ninja) or put an existing "
        "ninja binary on PATH, e.g. export PATH=/home/yaojun/workspace/venv-vllm/bin:$PATH"
    )


def _build():
    _ensure_ninja()
    # RTX 3060 Ti is sm86; avoid compiling for every visible arch.
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")
    return load(
        name="a2p_p2a_cuda",
        sources=[str(ROOT / "csrc" / "dense_boundary.cu")],
        build_directory=str(BUILD_DIR),
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=os.environ.get("A2P_P2A_VERBOSE", "0") == "1",
    )


_ext = _build()


def a2p_dense(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    x_scale: float = 1.0,
):
    """Residual add + RMSNorm.

    Computes ``s = residual + x * x_scale``, ``normed = rmsnorm(s) * weight``.

    Args:
        x: [T, H] bf16 CUDA tensor.
        residual: [T, H] bf16 CUDA tensor.
        weight: [H] bf16 CUDA tensor.
        eps: RMSNorm epsilon.
        x_scale: scale applied to the x branch (Granite uses residual_multiplier).

    Returns:
        (normed [T, H] bf16, residual_out [T, H] bf16)
    """
    if not x.is_contiguous():
        x = x.contiguous()
    if not residual.is_contiguous():
        residual = residual.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    normed, residual_out = _ext.add_rmsnorm(x, residual, weight, float(eps), float(x_scale))
    return normed, residual_out


p2a_dense = a2p_dense
