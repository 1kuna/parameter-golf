from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.cpp_extension import load


def lao_cpp_extension_requested() -> bool:
    return os.environ.get("LAO_USE_CPP_EXTENSION", "0") != "0"


@lru_cache(maxsize=1)
def load_lao_cpp_extension():
    source = Path(__file__).resolve().parent / "csrc" / "lao_attention_cpu.cpp"
    build_directory = Path(__file__).resolve().parent / ".build"
    build_directory.mkdir(exist_ok=True)
    return load(
        name="lao_attention_cpu_ext",
        sources=[str(source)],
        build_directory=str(build_directory),
        verbose=bool(int(os.environ.get("LAO_CPP_EXTENSION_VERBOSE", "0"))),
    )


@lru_cache(maxsize=1)
def load_lao_cuda_extension():
    base = Path(__file__).resolve().parent / "csrc"
    build_directory = Path(__file__).resolve().parent / ".build_cuda"
    build_directory.mkdir(exist_ok=True)
    return load(
        name="lao_attention_cuda_ext",
        sources=[
            str(base / "lao_attention_cuda_bind.cpp"),
            str(base / "lao_attention_cuda.cu"),
        ],
        build_directory=str(build_directory),
        verbose=bool(int(os.environ.get("LAO_CPP_EXTENSION_VERBOSE", "0"))),
    )


def prime_lao_cpp_extension(device: torch.device) -> None:
    if device.type == "cpu":
        load_lao_cpp_extension()
        return
    if device.type == "cuda":
        load_lao_cuda_extension()
        return
    raise RuntimeError(f"Compiled extension path does not support device type {device.type!r}")


def lao_attention_exact_cpp(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    chunk_scores: Tensor,
    chunk_assignment: Tensor,
    chunk_offsets: tuple[int, ...],
    *,
    enable_gqa: bool,
) -> Tensor:
    if enable_gqa and q.shape[1] != k.shape[1]:
        if q.shape[1] % k.shape[1] != 0:
            raise RuntimeError("Hq must be divisible by Hk when enable_gqa=True")
        head_repeat = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(head_repeat, dim=1)
        v = v.repeat_interleave(head_repeat, dim=1)
        enable_gqa = False
    if q.device.type == "cpu":
        module = load_lao_cpp_extension()
        return module.lao_attention_exact_cpu(
            q,
            k,
            v,
            chunk_scores,
            chunk_assignment,
            list(chunk_offsets),
            enable_gqa,
        )
    if q.device.type == "cuda":
        module = load_lao_cuda_extension()
        return module.lao_attention_exact_cuda(
            q,
            k,
            v,
            chunk_scores,
            chunk_assignment,
            list(chunk_offsets),
            enable_gqa,
        )
    raise RuntimeError(f"Compiled extension path does not support device type {q.device.type!r}")
