from __future__ import annotations

import argparse
import json
import math
import time

import torch

from src.lao import AttentionPrior, lao_attention, lao_attention_exact, lao_attention_from_chunk_scores, lao_chunk_scores


def _parse_dtype(name: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[name]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _make_inputs(args: argparse.Namespace, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    q = torch.randn(args.batch_size, args.num_heads, args.seq_len, args.head_dim, device=device, dtype=dtype)
    k = torch.randn(args.batch_size, args.kv_heads, args.seq_len, args.head_dim, device=device, dtype=dtype)
    v = torch.randn(args.batch_size, args.kv_heads, args.seq_len, args.head_dim, device=device, dtype=dtype)
    q_lao = torch.randn(args.batch_size, args.seq_len, args.num_heads, args.d_kq, device=device, dtype=dtype)
    num_chunks = math.ceil(args.seq_len / args.chunk_size)
    k_lao = torch.randn(args.batch_size, num_chunks, args.num_heads, args.d_kq, device=device, dtype=dtype)
    chunk_assignment = torch.arange(args.seq_len, device=device, dtype=torch.long) // args.chunk_size
    chunk_offsets = tuple(range(0, args.seq_len, args.chunk_size)) + (args.seq_len,)
    return q, k, v, q_lao, k_lao, chunk_assignment, chunk_offsets


def _run_impl(
    impl: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_lao: torch.Tensor,
    k_lao: torch.Tensor,
    chunk_assignment: torch.Tensor,
    chunk_offsets: tuple[int, ...],
    *,
    enable_gqa: bool,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    q = q.detach().clone().requires_grad_(True)
    k = k.detach().clone().requires_grad_(True)
    v = v.detach().clone().requires_grad_(True)
    q_lao = q_lao.detach().clone().requires_grad_(True)
    k_lao = k_lao.detach().clone().requires_grad_(True)
    prior = AttentionPrior(
        q_lao=q_lao,
        k_lao=k_lao,
        chunk_assignment=chunk_assignment,
        chunk_offsets=chunk_offsets,
    )
    if impl == "explicit":
        output = lao_attention(q, k, v, prior, enable_gqa=enable_gqa)
    elif impl == "chunk_scores":
        output = lao_attention_from_chunk_scores(
            q,
            k,
            v,
            lao_chunk_scores(prior, dtype=torch.float32),
            chunk_assignment,
            chunk_offsets,
            enable_gqa=enable_gqa,
        )
    elif impl == "custom_op":
        output = lao_attention_exact(
            q,
            k,
            v,
            lao_chunk_scores(prior, dtype=torch.float32),
            chunk_assignment,
            chunk_offsets,
            enable_gqa=enable_gqa,
        )
    else:
        raise ValueError(f"Unknown impl: {impl}")
    loss = output.square().mean()
    grads = torch.autograd.grad(loss, (q, k, v, q_lao, k_lao))
    return output.detach(), tuple(grad.detach() for grad in grads)


def _time_impl(
    impl: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_lao: torch.Tensor,
    k_lao: torch.Tensor,
    chunk_assignment: torch.Tensor,
    chunk_offsets: tuple[int, ...],
    *,
    enable_gqa: bool,
    device: torch.device,
    trials: int,
) -> float:
    durations_ms = []
    for _ in range(trials):
        _sync(device)
        start = time.perf_counter()
        _run_impl(impl, q, k, v, q_lao, k_lao, chunk_assignment, chunk_offsets, enable_gqa=enable_gqa)
        _sync(device)
        durations_ms.append((time.perf_counter() - start) * 1000.0)
    return sum(durations_ms) / len(durations_ms)


def _time_forward_impl(
    impl: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_lao: torch.Tensor,
    k_lao: torch.Tensor,
    chunk_assignment: torch.Tensor,
    chunk_offsets: tuple[int, ...],
    *,
    enable_gqa: bool,
    device: torch.device,
    trials: int,
) -> float:
    durations_ms = []
    for _ in range(trials):
        q_ref = q.detach().clone()
        k_ref = k.detach().clone()
        v_ref = v.detach().clone()
        q_lao_ref = q_lao.detach().clone()
        k_lao_ref = k_lao.detach().clone()
        prior = AttentionPrior(
            q_lao=q_lao_ref,
            k_lao=k_lao_ref,
            chunk_assignment=chunk_assignment,
            chunk_offsets=chunk_offsets,
        )
        _sync(device)
        start = time.perf_counter()
        if impl == "explicit":
            lao_attention(q_ref, k_ref, v_ref, prior, enable_gqa=enable_gqa)
        elif impl == "chunk_scores":
            lao_attention_from_chunk_scores(
                q_ref,
                k_ref,
                v_ref,
                lao_chunk_scores(prior, dtype=torch.float32),
                chunk_assignment,
                chunk_offsets,
                enable_gqa=enable_gqa,
            )
        elif impl == "custom_op":
            lao_attention_exact(
                q_ref,
                k_ref,
                v_ref,
                lao_chunk_scores(prior, dtype=torch.float32),
                chunk_assignment,
                chunk_offsets,
                enable_gqa=enable_gqa,
            )
        else:
            raise ValueError(f"Unknown impl: {impl}")
        _sync(device)
        durations_ms.append((time.perf_counter() - start) * 1000.0)
    return sum(durations_ms) / len(durations_ms)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare explicit LAO attention against the compact-G reference path.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--d-kq", type=int, default=16)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--enable-gqa", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = _parse_dtype(args.dtype)
    q, k, v, q_lao, k_lao, chunk_assignment, chunk_offsets = _make_inputs(args, device, dtype)

    explicit_out, explicit_grads = _run_impl(
        "explicit", q, k, v, q_lao, k_lao, chunk_assignment, chunk_offsets, enable_gqa=args.enable_gqa
    )
    chunk_out, chunk_grads = _run_impl(
        "chunk_scores", q, k, v, q_lao, k_lao, chunk_assignment, chunk_offsets, enable_gqa=args.enable_gqa
    )
    custom_out, custom_grads = _run_impl(
        "custom_op", q, k, v, q_lao, k_lao, chunk_assignment, chunk_offsets, enable_gqa=args.enable_gqa
    )

    forward_max_abs = (explicit_out - chunk_out).abs().max().item()
    grad_max_abs = max((a - b).abs().max().item() for a, b in zip(explicit_grads, chunk_grads))
    custom_forward_max_abs = (explicit_out - custom_out).abs().max().item()
    custom_grad_max_abs = max((a - b).abs().max().item() for a, b in zip(explicit_grads, custom_grads))

    report = {
        "device": str(device),
        "dtype": args.dtype,
        "batch_size": args.batch_size,
        "num_heads": args.num_heads,
        "kv_heads": args.kv_heads,
        "seq_len": args.seq_len,
        "head_dim": args.head_dim,
        "chunk_size": args.chunk_size,
        "d_kq": args.d_kq,
        "enable_gqa": args.enable_gqa,
        "forward_max_abs": forward_max_abs,
        "grad_max_abs": grad_max_abs,
        "custom_op_forward_max_abs": custom_forward_max_abs,
        "custom_op_grad_max_abs": custom_grad_max_abs,
        "explicit_forward_avg_ms": _time_forward_impl(
            "explicit",
            q,
            k,
            v,
            q_lao,
            k_lao,
            chunk_assignment,
            chunk_offsets,
            enable_gqa=args.enable_gqa,
            device=device,
            trials=args.trials,
        ),
        "chunk_scores_forward_avg_ms": _time_forward_impl(
            "chunk_scores",
            q,
            k,
            v,
            q_lao,
            k_lao,
            chunk_assignment,
            chunk_offsets,
            enable_gqa=args.enable_gqa,
            device=device,
            trials=args.trials,
        ),
        "custom_op_forward_avg_ms": _time_forward_impl(
            "custom_op",
            q,
            k,
            v,
            q_lao,
            k_lao,
            chunk_assignment,
            chunk_offsets,
            enable_gqa=args.enable_gqa,
            device=device,
            trials=args.trials,
        ),
        "explicit_avg_ms": _time_impl(
            "explicit",
            q,
            k,
            v,
            q_lao,
            k_lao,
            chunk_assignment,
            chunk_offsets,
            enable_gqa=args.enable_gqa,
            device=device,
            trials=args.trials,
        ),
        "chunk_scores_avg_ms": _time_impl(
            "chunk_scores",
            q,
            k,
            v,
            q_lao,
            k_lao,
            chunk_assignment,
            chunk_offsets,
            enable_gqa=args.enable_gqa,
            device=device,
            trials=args.trials,
        ),
        "custom_op_avg_ms": _time_impl(
            "custom_op",
            q,
            k,
            v,
            q_lao,
            k_lao,
            chunk_assignment,
            chunk_offsets,
            enable_gqa=args.enable_gqa,
            device=device,
            trials=args.trials,
        ),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
