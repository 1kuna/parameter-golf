from __future__ import annotations

import os
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from .attention import (
    lao_attention_explicit_from_chunk_scores,
    lao_attention_from_chunk_scores,
    materialize_lao_bias_from_chunk_scores,
)
from .cpp_extension import lao_attention_exact_cpp, lao_cpp_extension_requested


def lao_custom_op_requested() -> bool:
    return os.environ.get("LAO_USE_CUSTOM_OP", "0") != "0"


@torch.library.custom_op("lao::attention_exact", mutates_args=())
def lao_attention_exact(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    chunk_scores: Tensor,
    chunk_assignment: Tensor,
    chunk_offsets: Sequence[int],
    enable_gqa: bool = False,
) -> Tensor:
    if lao_cpp_extension_requested():
        return lao_attention_exact_cpp(
            q,
            k,
            v,
            chunk_scores,
            chunk_assignment,
            tuple(int(offset) for offset in chunk_offsets),
            enable_gqa=enable_gqa,
        )
    return lao_attention_from_chunk_scores(
        q,
        k,
        v,
        chunk_scores,
        chunk_assignment,
        chunk_offsets,
        enable_gqa=enable_gqa,
    )


@lao_attention_exact.register_fake
def _(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    chunk_scores: Tensor,
    chunk_assignment: Tensor,
    chunk_offsets: Sequence[int],
    enable_gqa: bool = False,
) -> Tensor:
    del k, v, chunk_scores, chunk_assignment, chunk_offsets, enable_gqa
    return torch.empty_like(q)


def _setup_context(ctx, inputs, output) -> None:
    del output
    q, k, v, chunk_scores, chunk_assignment, chunk_offsets, enable_gqa = inputs
    ctx.save_for_backward(q, k, v, chunk_scores, chunk_assignment)
    ctx.chunk_offsets = tuple(int(offset) for offset in chunk_offsets)
    ctx.enable_gqa = enable_gqa


def _manual_cuda_backward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    chunk_scores: Tensor,
    chunk_assignment: Tensor,
    grad_output: Tensor,
    *,
    enable_gqa: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    qf = q.float()
    kf = k.float()
    vf = v.float()
    gradf = grad_output.float()
    scoresf = chunk_scores.float()
    scale = q.shape[-1] ** -0.5
    bias = materialize_lao_bias_from_chunk_scores(scoresf, chunk_assignment)
    causal_mask = torch.ones((q.shape[-2], q.shape[-2]), device=q.device, dtype=torch.bool).tril()

    if enable_gqa:
        if q.shape[1] % k.shape[1] != 0:
            raise RuntimeError("Hq must be divisible by Hk when enable_gqa=True")
        head_repeat = q.shape[1] // k.shape[1]
        q_grouped = qf.view(q.shape[0], k.shape[1], head_repeat, q.shape[2], q.shape[3])
        grad_grouped = gradf.view(q.shape[0], k.shape[1], head_repeat, q.shape[2], q.shape[3])
        bias_grouped = bias.view(q.shape[0], k.shape[1], head_repeat, q.shape[2], q.shape[2])
        scores = torch.einsum("bgrtd,bgsd->bgrts", q_grouped, kf) * scale
        scores = scores + bias_grouped
        scores = scores.masked_fill(~causal_mask.view(1, 1, 1, q.shape[2], q.shape[2]), float("-inf"))
        attn = torch.softmax(scores, dim=-1)

        grad_v = torch.einsum("bgrts,bgrtd->bgsd", attn, grad_grouped)
        grad_attn = torch.einsum("bgrtd,bgsd->bgrts", grad_grouped, vf)
        grad_scores = (grad_attn - (grad_attn * attn).sum(dim=-1, keepdim=True)) * attn
        grad_q = torch.einsum("bgrts,bgsd->bgrtd", grad_scores, kf).reshape_as(qf) * scale
        grad_k = torch.einsum("bgrts,bgrtd->bgsd", grad_scores, q_grouped) * scale
        grad_scores_for_chunks = grad_scores.reshape(q.shape[0], q.shape[1], q.shape[2], q.shape[2])
    else:
        scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
        scores = scores + bias
        scores = scores.masked_fill(~causal_mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)

        grad_v = torch.matmul(attn.transpose(-2, -1), gradf)
        grad_attn = torch.matmul(gradf, vf.transpose(-2, -1))
        grad_scores = (grad_attn - (grad_attn * attn).sum(dim=-1, keepdim=True)) * attn
        grad_q = torch.matmul(grad_scores, kf) * scale
        grad_k = torch.matmul(grad_scores.transpose(-2, -1), qf) * scale
        grad_scores_for_chunks = grad_scores

    num_chunks = chunk_scores.shape[-1]
    chunk_map = F.one_hot(chunk_assignment, num_classes=num_chunks).to(device=q.device, dtype=grad_scores_for_chunks.dtype)
    grad_chunk_scores = torch.matmul(grad_scores_for_chunks, chunk_map)
    valid_chunks = (
        torch.arange(num_chunks, device=q.device, dtype=chunk_assignment.dtype)[None, :]
        < chunk_assignment[:, None]
    )
    grad_chunk_scores = grad_chunk_scores * valid_chunks.to(grad_scores_for_chunks.dtype)

    return (
        grad_q.to(dtype=q.dtype),
        grad_k.to(dtype=k.dtype),
        grad_v.to(dtype=v.dtype),
        grad_chunk_scores.to(dtype=chunk_scores.dtype),
    )


def _backward(ctx, grad_output: Tensor):
    q, k, v, chunk_scores, chunk_assignment = ctx.saved_tensors
    if q.is_cuda:
        if ctx.enable_gqa and q.shape[1] != k.shape[1]:
            with torch.enable_grad():
                q_ref = q.detach().requires_grad_(True)
                k_ref = k.detach().requires_grad_(True)
                v_ref = v.detach().requires_grad_(True)
                chunk_scores_ref = chunk_scores.detach().requires_grad_(True)
                out = lao_attention_explicit_from_chunk_scores(
                    q_ref,
                    k_ref,
                    v_ref,
                    chunk_scores_ref,
                    chunk_assignment,
                    enable_gqa=True,
                )
                grads = torch.autograd.grad(out, (q_ref, k_ref, v_ref, chunk_scores_ref), grad_output)
            return *grads, None, None, None
        grads = _manual_cuda_backward(
            q,
            k,
            v,
            chunk_scores,
            chunk_assignment,
            grad_output,
            enable_gqa=ctx.enable_gqa,
        )
        return *grads, None, None, None
    with torch.enable_grad():
        q_ref = q.detach().requires_grad_(True)
        k_ref = k.detach().requires_grad_(True)
        v_ref = v.detach().requires_grad_(True)
        chunk_scores_ref = chunk_scores.detach().requires_grad_(True)
        out = lao_attention_from_chunk_scores(
            q_ref,
            k_ref,
            v_ref,
            chunk_scores_ref,
            chunk_assignment,
            ctx.chunk_offsets,
            enable_gqa=ctx.enable_gqa,
        )
        grads = torch.autograd.grad(out, (q_ref, k_ref, v_ref, chunk_scores_ref), grad_output)
        return *grads, None, None, None


lao_attention_exact.register_autograd(_backward, setup_context=_setup_context)
