from __future__ import annotations

import argparse
import copy
import json

import torch

from src.lao import LAOConfig
from train_gpt import CONTROL_TENSOR_NAME_PATTERNS, GPT, Muon, restore_low_dim_params_to_fp32


def build_model(device: torch.device) -> GPT:
    lao_config = LAOConfig(chunk_size=4, d_kq=4, d_lao=8, smoothing_steps=1, num_heads=4)
    model = GPT(
        vocab_size=64,
        num_layers=2,
        model_dim=64,
        num_heads=4,
        num_kv_heads=2,
        mlp_mult=2,
        tie_embeddings=True,
        tied_embed_init_std=0.02,
        logit_softcap=30.0,
        rope_base=10_000.0,
        qk_gain_init=1.0,
        lao_config=lao_config,
    ).to(device).bfloat16()
    restore_low_dim_params_to_fp32(model)
    return model


def build_optimizers(model: GPT) -> list[torch.optim.Optimizer]:
    block_named_params = list(model.blocks.named_parameters())
    if model.lao is not None:
        block_named_params.extend((f"lao.{name}", param) for name, param in model.lao.named_parameters())
    matrix_params = [
        param
        for name, param in block_named_params
        if param.ndim == 2 and not any(pattern in name for pattern in CONTROL_TENSOR_NAME_PATTERNS)
    ]
    scalar_params = [
        param
        for name, param in block_named_params
        if param.ndim < 2 or any(pattern in name for pattern in CONTROL_TENSOR_NAME_PATTERNS)
    ]
    if model.skip_weights.numel() > 0:
        scalar_params.append(model.skip_weights)

    optimizer_tok = torch.optim.Adam(
        [{"params": [model.tok_emb.weight], "lr": 0.05, "base_lr": 0.05}],
        betas=(0.8, 0.95),
        eps=1e-10,
        fused=True,
    )
    optimizer_muon = Muon(matrix_params, lr=0.04, momentum=0.95, backend_steps=5)
    for group in optimizer_muon.param_groups:
        group["base_lr"] = 0.04
    optimizer_scalar = torch.optim.Adam(
        [{"params": scalar_params, "lr": 0.04, "base_lr": 0.04}],
        betas=(0.8, 0.95),
        eps=1e-10,
        fused=True,
    )
    return [optimizer_tok, optimizer_muon, optimizer_scalar]


def clone_state(model: GPT) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().float().cpu().clone() for name, tensor in model.state_dict().items()}


def max_state_diff(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> tuple[str, float]:
    best_name = ""
    best_diff = 0.0
    for name, tensor in a.items():
        diff = float((tensor - b[name]).abs().max().item())
        if diff > best_diff:
            best_diff = diff
            best_name = name
    return best_name, best_diff


def train_steps(model: GPT, *, compiled: bool, batches: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[list[float], dict[str, torch.Tensor]]:
    runtime = torch.compile(model, dynamic=False, fullgraph=True) if compiled else model
    optimizers = build_optimizers(model)
    losses: list[float] = []
    for x, y in batches:
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
            loss = runtime(x, y)
        loss.backward()
        for optimizer in optimizers:
            optimizer.step()
        losses.append(float(loss.item()))
    return losses, clone_state(model)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    base = build_model(device)
    eager = copy.deepcopy(base)
    compiled = copy.deepcopy(base)
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(args.steps):
        x = torch.randint(0, 64, (args.batch_size, args.seq_len), device=device)
        y = torch.randint(0, 64, (args.batch_size, args.seq_len), device=device)
        batches.append((x, y))

    eager_losses, eager_state = train_steps(eager, compiled=False, batches=batches)
    compiled_losses, compiled_state = train_steps(compiled, compiled=True, batches=batches)
    max_name, max_diff = max_state_diff(eager_state, compiled_state)

    print(
        json.dumps(
            {
                "eager_losses": eager_losses,
                "compiled_losses": compiled_losses,
                "max_loss_diff": max(abs(a - b) for a, b in zip(eager_losses, compiled_losses, strict=True)),
                "max_state_diff_name": max_name,
                "max_state_diff": max_diff,
                "eager_k_proj_norm": float(eager.lao.k_proj.weight.float().norm().item()) if eager.lao is not None else 0.0,
                "compiled_k_proj_norm": float(compiled.lao.k_proj.weight.float().norm().item())
                if compiled.lao is not None
                else 0.0,
            }
        )
    )


if __name__ == "__main__":
    main()
