from __future__ import annotations

import argparse
import io
import json
import math
import time
import zlib
from datetime import datetime
from pathlib import Path

import sentencepiece as spm
import torch
import torch.nn.functional as F

from src.backoff_ngram import BackoffNgramConfig, BackoffNgramMixer
from src.scoring import build_sentencepiece_luts, count_sentencepiece_token_bytes
from train_gpt import GPT, dequantize_state_dict_int8, load_validation_tokens


def parse_sweep(raw: str) -> tuple[tuple[int, ...], tuple[float, ...]]:
    if ":" not in raw:
        raise ValueError(f"sweep must be 'orders:weights', got {raw!r}")
    orders_raw, weights_raw = raw.split(":", 1)
    orders = tuple(int(part) for part in orders_raw.split(",") if part)
    weights = tuple(float(part) for part in weights_raw.split(",") if part)
    if not orders:
        raise ValueError(f"sweep must include at least one order, got {raw!r}")
    if len(orders) != len(weights):
        raise ValueError(f"sweep orders/weights length mismatch, got {raw!r}")
    return orders, weights


def pick_device(raw: str) -> torch.device:
    if raw != "auto":
        return torch.device(raw)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint_state_dict(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix == ".ptz":
        blob = path.read_bytes()
        obj = torch.load(io.BytesIO(zlib.decompress(blob)), map_location="cpu")
        return dequantize_state_dict_int8(obj)
    state_dict = torch.load(path, map_location="cpu")
    if not isinstance(state_dict, dict):
        raise TypeError(f"checkpoint must load to a state_dict dict, got {type(state_dict)!r}")
    return state_dict


def build_model(args: argparse.Namespace, device: torch.device) -> GPT:
    model = GPT(
        vocab_size=args.vocab_size,
        num_layers=args.num_layers,
        model_dim=args.model_dim,
        num_heads=args.num_heads,
        num_kv_heads=args.num_kv_heads,
        mlp_mult=args.mlp_mult,
        tie_embeddings=bool(args.tie_embeddings),
        tied_embed_init_std=args.tied_embed_init_std,
        logit_softcap=args.logit_softcap,
        rope_base=args.rope_base,
        qk_gain_init=args.qk_gain_init,
    )
    state_dict = load_checkpoint_state_dict(args.checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.to(device=device)
    model.eval()
    return model


def slice_validation_tokens(
    full_tokens: torch.Tensor,
    seq_len: int,
    offset_tokens: int,
    max_tokens: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if offset_tokens < 0:
        raise ValueError(f"offset_tokens must be non-negative, got {offset_tokens}")
    usable_tokens = full_tokens.numel() - 1
    if offset_tokens >= usable_tokens:
        raise ValueError(f"offset_tokens={offset_tokens} exceeds validation length={usable_tokens}")
    eval_budget = usable_tokens - offset_tokens if max_tokens is None else min(max_tokens, usable_tokens - offset_tokens)
    eval_budget = (eval_budget // seq_len) * seq_len
    if eval_budget <= 0:
        raise ValueError(
            f"validation slice must cover at least one sequence, got offset={offset_tokens} max_tokens={max_tokens}"
        )
    eval_start = offset_tokens
    eval_end = eval_start + eval_budget
    eval_tokens = full_tokens[eval_start : eval_end + 1]
    return eval_tokens, full_tokens[:eval_start]


def evaluate_slice(
    model: GPT,
    eval_tokens: torch.Tensor,
    prime_tokens: torch.Tensor,
    *,
    seq_len: int,
    batch_tokens: int,
    byte_luts,
    device: torch.device,
    mixer: BackoffNgramMixer | None = None,
) -> dict[str, float]:
    if batch_tokens < seq_len:
        raise ValueError(f"batch_tokens must be >= seq_len, got {batch_tokens} vs {seq_len}")
    batch_seqs = max(1, batch_tokens // seq_len)
    total_nll = torch.zeros((), dtype=torch.float64, device=device)
    total_tokens = 0
    total_bytes = torch.zeros((), dtype=torch.float64, device=device)
    history_state = None
    if mixer is not None:
        max_context = max(mixer.config.orders) - 1
        history_state = mixer.new_state(prime_tokens[-max_context:])

    eval_start = time.perf_counter()
    with torch.inference_mode():
        total_seqs = (eval_tokens.numel() - 1) // seq_len
        for seq_start in range(0, total_seqs, batch_seqs):
            seq_end = min(seq_start + batch_seqs, total_seqs)
            raw_start = seq_start * seq_len
            raw_end = seq_end * seq_len + 1
            local = eval_tokens[raw_start:raw_end].to(device=device, dtype=torch.int64)
            x = local[:-1].reshape(-1, seq_len)
            y = local[1:].reshape(-1, seq_len)
            logits = model.forward_logits(x).reshape(-1, model.tok_emb.num_embeddings).float()
            if mixer is None:
                token_nll = F.cross_entropy(logits, y.reshape(-1), reduction="none")
            else:
                token_nll, history_state = mixer.score_sequence(logits, local.reshape(-1), history_state=history_state)
            total_nll += token_nll.sum().to(torch.float64)
            total_tokens += int(token_nll.numel())
            total_bytes += count_sentencepiece_token_bytes(local[:-1], local[1:], byte_luts).to(torch.float64).sum()

    val_loss = float((total_nll / total_tokens).item())
    val_bpb = float(total_nll.item() / (math.log(2.0) * total_bytes.item()))
    return {
        "val_loss": val_loss,
        "val_bpb": val_bpb,
        "tokens": float(total_tokens),
        "bytes": float(total_bytes.item()),
        "eval_seconds": time.perf_counter() - eval_start,
    }


def build_output_path(checkpoint: Path, output: str | None) -> Path:
    if output is not None:
        return Path(output)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("results") / "backoff_ngram_screen"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{checkpoint.stem}_{timestamp}.json"


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Screen BackoffNgramMixer against a cached causal checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to final_model.pt or final_model.int8.ptz")
    parser.add_argument("--data-path", default="./data/datasets/fineweb10B_sp1024")
    parser.add_argument("--val-pattern", default=None, help="Override validation shard glob")
    parser.add_argument("--tokenizer-path", default="./data/tokenizers/fineweb_1024_bpe.model")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    parser.add_argument("--offset-tokens", type=int, default=0)
    parser.add_argument("--max-val-tokens", type=int, default=65_536)
    parser.add_argument("--val-batch-tokens", type=int, default=8_192)
    parser.add_argument("--train-seq-len", type=int, default=1024)
    parser.add_argument("--min-promote-delta-bpb", type=float, default=0.0)
    parser.add_argument("--sweep", action="append", default=[], help="orders:weights, e.g. 2,3,4:0.20,0.15,0.10")
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--num-layers", type=int, default=9)
    parser.add_argument("--model-dim", type=int, default=512)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--num-kv-heads", type=int, default=4)
    parser.add_argument("--mlp-mult", type=int, default=2)
    parser.add_argument("--tie-embeddings", type=int, default=1)
    parser.add_argument("--tied-embed-init-std", type=float, default=0.005)
    parser.add_argument("--logit-softcap", type=float, default=30.0)
    parser.add_argument("--rope-base", type=float, default=10000.0)
    parser.add_argument("--qk-gain-init", type=float, default=1.5)
    return parser


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    device = pick_device(args.device)
    val_pattern = args.val_pattern or str(Path(args.data_path) / "fineweb_val_*.bin")

    if not args.tokenizer_path.endswith(".model"):
        raise ValueError(f"tokenizer_path must point to a SentencePiece .model, got {args.tokenizer_path}")
    sp = spm.SentencePieceProcessor(model_file=args.tokenizer_path)
    if int(sp.vocab_size()) != args.vocab_size:
        raise ValueError(f"vocab_size={args.vocab_size} does not match tokenizer vocab={int(sp.vocab_size())}")

    model = build_model(args, device)
    byte_luts = build_sentencepiece_luts(sp, args.vocab_size, device)
    full_tokens = load_validation_tokens(val_pattern, args.train_seq_len)
    eval_tokens, prime_tokens = slice_validation_tokens(
        full_tokens,
        seq_len=args.train_seq_len,
        offset_tokens=args.offset_tokens,
        max_tokens=args.max_val_tokens,
    )

    sweeps = [parse_sweep(raw) for raw in args.sweep] or [((2, 3, 4), (0.20, 0.15, 0.10))]
    baseline = evaluate_slice(
        model,
        eval_tokens,
        prime_tokens,
        seq_len=args.train_seq_len,
        batch_tokens=args.val_batch_tokens,
        byte_luts=byte_luts,
        device=device,
    )

    results = []
    for orders, weights in sweeps:
        mixer = BackoffNgramMixer(BackoffNgramConfig(vocab_size=args.vocab_size, orders=orders, weights=weights))
        metrics = evaluate_slice(
            model,
            eval_tokens,
            prime_tokens,
            seq_len=args.train_seq_len,
            batch_tokens=args.val_batch_tokens,
            byte_luts=byte_luts,
            device=device,
            mixer=mixer,
        )
        metrics["orders"] = list(orders)
        metrics["weights"] = list(weights)
        metrics["delta_bpb"] = metrics["val_bpb"] - baseline["val_bpb"]
        results.append(metrics)

    ranked = sorted(results, key=lambda item: item["delta_bpb"])
    best = ranked[0]
    recommendation = "promote" if best["delta_bpb"] < -args.min_promote_delta_bpb else "kill"

    payload = {
        "checkpoint": str(checkpoint),
        "device": str(device),
        "tokenizer_path": args.tokenizer_path,
        "val_pattern": val_pattern,
        "train_seq_len": args.train_seq_len,
        "val_batch_tokens": args.val_batch_tokens,
        "offset_tokens": args.offset_tokens,
        "max_val_tokens": args.max_val_tokens,
        "baseline": baseline,
        "results": ranked,
        "best_result": best,
        "recommendation": recommendation,
        "recommendation_reason": (
            f"best delta_bpb={best['delta_bpb']:.8f} "
            f"({'better' if best['delta_bpb'] < 0 else 'worse or flat'}) vs baseline"
        ),
    }
    output_path = build_output_path(checkpoint, args.output)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    print(f"baseline val_bpb={baseline['val_bpb']:.8f} eval_seconds={baseline['eval_seconds']:.2f}")
    for result in ranked:
        print(
            "mixer "
            f"orders={result['orders']} weights={result['weights']} "
            f"val_bpb={result['val_bpb']:.8f} delta_bpb={result['delta_bpb']:+.8f}"
        )
    print(f"recommendation={recommendation}")
    print(f"artifact={output_path}")


if __name__ == "__main__":
    main()
