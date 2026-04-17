from __future__ import annotations

import argparse
import os
import py_compile
import re
import shutil
import subprocess
import sys
import sysconfig
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import sentencepiece as spm
import torch

from train_gpt import load_data_shard, load_validation_tokens


FINAL_BPB_RE = re.compile(r"final_int8_zlib_roundtrip_exact val_loss:(\S+) val_bpb:(\S+)")
STEP_AVG_RE = re.compile(r"step:\d+/\d+ .* step_avg:(\S+)ms")
SIZE_RE = re.compile(r"Total submission size int8\+zlib: (\d+) bytes")


@dataclass(frozen=True)
class SmokeSpec:
    name: str
    nproc_per_node: int
    use_cmod: bool


@dataclass(frozen=True)
class SmokeResult:
    name: str
    log_path: Path
    final_bpb: float
    step_avg_ms: float | None
    total_submission_size_bytes: int | None


@dataclass(frozen=True)
class StaticCheckSummary:
    gpu_names: tuple[str, ...]
    torch_version: str
    python_version: str
    train_shards: int
    val_shards: int
    tokenizer_vocab_size: int


def parse_final_metrics(log_text: str) -> SmokeResult:
    bpb_match = FINAL_BPB_RE.search(log_text)
    if bpb_match is None:
        raise ValueError("Missing final_int8_zlib_roundtrip_exact line")
    _, bpb_text = bpb_match.groups()
    final_bpb = float(bpb_text)
    if not torch.isfinite(torch.tensor(final_bpb)):
        raise ValueError(f"Non-finite final_bpb: {final_bpb}")
    step_matches = STEP_AVG_RE.findall(log_text)
    size_matches = SIZE_RE.findall(log_text)
    return SmokeResult(
        name="",
        log_path=Path(),
        final_bpb=final_bpb,
        step_avg_ms=float(step_matches[-1]) if step_matches else None,
        total_submission_size_bytes=int(size_matches[-1]) if size_matches else None,
    )


def _require_path(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def _require_python_header() -> None:
    include_dir = Path(sysconfig.get_paths()["include"])
    include_header = include_dir / "Python.h"
    if include_header.exists():
        return
    for env_name in ("C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH"):
        env_value = os.environ.get(env_name, "")
        for entry in env_value.split(":"):
            if entry and (Path(entry) / "Python.h").exists():
                return
    raise FileNotFoundError(
        "Python.h not found in sysconfig include dir or include-path env vars; "
        "set C_INCLUDE_PATH/CPLUS_INCLUDE_PATH before compile smoke runs"
    )


def _compile_python_sources(repo_root: Path) -> None:
    targets = [repo_root / "train_gpt.py"]
    targets.extend(sorted((repo_root / "src").glob("*.py")))
    for target in targets:
        py_compile.compile(str(target), doraise=True)


def _check_tokenizer(tokenizer_path: Path, vocab_size: int) -> int:
    _require_path(tokenizer_path, "Tokenizer model")
    if tokenizer_path.suffix != ".model":
        raise ValueError(f"Tokenizer must be a SentencePiece .model file, got {tokenizer_path}")
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    actual_vocab_size = int(sp.vocab_size())
    if actual_vocab_size != vocab_size:
        raise ValueError(f"VOCAB_SIZE={vocab_size} does not match tokenizer vocab_size={actual_vocab_size}")
    return actual_vocab_size


def _glob_count(directory: Path, pattern: str) -> int:
    return len(list(directory.glob(pattern)))


def _check_dataset(data_path: Path, train_seq_len: int, val_token_limit: int) -> tuple[int, int]:
    _require_path(data_path, "Data path")
    train_files = sorted(data_path.glob("fineweb_train_*.bin"))
    val_files = sorted(data_path.glob("fineweb_val_*.bin"))
    if not train_files:
        raise FileNotFoundError(f"No training shards found in {data_path}")
    if not val_files:
        raise FileNotFoundError(f"No validation shards found in {data_path}")
    load_data_shard(train_files[0])
    load_data_shard(val_files[0])
    load_validation_tokens(str(data_path / "fineweb_val_*.bin"), train_seq_len, val_token_limit)
    return len(train_files), len(val_files)


def _query_gpu_names() -> tuple[str, ...]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for H100 preflight")
    return tuple(str(torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count()))


def run_static_checks(
    *,
    repo_root: Path,
    data_path: Path,
    tokenizer_path: Path,
    vocab_size: int,
    expected_gpus: int,
    gpu_name_substring: str,
    train_seq_len: int,
    val_token_limit: int,
) -> StaticCheckSummary:
    _require_path(repo_root / "train_gpt.py", "train_gpt.py")
    _require_path(repo_root / "src", "src directory")
    if shutil.which("torchrun") is None:
        raise FileNotFoundError("torchrun not found in PATH")
    _require_python_header()
    _compile_python_sources(repo_root)
    tokenizer_vocab_size = _check_tokenizer(tokenizer_path, vocab_size)
    train_shards, val_shards = _check_dataset(data_path, train_seq_len, val_token_limit)
    if not torch.distributed.is_nccl_available():
        raise RuntimeError("torch.distributed NCCL backend is unavailable")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("bfloat16 is required")
    gpu_names = _query_gpu_names()
    if len(gpu_names) < expected_gpus:
        raise RuntimeError(f"Expected at least {expected_gpus} visible GPUs, found {len(gpu_names)}")
    if gpu_name_substring:
        mismatches = [name for name in gpu_names[:expected_gpus] if gpu_name_substring not in name]
        if mismatches:
            raise RuntimeError(f"GPU name check failed; expected substring {gpu_name_substring!r}, got {mismatches}")
    return StaticCheckSummary(
        gpu_names=gpu_names,
        torch_version=torch.__version__,
        python_version=sys.version.split()[0],
        train_shards=train_shards,
        val_shards=val_shards,
        tokenizer_vocab_size=tokenizer_vocab_size,
    )


def _smoke_env(args: argparse.Namespace, spec: SmokeSpec, run_id: str) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "RUN_ID": run_id,
            "DATA_PATH": str(args.data_path),
            "TOKENIZER_PATH": str(args.tokenizer_path),
            "VOCAB_SIZE": str(args.vocab_size),
            "ENABLE_TORCH_COMPILE": "1",
            "TRAIN_SEQ_LEN": str(args.smoke_train_seq_len),
            "TRAIN_BATCH_TOKENS": str(args.smoke_train_batch_tokens),
            "VAL_BATCH_SIZE": str(args.smoke_val_batch_size),
            "VAL_TOKEN_LIMIT": str(args.smoke_val_token_limit),
            "NUM_LAYERS": str(args.smoke_num_layers),
            "MODEL_DIM": str(args.smoke_model_dim),
            "NUM_HEADS": str(args.smoke_num_heads),
            "NUM_KV_HEADS": str(args.smoke_num_kv_heads),
            "MLP_MULT": str(args.smoke_mlp_mult),
            "ITERATIONS": str(args.smoke_iterations),
            "WARMUP_STEPS": str(args.smoke_warmup_steps),
            "WARMDOWN_ITERS": "0",
            "VAL_LOSS_EVERY": str(args.smoke_iterations),
            "TRAIN_LOG_EVERY": "1",
            "MAX_WALLCLOCK_SECONDS": "0",
            "SEED": str(args.seed),
        }
    )
    if spec.use_cmod:
        env.update(
            {
                "USE_CMOD": "1",
                "CMOD_CHUNK_SIZE": str(args.cmod_chunk_size),
                "CMOD_RECURRENCE_TYPE": args.cmod_recurrence_type,
            }
        )
    else:
        env.pop("USE_CMOD", None)
        env.pop("CMOD_CHUNK_SIZE", None)
        env.pop("CMOD_RECURRENCE_TYPE", None)
    return env


def build_torchrun_command(args: argparse.Namespace, spec: SmokeSpec) -> list[str]:
    return [
        "torchrun",
        "--standalone",
        f"--nproc_per_node={spec.nproc_per_node}",
        "train_gpt.py",
    ]


def run_smoke(repo_root: Path, args: argparse.Namespace, spec: SmokeSpec, logs_dir: Path) -> SmokeResult:
    logs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_id = f"{spec.name}_{timestamp}"
    log_path = logs_dir / f"{run_id}.log"
    env = _smoke_env(args, spec, run_id)
    cmd = build_torchrun_command(args, spec)
    process = subprocess.Popen(
        cmd,
        cwd=repo_root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    output_lines: list[str] = []
    assert process.stdout is not None
    with log_path.open("w", encoding="utf-8") as handle:
        for line in process.stdout:
            sys.stdout.write(line)
            handle.write(line)
            output_lines.append(line)
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"{spec.name} failed with exit code {return_code}; see {log_path}")
    parsed = parse_final_metrics("".join(output_lines))
    return SmokeResult(
        name=spec.name,
        log_path=log_path,
        final_bpb=parsed.final_bpb,
        step_avg_ms=parsed.step_avg_ms,
        total_submission_size_bytes=parsed.total_submission_size_bytes,
    )


def _print_static_summary(summary: StaticCheckSummary) -> None:
    print("Static checks passed")
    print(f"Python: {summary.python_version}")
    print(f"PyTorch: {summary.torch_version}")
    print(f"Tokenizer vocab size: {summary.tokenizer_vocab_size}")
    print(f"Train shards: {summary.train_shards}")
    print(f"Val shards: {summary.val_shards}")
    for idx, name in enumerate(summary.gpu_names):
        print(f"GPU{idx}: {name}")


def _print_smoke_summary(results: Iterable[SmokeResult]) -> None:
    print("Smoke summary")
    for result in results:
        step_avg = "n/a" if result.step_avg_ms is None else f"{result.step_avg_ms:.2f}ms"
        size = "n/a" if result.total_submission_size_bytes is None else str(result.total_submission_size_bytes)
        print(
            f"- {result.name}: val_bpb={result.final_bpb:.8f} step_avg={step_avg} "
            f"size_int8_zlib={size} log={result.log_path}"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fail-fast H100 preflight for parameter-golf")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data-path", type=Path, default=Path("./data/datasets/fineweb10B_sp1024"))
    parser.add_argument("--tokenizer-path", type=Path, default=Path("./data/tokenizers/fineweb_1024_bpe.model"))
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--expected-gpus", type=int, default=8)
    parser.add_argument("--gpu-name-substring", type=str, default="H100")
    parser.add_argument("--logs-dir", type=Path, default=Path("./preflight_logs"))
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--smoke-train-seq-len", type=int, default=128)
    parser.add_argument("--smoke-train-batch-tokens", type=int, default=4096)
    parser.add_argument("--smoke-val-batch-size", type=int, default=4096)
    parser.add_argument("--smoke-val-token-limit", type=int, default=4096)
    parser.add_argument("--smoke-num-layers", type=int, default=6)
    parser.add_argument("--smoke-model-dim", type=int, default=256)
    parser.add_argument("--smoke-num-heads", type=int, default=4)
    parser.add_argument("--smoke-num-kv-heads", type=int, default=2)
    parser.add_argument("--smoke-mlp-mult", type=int, default=2)
    parser.add_argument("--smoke-iterations", type=int, default=2)
    parser.add_argument("--smoke-warmup-steps", type=int, default=1)
    parser.add_argument("--cmod-chunk-size", type=int, default=32)
    parser.add_argument("--cmod-recurrence-type", type=str, default="gru")
    parser.add_argument(
        "--mode",
        choices=("static", "baseline-1gpu", "baseline-8gpu", "cmod-8gpu", "full"),
        default="full",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    data_path = args.data_path.resolve()
    tokenizer_path = args.tokenizer_path.resolve()
    logs_dir = args.logs_dir.resolve()

    smoke_specs: list[SmokeSpec] = []
    if args.mode in {"baseline-1gpu", "full"}:
        smoke_specs.append(SmokeSpec(name="baseline_1gpu_compile_smoke", nproc_per_node=1, use_cmod=False))
    if args.mode in {"baseline-8gpu", "full"}:
        smoke_specs.append(
            SmokeSpec(name="baseline_8gpu_compile_smoke", nproc_per_node=args.expected_gpus, use_cmod=False)
        )
    if args.mode in {"cmod-8gpu", "full"}:
        smoke_specs.append(SmokeSpec(name="cmod_8gpu_compile_smoke", nproc_per_node=args.expected_gpus, use_cmod=True))

    if args.dry_run:
        for spec in smoke_specs:
            cmd = build_torchrun_command(args, spec)
            env = _smoke_env(args, spec, f"{spec.name}_DRYRUN")
            print(f"[dry-run] {' '.join(cmd)}")
            for key in (
                "RUN_ID",
                "DATA_PATH",
                "TOKENIZER_PATH",
                "VOCAB_SIZE",
                "ENABLE_TORCH_COMPILE",
                "TRAIN_SEQ_LEN",
                "TRAIN_BATCH_TOKENS",
                "VAL_BATCH_SIZE",
                "VAL_TOKEN_LIMIT",
                "NUM_LAYERS",
                "MODEL_DIM",
                "NUM_HEADS",
                "NUM_KV_HEADS",
                "MLP_MULT",
                "ITERATIONS",
                "WARMUP_STEPS",
                "USE_CMOD",
                "CMOD_CHUNK_SIZE",
                "CMOD_RECURRENCE_TYPE",
            ):
                if key in env:
                    print(f"  {key}={env[key]}")
        return 0

    summary = run_static_checks(
        repo_root=repo_root,
        data_path=data_path,
        tokenizer_path=tokenizer_path,
        vocab_size=args.vocab_size,
        expected_gpus=1 if args.mode == "baseline-1gpu" else args.expected_gpus,
        gpu_name_substring=args.gpu_name_substring,
        train_seq_len=args.smoke_train_seq_len,
        val_token_limit=args.smoke_val_token_limit,
    )
    _print_static_summary(summary)
    if args.mode == "static":
        return 0

    results = [run_smoke(repo_root, args, spec, logs_dir) for spec in smoke_specs]
    _print_smoke_summary(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
