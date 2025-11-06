#!/usr/bin/env python3
"""
Ollama Tuner CLI
----------------
Utility for probing installed Ollama models and searching for launch configurations
that respect a VRAM ceiling (default 5.8 GB) while maximizing throughput.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

DATA_DIR = Path(__file__).resolve().parent / "data"
RESULTS_FILE = DATA_DIR / "results.json"
DEFAULT_VRAM_BUDGET_MB = 5800


class TunerError(RuntimeError):
    """Domain-specific error for CLI-friendly messaging."""


@dataclass
class GPUStats:
    name: str
    total_mb: int
    driver: Optional[str] = None
    source: str = "nvidia-smi"


@dataclass
class ModelInfo:
    name: str
    parameter_size: str
    size_mb: int


def normalize_model_name(name: str) -> str:
    """Strip tags like ':latest' for easier matching."""
    return name.split(":", 1)[0]


def get_ollama_host() -> str:
    """Return base URL for Ollama API."""
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    if not host.startswith("http://") and not host.startswith("https://"):
        host = f"http://{host}"
    return host.rstrip("/")


def infer_total_layers(model: ModelInfo) -> int:
    """
    Rough heuristic for transformer layer counts derived from parameter size.
    Keeps numbers in a realistic band so VRAM estimates react to gpu_layers tweaks.
    """
    match = re.search(r"([\d\.]+)\s*b", model.parameter_size.lower())
    if match:
        params_b = float(match.group(1))
        approx = int(round(max(params_b, 0.5) * 4.5))
    else:
        approx = int(round(model.size_mb / 200))
    return max(8, min(approx, 160))


@dataclass
class CandidateConfig:
    ctx: int
    gpu_layers: int
    draft_model: Optional[str]
    kv_cache_dtype: str
    threads: int
    temperature: float

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "CandidateConfig":
        return cls(
            ctx=int(payload["ctx"]),
            gpu_layers=int(payload["gpu_layers"]),
            draft_model=payload.get("draft_model"),
            kv_cache_dtype=payload["kv_cache_dtype"],
            threads=int(payload["threads"]),
            temperature=float(payload["temperature"]),
        )

    def signature(self) -> tuple:
        return (
            self.ctx,
            self.gpu_layers,
            self.draft_model or "",
            self.kv_cache_dtype,
            self.threads,
            round(self.temperature, 2),
        )

    def to_flags(self) -> List[str]:
        """Translate to `ollama run` `-c key=value` flags."""
        flags = [
            f"num_ctx={self.ctx}",
            f"gpu_layers={self.gpu_layers}",
            f"kv_cache_type={self.kv_cache_dtype}",
            f"num_thread={self.threads}",
            f"temperature={self.temperature}",
        ]
        if self.draft_model:
            flags.append(f"draft_model={self.draft_model}")
        return flags


@dataclass
class BenchmarkResult:
    config: CandidateConfig
    tokens_per_sec: float
    avg_latency_ms: float
    peak_vram_mb: float
    within_budget: bool
    budget_target_mb: int


def run_command(command: List[str], timeout: Optional[int] = None) -> subprocess.CompletedProcess:
    """Run command and capture stdout, raising on non-zero exit."""
    try:
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
            timeout=timeout,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        raise TunerError(
            f"Command failed: {' '.join(command)}\n{exc.stderr.strip()}"
        ) from exc
    except FileNotFoundError as exc:
        raise TunerError(
            f"Command not found: {command[0]}. Please ensure it is installed and on PATH."
        ) from exc
    return completed


def _detect_with_nvidia_smi() -> Optional[GPUStats]:
    if not shutil.which("nvidia-smi"):
        return None
    query = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = run_command(query)
    except TunerError:
        return None
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        return None
    parts = [part.strip() for part in lines[0].split(",")]
    if len(parts) < 3:
        return None
    name, total_mb, driver = parts[0], int(parts[1]), parts[2]
    return GPUStats(name=name, total_mb=total_mb, driver=driver, source="nvidia-smi")


def _detect_with_rocm_smi() -> Optional[GPUStats]:
    if not shutil.which("rocm-smi"):
        return None
    try:
        completed = run_command(
            ["rocm-smi", "--showproductname", "--showdriverversion", "--showmeminfo", "vram"]
        )
    except TunerError:
        return None
    text = completed.stdout
    name_match = re.search(r"Product Name\s*:\s*(.+)", text)
    driver_match = re.search(r"Driver (?:Version|version)\s*:\s*(.+)", text)
    mem_match = re.search(r"(\d+)\s*MB total VRAM", text)
    if not mem_match:
        return None
    total_mb = int(mem_match.group(1))
    name = name_match.group(1).strip() if name_match else "AMD GPU"
    driver = driver_match.group(1).strip() if driver_match else None
    return GPUStats(name=name, total_mb=total_mb, driver=driver, source="rocm-smi")


def detect_gpu() -> GPUStats:
    """
    Try multiple telemetry sources for GPU stats. Falls back to defaults if nothing detected.
    """
    for detector in (_detect_with_nvidia_smi, _detect_with_rocm_smi):
        stats = detector()
        if stats:
            return stats
    return GPUStats(
        name="Unknown GPU",
        total_mb=DEFAULT_VRAM_BUDGET_MB,
        driver=None,
        source="fallback",
    )


def list_models() -> List[ModelInfo]:
    """Use `ollama list --json` to enumerate installed models."""
    if not shutil.which("ollama"):
        raise TunerError("ollama CLI not found in PATH.")
    try:
        completed = run_command(["ollama", "list", "--json"])
    except TunerError as exc:
        if "unknown flag" not in str(exc).lower():
            raise
        completed = run_command(["ollama", "list"])
        return parse_plain_model_list(completed.stdout)
    models_raw = json.loads(completed.stdout)
    models: List[ModelInfo] = []
    for entry in models_raw:
        size_bytes = entry.get("size") or 0
        size_mb = int(size_bytes / (1024 * 1024))
        models.append(
            ModelInfo(
                name=entry["name"],
                parameter_size=entry.get("parameter_size", "?"),
                size_mb=size_mb,
            )
        )
    return models


def parse_plain_model_list(output: str) -> List[ModelInfo]:
    """Fallback parser for `ollama list` when `--json` is unavailable."""
    lines = [line.rstrip() for line in output.splitlines() if line.strip()]
    if len(lines) <= 1:
        return []
    models: List[ModelInfo] = []
    for line in lines[1:]:
        parts = re.split(r"\s{2,}", line.strip())
        if len(parts) < 3:
            continue
        name = parts[0]
        size_text = parts[2]
        size_mb = parse_size_to_mb(size_text)
        approx_param = f"{max(size_mb / 1024, 0.5):.1f}b"
        models.append(ModelInfo(name=name, parameter_size=approx_param, size_mb=size_mb))
    return models


def parse_size_to_mb(token: str) -> int:
    match = re.match(r"([\d\.]+)\s*([kmg]b)", token.strip().lower())
    if not match:
        return 0
    value = float(match.group(1))
    unit = match.group(2)
    multiplier = {"kb": 1 / 1024, "mb": 1, "gb": 1024}.get(unit, 1)
    return int(value * multiplier)


def estimate_vram_usage(model: ModelInfo, config: CandidateConfig) -> float:
    """
    Estimate VRAM usage (MB) based on a rule-of-thumb formula:
    base model size + ctx * bytes_per_token (kv cache) + safety margin.
    """
    total_layers = infer_total_layers(model)
    active_layers = max(0, min(config.gpu_layers, total_layers))
    gpu_fraction = active_layers / max(total_layers, 1)
    kv_bytes_per_token = 2.5 if config.kv_cache_dtype == "fp16" else 1.25
    kv_cache_mb = config.ctx * kv_bytes_per_token / 1024
    draft_overhead = 0.15 * model.size_mb if config.draft_model else 0
    active_weights_mb = model.size_mb * gpu_fraction
    safety_mb = 192 if active_layers == 0 else 256
    return active_weights_mb + kv_cache_mb + draft_overhead + safety_mb


def generate_candidates(
    model: ModelInfo,
    budget_mb: int,
    max_candidates: int,
    history: Optional[Dict[str, Any]] = None,
) -> List[CandidateConfig]:
    """Produce candidate configs filtered by VRAM estimate and seeded from history."""
    def clamp_ctx(value: int) -> int:
        return max(256, min(16384, value))

    def clamp_layers(value: int) -> int:
        return max(0, min(2000, value))

    seen = set()

    def add_candidate(cfg: CandidateConfig) -> bool:
        signature = cfg.signature()
        if signature in seen:
            return False
        est = estimate_vram_usage(model, cfg)
        if est <= budget_mb + 128:
            seen.add(signature)
            candidates.append(cfg)
            return len(candidates) >= max_candidates
        return False

    ctx_options = [256, 512, 1024]
    if budget_mb > 1800:
        ctx_options.append(2048)
    if budget_mb > 3200:
        ctx_options.append(4096)
    if budget_mb > 5200:
        ctx_options.append(8192)
    gpu_layer_options = [0, 2, 4, 8]
    if budget_mb > 1500:
        gpu_layer_options.append(16)
    if budget_mb > 2600:
        gpu_layer_options.append(32)
    if budget_mb > 4200:
        gpu_layer_options.append(64)
    if budget_mb > 6000:
        gpu_layer_options.append(1000)  # approx auto/offload everything
    kv_types = ["fp8", "fp16"]
    temps = [0.7, 0.9]
    candidates: List[CandidateConfig] = []

    if history:
        try:
            base_cfg = CandidateConfig.from_dict(history["config"])
            if add_candidate(base_cfg):
                return candidates
            ctx_deltas = [-1024, 1024]
            layer_deltas = [-16, 16, 128]
            temp_deltas = [-0.1, 0.1]
            for delta in ctx_deltas:
                mutated = CandidateConfig(
                    ctx=clamp_ctx(base_cfg.ctx + delta),
                    gpu_layers=base_cfg.gpu_layers,
                    draft_model=base_cfg.draft_model,
                    kv_cache_dtype=base_cfg.kv_cache_dtype,
                    threads=base_cfg.threads,
                    temperature=base_cfg.temperature,
                )
                if add_candidate(mutated):
                    return candidates
            for delta in layer_deltas:
                mutated = CandidateConfig(
                    ctx=base_cfg.ctx,
                    gpu_layers=clamp_layers(base_cfg.gpu_layers + delta),
                    draft_model=base_cfg.draft_model,
                    kv_cache_dtype=base_cfg.kv_cache_dtype,
                    threads=base_cfg.threads,
                    temperature=base_cfg.temperature,
                )
                if add_candidate(mutated):
                    return candidates
            for temp_delta in temp_deltas:
                mutated = CandidateConfig(
                    ctx=base_cfg.ctx,
                    gpu_layers=base_cfg.gpu_layers,
                    draft_model=base_cfg.draft_model,
                    kv_cache_dtype=base_cfg.kv_cache_dtype,
                    threads=base_cfg.threads,
                    temperature=max(0.1, min(1.5, base_cfg.temperature + temp_delta)),
                )
                if add_candidate(mutated):
                    return candidates
            toggled = CandidateConfig(
                ctx=base_cfg.ctx,
                gpu_layers=base_cfg.gpu_layers,
                draft_model=base_cfg.draft_model,
                kv_cache_dtype="fp8" if base_cfg.kv_cache_dtype == "fp16" else "fp16",
                threads=base_cfg.threads,
                temperature=base_cfg.temperature,
            )
            if add_candidate(toggled):
                return candidates
        except (KeyError, ValueError, TypeError):
            pass

    allow_draft = budget_mb > 3500 and "llama3" in model.name

    for ctx in ctx_options:
        for gpu_layers in gpu_layer_options:
            for kv in kv_types:
                for temp in temps:
                    draft = "llama3.2" if allow_draft else None
                    cfg = CandidateConfig(
                        ctx=ctx,
                        gpu_layers=gpu_layers,
                        draft_model=draft,
                        kv_cache_dtype=kv,
                        threads=os.cpu_count() or 8,
                        temperature=temp,
                    )
                    if add_candidate(cfg):
                        return candidates
    return candidates


def load_results() -> Dict[str, Any]:
    if not RESULTS_FILE.exists():
        return {}
    with RESULTS_FILE.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_results(payload: Dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with RESULTS_FILE.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def ensure_prompt(prompt_path: Optional[str]) -> str:
    if prompt_path:
        path = Path(prompt_path)
        if not path.exists():
            raise TunerError(f"Prompt file not found: {prompt_path}")
        return path.read_text(encoding="utf-8")
    return "Summarize the benefits of VRAM-aware inference configurations in 2 sentences."


def call_ollama_generate(
    model: ModelInfo,
    cfg: CandidateConfig,
    prompt: str,
    timeout: int,
) -> Dict[str, Any]:
    """Invoke Ollama's HTTP API for deterministic metrics."""
    payload = {
        "model": model.name,
        "prompt": prompt,
        "stream": False,
        "keepalive": "0",
        "options": {
            "num_ctx": cfg.ctx,
            "gpu_layers": cfg.gpu_layers,
            "kv_cache_type": cfg.kv_cache_dtype,
            "num_thread": cfg.threads,
            "temperature": cfg.temperature,
        },
    }
    if cfg.draft_model:
        payload["options"]["draft_model"] = cfg.draft_model
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url=f"{get_ollama_host()}/api/generate",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.URLError as exc:
        raise TunerError(f"Ollama HTTP request failed: {exc}") from exc
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise TunerError(f"Unexpected Ollama response: {body[:200]}") from exc


def monitor_vram(stop_event: threading.Event, sample_interval: float, peaks: List[float]) -> None:
    """Poll GPU telemetry while benchmark is running."""
    parser = None
    command: Optional[List[str]] = None

    if shutil.which("nvidia-smi"):
        command = [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ]

        def parser(output: str) -> Optional[float]:
            lines = [line.strip() for line in output.splitlines() if line.strip()]
            if not lines:
                return None
            return float(lines[0])

    elif shutil.which("rocm-smi"):
        command = ["rocm-smi", "--showmeminfo", "vram"]

        def parser(output: str) -> Optional[float]:
            match = re.search(r"(\d+)\s*MB used", output)
            return float(match.group(1)) if match else None

    if not command or parser is None:
        return

    while not stop_event.is_set():
        try:
            completed = run_command(command)
            used = parser(completed.stdout)
            if used is not None:
                peaks.append(used)
        except TunerError:
            pass
        time.sleep(sample_interval)


def benchmark_configuration(
    model: ModelInfo,
    cfg: CandidateConfig,
    prompt: str,
    timeout: int,
    budget_mb: int,
) -> BenchmarkResult:
    """Run a short ollama prompt via HTTP API and derive throughput metrics."""
    peaks: List[float] = []
    stop_event = threading.Event()
    monitor_thread = threading.Thread(
        target=monitor_vram, args=(stop_event, 0.25, peaks), daemon=True
    )
    monitor_thread.start()

    start = time.time()
    try:
        response = call_ollama_generate(model, cfg, prompt, timeout)
        end = time.time()
    finally:
        stop_event.set()
        monitor_thread.join(timeout=1)

    total_duration_s = response.get("total_duration", 0) / 1_000_000_000 or (end - start)
    eval_duration_s = response.get("eval_duration", 0) / 1_000_000_000
    tokens = response.get("eval_count", 0)
    duration_for_rate = eval_duration_s if eval_duration_s > 0 else max(total_duration_s, 1e-3)
    tokens_per_sec = tokens / duration_for_rate if duration_for_rate > 0 else 0.0
    avg_latency_ms = (
        (eval_duration_s / max(tokens, 1)) * 1000 if tokens > 0 else total_duration_s * 1000
    )
    peak_vram = max(peaks) if peaks else estimate_vram_usage(model, cfg)
    within = peak_vram <= budget_mb
    return BenchmarkResult(
        config=cfg,
        tokens_per_sec=tokens_per_sec,
        avg_latency_ms=avg_latency_ms,
        peak_vram_mb=peak_vram,
        within_budget=within,
        budget_target_mb=budget_mb,
    )


def record_benchmark(model_name: str, result: BenchmarkResult) -> None:
    payload = load_results()
    model_entry = payload.setdefault(model_name, {"benchmarks": []})
    serialized = {
        "config": asdict(result.config),
        "metrics": {
            "tokens_per_sec": result.tokens_per_sec,
            "avg_latency_ms": result.avg_latency_ms,
            "peak_vram_mb": result.peak_vram_mb,
            "within_budget": result.within_budget,
            "budget_target_mb": result.budget_target_mb,
        },
        "timestamp": time.time(),
    }
    model_entry["benchmarks"].append(serialized)
    best = sorted(
        model_entry["benchmarks"],
        key=lambda item: (item["metrics"]["within_budget"], item["metrics"]["tokens_per_sec"]),
        reverse=True,
    )
    model_entry["best_config"] = best[0]
    save_results(payload)


def cmd_scan(_: argparse.Namespace) -> None:
    gpu = detect_gpu()
    try:
        models = list_models()
    except TunerError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return
    results = load_results()
    if gpu:
        driver = gpu.driver or "n/a"
        print(
            f"GPU: {gpu.name} ({gpu.total_mb} MB) driver {driver} [source: {gpu.source}]"
        )
        if gpu.source == "fallback":
            print("  -> telemetry fallback in effect; relying on heuristics.")
    print(f"Discovered {len(models)} model(s):")
    for model in models:
        best = results.get(model.name, {}).get("best_config")
        best_summary = (
            f"{best['config']['ctx']} ctx, {best['metrics']['tokens_per_sec']:.2f} tok/s"
            if best
            else "no benchmark yet"
        )
        print(f" - {model.name:<20} size {model.size_mb:>5} MB | {best_summary}")


def cmd_tune(args: argparse.Namespace) -> None:
    prompt = ensure_prompt(args.prompt)
    gpu = detect_gpu()
    budget = min(args.budget_mb, gpu.total_mb)
    driver = gpu.driver or "n/a"
    print(
        f"Detected GPU: {gpu.name} ({gpu.total_mb} MB) driver {driver} [source: {gpu.source}]"
    )
    if gpu.source == "fallback":
        print(
            "[warn] GPU telemetry not available; using requested budget only.",
            file=sys.stderr,
        )
    try:
        models = list_models()
    except TunerError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return
    history_blob = load_results()
    target_name = args.model
    target_models: List[ModelInfo] = []
    for model in models:
        if target_name == "all":
            target_models.append(model)
            continue
        if target_name == model.name or target_name == normalize_model_name(model.name):
            target_models.append(model)
    if not target_models:
        print(f"No models matching '{args.model}'.")
        return

    for model in target_models:
        print(f"\n=== Tuning {model.name} (target ≤ {budget} MB) ===")
        prior = history_blob.get(model.name, {}).get("best_config") if history_blob else None
        candidates = generate_candidates(model, budget, args.max_candidates, history=prior)
        if not candidates:
            print("No viable configurations under budget. Consider lowering ctx or budget.")
            continue
        for idx, cfg in enumerate(candidates, start=1):
            est = estimate_vram_usage(model, cfg)
            print(
                f"[{idx}/{len(candidates)}] ctx={cfg.ctx} gpu_layers={cfg.gpu_layers} "
                f"kv={cfg.kv_cache_dtype} temp={cfg.temperature} est_vram={est:.0f} MB"
            )
            if args.dry_run:
                continue
            try:
                result = benchmark_configuration(
                    model, cfg, prompt, timeout=args.timeout, budget_mb=budget
                )
            except TunerError as exc:
                print(f"  -> benchmark failed: {exc}")
                continue
            record_benchmark(model.name, result)
            status = "✅" if result.within_budget else "⚠️"
            print(
                f"  -> {status} {result.tokens_per_sec:.2f} tok/s "
                f"avg {result.avg_latency_ms:.1f} ms | peak {result.peak_vram_mb:.0f} MB"
            )
        if args.dry_run:
            print("Dry-run complete. Use without --dry-run to execute benchmarks.")


def cmd_apply(args: argparse.Namespace) -> None:
    results = load_results()
    best = results.get(args.model, {}).get("best_config")
    if not best:
        print(f"No stored configuration for model '{args.model}'. Run tune first.")
        return
    cfg = best["config"]
    print("# Copy the snippet into a Modelfile or use via `ollama run -c key=value` flags")
    for key, value in cfg.items():
        print(f"-c {key}={value}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VRAM-aware Ollama configuration tuner.")
    subparsers = parser.add_subparsers(dest="command")

    scan = subparsers.add_parser("scan", help="List installed models and current best configs.")
    scan.set_defaults(func=cmd_scan)

    tune = subparsers.add_parser("tune", help="Search for configs for a model (or all).")
    tune.add_argument("model", help="Model name or 'all'.")
    tune.add_argument("--budget-mb", type=int, default=DEFAULT_VRAM_BUDGET_MB)
    tune.add_argument("--max-candidates", type=int, default=6)
    tune.add_argument("--prompt", help="Path to prompt file used for benchmarking.")
    tune.add_argument("--timeout", type=int, default=120, help="Seconds per benchmark.")
    tune.add_argument("--dry-run", action="store_true", help="Plan configs without running benchmarks.")
    tune.set_defaults(func=cmd_tune)

    apply_cmd = subparsers.add_parser("apply", help="Print best-known config for a model.")
    apply_cmd.add_argument("model", help="Model name.")
    apply_cmd.set_defaults(func=cmd_apply)

    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 1
    try:
        args.func(args)
    except TunerError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
