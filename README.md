## Ollama Tuner

Python CLI for exploring VRAM-aware launch configurations for locally installed Ollama models. It discovers the GPU budget, enumerates candidate settings (context window, gpu layers, kv cache precision, optional draft models, etc.), benchmarks each combo, and stores telemetry to `data/results.json`.

### Features

- `scan`: list installed models plus best-known configs (if any).
- `tune`: search configs for a specific model (or `all`), respect a VRAM ceiling (default 5.8 GB), and optionally run in `--dry-run` mode to preview candidates. The search seeds itself from previously recorded best configs and perturbs those settings before falling back to generic heuristics.
- `apply`: print the `-c key=value` flags needed to reuse the best benchmarked config.

### Requirements

- Python 3.9+
- `ollama` CLI in `$PATH`
- `nvidia-smi` (preferred) or `rocm-smi` for VRAM telemetry. If neither is available the tuner still works, but VRAM usage is estimated heuristically.

### Usage

```bash
python tuner.py scan
python tuner.py tune llama3 --budget-mb 5800 --max-candidates 8
python tuner.py tune all --dry-run
python tuner.py apply llama3
```

`tune` accepts `--prompt path/to/prompt.txt` to supply your own benchmark prompt and `--timeout` to cap each run. Results and metrics are appended to `data/results.json` allowing subsequent runs to skip unchanged configs.

### Roadmap

- Persist raw throughput samples for richer analysis.
- Add more telemetry backends (Apple Metal, intel_gpu_top) for broader hardware support.
- Add heuristics that adapt candidate generation based on previous runs.
