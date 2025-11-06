from tuner import (
    CandidateConfig,
    ModelInfo,
    estimate_vram_usage,
    generate_candidates,
)


def make_model(name: str = "llama3.2-vision:latest", size_mb: int = 3500) -> ModelInfo:
    return ModelInfo(name=name, parameter_size="3b", size_mb=size_mb)


def base_config(**overrides):
    cfg = CandidateConfig(
        ctx=512,
        gpu_layers=0,
        draft_model=None,
        kv_cache_dtype="fp8",
        threads=4,
        temperature=0.7,
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def test_estimate_vram_usage_handles_cpu_offload():
    model = make_model()
    cfg = base_config(gpu_layers=0, ctx=512)
    est = estimate_vram_usage(model, cfg)
    assert est < 400  # should be well under 1 GB for CPU-only mode


def test_generate_candidates_includes_low_vram_options():
    model = make_model()
    candidates = generate_candidates(model, budget_mb=900, max_candidates=6)
    assert candidates, "expected at least one low-budget candidate"
    assert any(cfg.gpu_layers <= 4 for cfg in candidates)
    assert all(
        estimate_vram_usage(model, cfg) <= 900 + 128 for cfg in candidates
    ), "candidate exceeds budget buffer"
