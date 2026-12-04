"""Compare model parameters with vLLM's checkpoint load report."""

_EXPERT_PARAMS = {"w13_weight", "w2_weight", "w13_weight_type", "w2_weight_type"}


def verify(named_parameters, loaded: set[str] | None) -> None:
    if loaded is None:
        raise ValueError("Qwen4 model returned no parameter load report")
    missing = []
    for name in named_parameters:
        reported = name
        prefix, separator, suffix = name.rpartition(".mlp.experts.routed_experts.")
        if separator and suffix in _EXPERT_PARAMS:
            # MoERunner.load_weights forwards its child loader's relative names.
            reported = f"{prefix}.mlp.experts.{suffix}"
        if name not in loaded and reported not in loaded:
            missing.append(name)
    if missing:
        raise ValueError(
            f"Qwen4 model did not load {len(missing)} parameters: "
            f"{sorted(missing)[:12]}"
        )
