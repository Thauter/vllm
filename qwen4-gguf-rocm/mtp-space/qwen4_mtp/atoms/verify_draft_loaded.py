"""Require the draft loader to report every registered parameter."""


def verify(named_parameters, loaded):
    if not isinstance(loaded, set):
        raise ValueError("MTP draft returned no complete load report")
    expert_names = {"w13_weight", "w2_weight", "w13_weight_type", "w2_weight_type"}
    missing = []
    for name in named_parameters:
        prefix, sep, suffix = name.rpartition(".mlp.experts.routed_experts.")
        alternative = (
            f"{prefix}.mlp.experts.{suffix}" if sep and suffix in expert_names else name
        )
        if name not in loaded and alternative not in loaded:
            missing.append(name)
    if missing:
        raise ValueError(
            f"unloaded MTP draft parameters ({len(missing)}): {sorted(missing)[:12]}"
        )
