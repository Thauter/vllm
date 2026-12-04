"""Cover real MoERunner report aliases and rejection of missing parameters."""

from qwen4_gguf_engine.atoms.verify_loaded_parameters import verify

BASE = "language_model.model.layers.0.mlp."
ROUTED = BASE + "experts.routed_experts."
REPORT = BASE + "experts."
NAMES = [ROUTED + "w13_weight", ROUTED + "w2_weight_type", BASE + "gate.weight"]
LOADED = {REPORT + "w13_weight", REPORT + "w2_weight_type", BASE + "gate.weight"}


def main() -> None:
    verify(NAMES, LOADED)
    for missing in LOADED:
        try:
            verify(NAMES, LOADED - {missing})
        except ValueError as error:
            assert "did not load 1 parameters" in str(error)
        else:
            raise AssertionError(f"Failed to reject missing parameter {missing}")
    print("PASS: routed expert aliases preserve missing-parameter checks")


if __name__ == "__main__":
    main()
