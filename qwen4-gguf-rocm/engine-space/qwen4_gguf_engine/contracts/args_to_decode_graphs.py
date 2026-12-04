"""Configure resident HIP decode graphs using the engine scheduler limits."""

from qwen4_ple.atoms.execution_mode import DECODE_GRAPH_MAX_CONTEXT

from vllm.config.compilation import CompilationConfig, CompilationMode, CUDAGraphMode


def enable(args, *, max_capture_requests=4):
    if type(max_capture_requests) is not int or max_capture_requests < 1:
        raise ValueError("max_capture_requests must be a positive integer")
    if args.model_loader_extra_config.get("ple_storage") != "resident":
        raise ValueError("Decode graphs require resident PLE")
    if (
        type(args.max_model_len) is not int
        or not 1 <= args.max_model_len <= DECODE_GRAPH_MAX_CONTEXT
    ):
        raise ValueError(
            f"Decode graphs support context limits up to {DECODE_GRAPH_MAX_CONTEXT}"
        )
    args.model_loader_extra_config["decode_graphs"] = True
    speculative = args.speculative_config
    width = 1
    if speculative:
        width += speculative["num_speculative_tokens"]
        draft_options = speculative["draft_load_config"]["model_loader_extra_config"]
        draft_options["decode_graphs"] = True
    capture_tokens = min(args.max_num_seqs, max_capture_requests) * width
    args.enforce_eager = False
    args.compilation_config = CompilationConfig(
        mode=CompilationMode.NONE,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        cudagraph_capture_sizes=list(range(1, capture_tokens + 1)),
    )
