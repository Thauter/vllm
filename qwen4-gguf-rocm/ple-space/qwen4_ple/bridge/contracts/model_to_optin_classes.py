"""Create explicit Qwen4 subclasses with isolated constructor dependencies.

The Qwen4ExpModel constructor is wrapped by vLLM's compilation decorator.
For the supported layout, copy the wrapper and replace only its private
old_init closure with a copy whose globals contain our private decoder.
Neither original function, closure cell, class nor module is modified.
This prepares classes only; it does not register a model or load weights.
"""
import types
from vllm.models.qwen4_exp.amd import model, ple_layer

def _cell(value):
    return (lambda: value).__closure__[0]

def _copy_function(function, namespace=None, closure=None):
    result = types.FunctionType(
        function.__code__, namespace if namespace is not None else function.__globals__,
        function.__name__, function.__defaults__,
        closure if closure is not None else function.__closure__,
    )
    result.__kwdefaults__ = function.__kwdefaults__
    result.__annotations__ = function.__annotations__.copy()
    result.__module__ = function.__module__
    result.__qualname__ = function.__qualname__
    result.__doc__ = function.__doc__
    result.__dict__.update(function.__dict__)
    return result

def _replace_constructor_symbol(base, symbol, replacement):
    original = base.__init__
    if symbol in original.__globals__:
        namespace = original.__globals__.copy()
        namespace[symbol] = replacement
        initializer = _copy_function(original, namespace=namespace)
    else:
        # vLLM 0.30 support_torch_compile wrapper captures old_init in a cell.
        freevars = original.__code__.co_freevars
        if "old_init" not in freevars or original.__closure__ is None:
            raise RuntimeError(f"unsupported vLLM constructor: {base.__name__} lacks {symbol}")
        position = freevars.index("old_init")
        captured = original.__closure__[position].cell_contents
        if not isinstance(captured, types.FunctionType) or symbol not in captured.__globals__:
            raise RuntimeError(f"unsupported vLLM decorated constructor: {base.__name__} lacks {symbol}")
        namespace = captured.__globals__.copy()
        namespace[symbol] = replacement
        new_old_init = _copy_function(captured, namespace=namespace)
        cells = list(original.__closure__)
        cells[position] = _cell(new_old_init)
        initializer = _copy_function(original, closure=tuple(cells))
    if base is model.Qwen4ExpModel:
        # Fail before allocating any model weights when the caller supplies a
        # configuration outside this proof's supported execution modes.
        wrapped = initializer
        def initializer(self, *args, **kwargs):
            from vllm.config.compilation import CompilationMode, CUDAGraphMode
            vc = kwargs.get("vllm_config")
            if vc is None:
                raise ValueError("vllm_config must be passed explicitly")
            if (vc.parallel_config.tensor_parallel_size != 1 or
                vc.compilation_config.mode != CompilationMode.NONE or
                vc.compilation_config.cudagraph_mode != CUDAGraphMode.NONE):
                raise ValueError("experimental PLE model requires TP=1 and eager mode without CUDA graphs")
            return wrapped(self, *args, **kwargs)
    return type("Experimental" + base.__name__, (base,), {"__init__": initializer})

def make_classes(ngram_class):
    ple = _replace_constructor_symbol(ple_layer.Qwen4ExpPLELayer,
                                      "Qwen4ExpNGramEmbedding", ngram_class)
    decoder = _replace_constructor_symbol(model.Qwen4ExpDecoderLayer,
                                          "Qwen4ExpPLELayer", ple)
    core = _replace_constructor_symbol(model.Qwen4ExpModel,
                                       "Qwen4ExpDecoderLayer", decoder)
    causal = _replace_constructor_symbol(model.Qwen4ExpForCausalLM,
                                         "Qwen4ExpModel", core)
    multimodal = _replace_constructor_symbol(model.Qwen4ExpForConditionalGeneration,
                                             "Qwen4ExpForCausalLM", causal)
    return {"ple": ple, "decoder": decoder, "core": core, "causal": causal,
            "multimodal": multimodal}
