"""Recognize quantized final HC down/up projections."""


def map_final_hc(record, config):
    name = record.get("name")
    parts = {"output_hc_down.weight": "down", "output_hc_up.weight": "up"}
    part = parts.get(name)
    hidden, hc, rank = (config.get(k) for k in ("hidden_size", "hc_count", "hc_lowrank"))
    if part is None or any(type(x) is not int or x <= 0 for x in (hidden, hc, rank)):
        return None
    width, rows = ((hidden * hc, rank) if part == "down" else (rank, hidden * hc))
    if record.get("shape") != [width, rows] or record.get("type") not in ("Q8_0", "Q5_K"):
        return None
    block = 32 if record["type"] == "Q8_0" else 256
    if width % block:
        return None
    target = f"model.language_model.hyper_connection_mixer.input_mix_weight_{part}.weight"
    return f"model.language_model._gguf_hc_final_{part}.weight", target
