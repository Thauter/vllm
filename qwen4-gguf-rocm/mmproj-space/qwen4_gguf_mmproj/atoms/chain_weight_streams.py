"""Chain text and vision streams while rejecting incorrect namespace handoffs."""


def combine(text_weights, vision_weights):
    for name, weight in text_weights:
        if not (
            name.startswith("model.language_model.") or name.startswith("lm_head.")
        ):
            raise ValueError(f"unexpected text weight namespace: {name}")
        yield name, weight
    for name, weight in vision_weights:
        if not name.startswith("model.visual."):
            raise ValueError(f"unexpected vision weight namespace: {name}")
        yield name, weight
