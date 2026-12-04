"""Extract completed MTP draft and acceptance counts from engine metrics."""

_COUNTERS = {
    "vllm:spec_decode_num_draft_tokens": "draft_tokens",
    "vllm:spec_decode_num_accepted_tokens": "accepted_tokens",
}


def read(metrics) -> dict[str, int]:
    values = dict.fromkeys(_COUNTERS.values(), 0)
    for metric in metrics:
        if counter := _COUNTERS.get(metric.name):
            values[counter] += int(metric.value)
    return values
