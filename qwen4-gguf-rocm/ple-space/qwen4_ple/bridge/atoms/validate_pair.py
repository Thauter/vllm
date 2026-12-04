"""Validate one supported Qwen4 GGUF split pair and PLE layout."""
def validate(first, second):
    first_suffix = "-00001-of-00002.gguf"
    second_suffix = "-00002-of-00002.gguf"
    if (first["architecture"] != "qwen4exp" or first["split_no"] != 0
            or second["split_no"] != 1 or first["split_count"] != 2
            or second["split_count"] != 2 or first["split_tensors"] != second["split_tensors"]):
        raise ValueError("unsupported GGUF split identity")
    if (not first["name"].endswith(first_suffix) or not second["name"].endswith(second_suffix)
            or first["name"][:-len(first_suffix)] != second["name"][:-len(second_suffix)]):
        raise ValueError("GGUF shard filenames do not identify the same model")
    ngram = first["ngram_size"]
    heads_per = first["heads_per_ngram"]
    heads = (ngram - 1) * heads_per
    sizes, offsets, multipliers = first["sizes"], first["offsets"], first["multipliers"]
    if ngram != 3 or heads_per != 8 or len(sizes) != heads or len(offsets) != heads or len(multipliers) != ngram:
        raise ValueError("unsupported Qwen4 PLE dimensions")
    if any(x <= 0 for x in sizes) or offsets[0] != 0:
        raise ValueError("invalid PLE head sizes or offsets")
    if any(offsets[i] != offsets[i - 1] + sizes[i - 1] for i in range(1, heads)):
        raise ValueError("PLE head ranges must be contiguous")
    padded = ((offsets[-1] + sizes[-1] + 511) // 512) * 512
    if padded != second["rows"]:
        raise ValueError("PLE head ranges do not match the table rows")
    return {**first, "rows": second["rows"], "second_path": second["path"],
            "second_fingerprint": second["fingerprint"], "embedding_width": heads * 128}
