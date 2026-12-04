"""Read GGUF mmproj metadata and tensor descriptors without loading weights."""

from collections import Counter
from pathlib import Path

from gguf import GGUFReader

_FIELDS = (
    "general.architecture",
    "general.type",
    "general.name",
    "clip.has_vision_encoder",
    "clip.projector_type",
    "clip.vision.image_size",
    "clip.vision.patch_size",
    "clip.vision.embedding_length",
    "clip.vision.feed_forward_length",
    "clip.vision.block_count",
    "clip.vision.attention.head_count",
    "clip.vision.spatial_merge_size",
    "clip.vision.projection_dim",
    "clip.vision.is_deepstack_layers",
)


def inspect(path: str) -> dict:
    source = Path(path)
    reader = GGUFReader(str(source))
    metadata = {}
    for name in _FIELDS:
        field = reader.get_field(name)
        metadata[name] = field.contents() if field else None
    if metadata["general.type"] != "mmproj" or not metadata["clip.has_vision_encoder"]:
        raise ValueError("GGUF is not a vision mmproj")
    descriptors = [
        {
            "name": tensor.name,
            "shape": [int(n) for n in tensor.shape],
            "dtype": tensor.tensor_type.name,
            "nbytes": int(tensor.n_bytes),
        }
        for tensor in reader.tensors
    ]
    stat = source.stat()
    return {
        "path": str(source),
        "file_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "metadata": metadata,
        "tensor_count": len(descriptors),
        "dtype_counts": dict(Counter(t["dtype"] for t in descriptors)),
        "tensors": descriptors,
    }
