"""Route GGUF records for the direct and GDN parts of the backbone."""

from ..atoms.map_direct_weights import map_weight as map_direct
from ..atoms.map_gdn_weights import map_weight as map_gdn


def map_weight(name: str, layers: list[str]) -> str | None:
    return map_direct(name, layers) or map_gdn(name, layers)
