"""Expose a temporary config directory to the vLLM Hugging Face parser."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from ..atoms.write_model_config import write
from .source_to_normalized_config import run as normalize_source


@contextmanager
def open_config(source: Path) -> Iterator[Path]:
    config = normalize_source(source)
    with TemporaryDirectory(prefix="qwen4-gguf-config-") as directory:
        yield write(config, Path(directory))
