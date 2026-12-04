"""Load a local image in the RGB layout expected by the vision processor."""

from pathlib import Path

from PIL import Image


def read(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")
