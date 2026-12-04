"""Copy local tokenizer and processor assets into the scratch model directory."""

from pathlib import Path
from shutil import copyfile

_REQUIRED = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
)


def stage(source: Path, destination: Path) -> None:
    for name in _REQUIRED:
        path = source / name
        if not path.is_file():
            raise FileNotFoundError(path)
        copyfile(path, destination / name)
