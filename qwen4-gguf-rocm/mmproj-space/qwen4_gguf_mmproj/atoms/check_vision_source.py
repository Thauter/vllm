"""Reject a vision file whose size or modification time changed after planning."""

from pathlib import Path


def verify(inventory: dict) -> None:
    stat = Path(inventory["path"]).stat()
    if (
        stat.st_size != inventory["file_bytes"]
        or stat.st_mtime_ns != inventory["mtime_ns"]
    ):
        raise ValueError("mmproj changed after the vision plan was prepared")
