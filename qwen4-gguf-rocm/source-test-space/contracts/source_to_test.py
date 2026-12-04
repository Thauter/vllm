"""Handoff: load the requested fork with wheel natives, then execute a test."""
import runpy
import sys
from atoms.load_fork import load_source

def run(source_dir: str, native_dir: str, test_path: str, args: list[str]) -> None:
    loaded = load_source(source_dir, native_dir)
    print("TEST VLLM PYTHON SOURCE:", loaded, flush=True)
    print("TEST NATIVE EXTENSION DIRECTORY:", native_dir, flush=True)
    sys.argv = [test_path, *args]
    runpy.run_path(test_path, run_name="__main__")
