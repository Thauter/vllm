"""Test-only source/wheel overlay. Not an installer or serving launcher."""
import argparse
from contracts.source_to_test import run

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--native-dir", required=True)
    parser.add_argument("test")
    parser.add_argument("test_args", nargs="*")
    args = parser.parse_args()
    run(args.source_dir, args.native_dir, args.test, args.test_args)

if __name__ == "__main__":
    main()
