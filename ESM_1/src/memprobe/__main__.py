"""Dispatch python -m memprobe to cli.main without training or loading models on import."""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
