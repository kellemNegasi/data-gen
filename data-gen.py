"""Backward-compatible script entrypoint for the refactored data generator.

The generator implementation now lives in the `data_gen` package so the code is
split into self-contained modules with clear responsibilities.
"""

from __future__ import annotations

from data_gen.cli import main


if __name__ == "__main__":
    main()
