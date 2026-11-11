"""Decompress archived outputs (*.csv.gz) next to themselves, for scripts that expect plain .csv files.
Run: python scripts/unpack_outputs.py
"""
import gzip
import shutil
from pathlib import Path

for gz in Path(__file__).resolve().parents[1].joinpath("results").rglob("*.csv.gz"):
    out = gz.with_suffix("")
    if not out.exists():
        with gzip.open(gz, "rb") as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst)
        print("unpacked", out.relative_to(gz.parents[len(gz.parents) - 1]))
