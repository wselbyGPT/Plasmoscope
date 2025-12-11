#!/usr/bin/env python3
"""
inspect_gb.py — quick printout of plasmid features.

Usage (from project root):
    python3 scripts/inspect_gb.py
"""

from pathlib import Path
from Bio import SeqIO

RAW_DIR = Path("data/raw")


def inspect_file(path: Path):
    record = SeqIO.read(path, "genbank")
    print(f"=== {path.name} ===")
    print(f"ID: {record.id}")
    print(f"Length: {len(record.seq)} bp")
    print("Features:")
    for feat in record.features:
        print(f"  - {feat.type:12s} {feat.location}")
    print()


def main():
    gb_files = sorted(RAW_DIR.glob("*.gb*"))
    if not gb_files:
        print(f"[!] No GenBank files found in {RAW_DIR}")
        return
    for gb in gb_files:
        inspect_file(gb)


if __name__ == "__main__":
    main()
