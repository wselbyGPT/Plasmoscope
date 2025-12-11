#!/usr/bin/env python3
"""
download_plasmids.py — fetch a small set of plasmid GenBank records.

Usage (from project root):
    python3 scripts/download_plasmids.py
"""

from pathlib import Path
from Bio import Entrez

# IMPORTANT: set this to your real email before using NCBI's API
Entrez.email = "wselby307@gmail.com"

# Starter set of plasmid accessions (extend this list as you like)
ACCESSIONS = [
    "J01749",  # pBR322
    "L09137",  # pUC19
    # add more here...
]

OUT_DIR = Path("data/raw")


def fetch_genbank(accession: str) -> str:
    """Fetch a single GenBank record as text."""
    with Entrez.efetch(
        db="nuccore",
        id=accession,
        rettype="gbwithparts",
        retmode="text",
    ) as handle:
        return handle.read()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for acc in ACCESSIONS:
        print(f"[+] Fetching {acc} from NCBI...")
        gb_text = fetch_genbank(acc)
        out_path = OUT_DIR / f"{acc}.gb"
        out_path.write_text(gb_text)
        print(f"    -> wrote {out_path}")
    print("[+] Done.")


if __name__ == "__main__":
    main()
