#!/usr/bin/env python3
"""
preprocess_plasmids.py — turn GenBank plasmids into tokenized windows + labels.

Usage (from project root):
    python3 scripts/preprocess_plasmids.py \
        --raw-dir data/raw \
        --out-dir data/processed \
        --window 512 \
        --stride 64 \
        --val-frac 0.2 \
        --seed 42
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from Bio import SeqIO
from Bio.SeqFeature import CompoundLocation

# Base tokenization
BASE2IDX = {
    "A": 0,
    "C": 1,
    "G": 2,
    "T": 3,
    "N": 4,
}

# Region label mapping
LABEL2ID = {
    "OTHER": 0,
    "CDS": 1,
    "ORI": 2,
    "PROMOTER_REG": 3,
}

# Priority when overlapping: higher value wins
LABEL_PRIORITY = {
    LABEL2ID["OTHER"]: 0,
    LABEL2ID["CDS"]: 1,
    LABEL2ID["PROMOTER_REG"]: 2,
    LABEL2ID["ORI"]: 3,
}


def encode_sequence(seq_str: str) -> np.ndarray:
    seq_str = str(seq_str).upper()
    arr = np.empty(len(seq_str), dtype=np.int64)
    for i, b in enumerate(seq_str):
        arr[i] = BASE2IDX.get(b, BASE2IDX["N"])
    return arr


def build_region_labels(record) -> np.ndarray:
    """Build per-base region labels from GenBank features."""
    L = len(record.seq)
    labels = np.full(L, LABEL2ID["OTHER"], dtype=np.int64)
    priorities = np.full(L, LABEL_PRIORITY[LABEL2ID["OTHER"]], dtype=np.int64)

    for feat in record.features:
        ftype = feat.type.lower()

        if ftype == "cds":
            label_id = LABEL2ID["CDS"]
        elif ftype in {"rep_origin", "origin_of_replication", "orit", "oriv"}:
            label_id = LABEL2ID["ORI"]
        elif ftype in {"promoter", "regulatory", "enhancer"}:
            label_id = LABEL2ID["PROMOTER_REG"]
        else:
            continue

        priority = LABEL_PRIORITY[label_id]

        loc = feat.location
        if isinstance(loc, CompoundLocation):
            parts = loc.parts
        else:
            parts = [loc]

        for part in parts:
            start = int(part.start)
            end = int(part.end)
            start = max(0, min(start, L))
            end = max(0, min(end, L))
            if end <= start:
                continue

            slice_prior = priorities[start:end]
            mask = priority > slice_prior
            if not np.any(mask):
                continue
            idxs = np.nonzero(mask)[0] + start
            labels[idxs] = label_id
            priorities[idxs] = priority

    return labels


def windows_from_plasmid(seq_idx, label_idx, plasmid_idx, window, stride):
    """
    Create circular windows from a single plasmid.

    Returns:
        x_windows:       [N, window]
        y_base:         [N, window]  per-base region labels
        y_region:       [N]          window-level majority label
        plasmid_indices:[N]
        start_positions:[N]
    """
    L = len(seq_idx)
    if L == 0:
        return (
            np.empty((0, window), dtype=np.int64),
            np.empty((0, window), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
        )

    # Extend for wrap-around
    seq_ext = np.concatenate([seq_idx, seq_idx[:window]])
    lab_ext = np.concatenate([label_idx, label_idx[:window]])

    starts = list(range(0, L, stride))
    n_win = len(starts)

    x_windows = np.empty((n_win, window), dtype=np.int64)
    y_base = np.empty((n_win, window), dtype=np.int64)
    y_region = np.empty((n_win,), dtype=np.int64)
    plasmid_indices = np.full((n_win,), plasmid_idx, dtype=np.int64)
    start_positions = np.empty((n_win,), dtype=np.int64)

    n_classes = max(LABEL2ID.values()) + 1

    for i, s in enumerate(starts):
        x_w = seq_ext[s : s + window]
        y_w = lab_ext[s : s + window]

        x_windows[i] = x_w
        y_base[i] = y_w
        start_positions[i] = s

        counts = np.bincount(y_w, minlength=n_classes)
        y_region[i] = int(counts.argmax())

    return x_windows, y_base, y_region, plasmid_indices, start_positions


def load_plasmids(raw_dir: Path):
    """
    Load all GenBank files and return a list of dicts:
    {
        'name': str,
        'path': str,
        'length': int,
        'seq_idx': np.ndarray,
        'region_labels': np.ndarray,
    }
    """
    plasmids = []
    gb_files = sorted(list(raw_dir.glob("*.gb*")))
    if not gb_files:
        raise RuntimeError(f"No GenBank files found in {raw_dir}")

    for path in gb_files:
        record = SeqIO.read(path, "genbank")
        seq_idx = encode_sequence(record.seq)
        region_labels = build_region_labels(record)
        assert len(seq_idx) == len(region_labels)

        plasmids.append(
            {
                "name": record.id or path.stem,
                "path": str(path),
                "length": len(seq_idx),
                "seq_idx": seq_idx,
                "region_labels": region_labels,
            }
        )

    return plasmids


def split_plasmids(plasmids, val_frac=0.2, seed=42):
    """
    Split plasmids into train/val at plasmid level.
    Returns: train_indices, val_indices (lists of indices)
    """
    n = len(plasmids)
    rng = np.random.default_rng(seed)
    all_idx = np.arange(n)
    rng.shuffle(all_idx)
    if n > 1:
        n_val = max(1, int(round(n * val_frac)))
    else:
        n_val = 0
    val_idx = set(all_idx[:n_val]) if n_val > 0 else set()
    train_idx = [int(i) for i in all_idx if i not in val_idx]
    val_idx = [int(i) for i in val_idx]
    return train_idx, val_idx


def build_dataset(plasmids, indices, window, stride):
    """
    Build tensors for a split given selected plasmid indices.
    """
    x_list = []
    y_base_list = []
    y_region_list = []
    plasmid_idx_list = []
    start_pos_list = []

    for new_pid, idx in enumerate(indices):
        p = plasmids[idx]
        seq_idx = p["seq_idx"]
        lab_idx = p["region_labels"]

        x_w, y_b, y_r, p_idx_arr, s_pos = windows_from_plasmid(
            seq_idx, lab_idx, new_pid, window, stride
        )

        if x_w.shape[0] == 0:
            continue

        x_list.append(x_w)
        y_base_list.append(y_b)
        y_region_list.append(y_r)
        plasmid_idx_list.append(p_idx_arr)
        start_pos_list.append(s_pos)

    if not x_list:
        return {
            "x": torch.empty((0, window), dtype=torch.long),
            "y_base": torch.empty((0, window), dtype=torch.long),
            "y_region": torch.empty((0,), dtype=torch.long),
            "plasmid_idx": torch.empty((0,), dtype=torch.long),
            "start_pos": torch.empty((0,), dtype=torch.long),
        }

    x = torch.from_numpy(np.concatenate(x_list, axis=0))
    y_base = torch.from_numpy(np.concatenate(y_base_list, axis=0))
    y_region = torch.from_numpy(np.concatenate(y_region_list, axis=0))
    plasmid_idx = torch.from_numpy(np.concatenate(plasmid_idx_list, axis=0))
    start_pos = torch.from_numpy(np.concatenate(start_pos_list, axis=0))

    return {
        "x": x,
        "y_base": y_base,
        "y_region": y_region,
        "plasmid_idx": plasmid_idx,
        "start_pos": start_pos,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=str, default="data/raw")
    ap.add_argument("--out-dir", type=str, default="data/processed")
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--stride", type=int, default=64)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[+] Loading plasmids from {raw_dir} ...")
    plasmids = load_plasmids(raw_dir)
    print(f"    Loaded {len(plasmids)} plasmids.")

    train_idx, val_idx = split_plasmids(plasmids, val_frac=args.val_frac, seed=args.seed)
    print(f"[+] Split plasmids: {len(train_idx)} train, {len(val_idx)} val")

    print(f"[+] Building train dataset (window={args.window}, stride={args.stride}) ...")
    train_ds = build_dataset(plasmids, train_idx, args.window, args.stride)
    print(f"    Train windows: {train_ds['x'].shape[0]}")

    print(f"[+] Building val dataset ...")
    val_ds = build_dataset(plasmids, val_idx, args.window, args.stride)
    print(f"    Val windows: {val_ds['x'].shape[0]}")

    torch.save(train_ds, out_dir / "windows_train.pt")
    torch.save(val_ds, out_dir / "windows_val.pt")
    print(f"[+] Saved train/val datasets to {out_dir}")

    meta = {
        "window": args.window,
        "stride": args.stride,
        "val_frac": args.val_frac,
        "seed": args.seed,
        "num_labels": len(LABEL2ID),
        "label2id": LABEL2ID,
        "id2label": {int(v): k for k, v in LABEL2ID.items()},
        "plasmids": [
            {
                "name": p["name"],
                "path": p["path"],
                "length": int(p["length"]),
            }
            for p in plasmids
        ],
        "train_plasmid_indices": train_idx,
        "val_plasmid_indices": val_idx,
    }
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[+] Wrote meta to {meta_path}")


if __name__ == "__main__":
    main()
