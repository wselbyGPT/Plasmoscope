#!/usr/bin/env python3
"""
plasmoscope_tui.py — curses "plasmid oscilloscope" for plasmoscope.

Live TUI to explore a plasmid with:
- top info: plasmid, window index, loss, region
- middle: scrollable ASCII tracks (loss + region) around the circle
- bottom: snippet of sequence + region chars for the current window

Controls:
  ← / h  : move  -1 window
  → / l  : move  +1 window
  ↑ / j  : move  -10 windows
  ↓ / k  : move  +10 windows
  g      : jump to first window
  G      : jump to last window
  q      : quit

Usage (from project root):

  python3 scripts/plasmoscope_tui.py \
      --checkpoint models/plasmid_lm_smoke.pt \
      --meta data/processed/meta.json \
      --plasmid-index 0 \
      --mask-prob 0.15
"""

import argparse
import json
from pathlib import Path
import curses

import numpy as np
import torch
import torch.nn as nn
from Bio import SeqIO
from Bio.SeqFeature import CompoundLocation


# === Shared constants (must match preprocess / train) =========================

MASK_TOKEN_ID = 5  # 0..4 = A,C,G,T,N; 5 = [MASK]

BASE2IDX = {
    "A": 0,
    "C": 1,
    "G": 2,
    "T": 3,
    "N": 4,
}

IDX2BASE = {v: k for k, v in BASE2IDX.items()}

LABEL2ID = {
    "OTHER": 0,
    "CDS": 1,
    "ORI": 2,
    "PROMOTER_REG": 3,
}

LABEL_PRIORITY = {
    LABEL2ID["OTHER"]: 0,
    LABEL2ID["CDS"]: 1,
    LABEL2ID["PROMOTER_REG"]: 2,
    LABEL2ID["ORI"]: 3,
}

ID2LABEL = {v: k for k, v in LABEL2ID.items()}


# === Model definition (same as in plasmid_lm.py) =============================


class PlasmidTransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        num_region_classes: int = 0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.d_model = d_model
        self.num_region_classes = num_region_classes

        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.lm_head = nn.Linear(d_model, vocab_size)
        self.region_head = (
            nn.Linear(d_model, num_region_classes) if num_region_classes > 0 else None
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
        nn.init.xavier_uniform_(self.lm_head.weight)
        nn.init.zeros_(self.lm_head.bias)
        if self.region_head is not None:
            nn.init.xavier_uniform_(self.region_head.weight)
            nn.init.zeros_(self.region_head.bias)

    def forward(self, x):
        B, L = x.shape
        assert L <= self.seq_len, "Sequence length exceeds model max_seq_len"

        tok = self.token_emb(x)          # [B, L, d_model]
        pos = self.pos_emb[:, :L, :]     # [1, L, d_model]
        h = tok + pos

        h = self.encoder(h)
        lm_logits = self.lm_head(h)

        out = {"lm_logits": lm_logits}
        if self.region_head is not None:
            pooled = h.mean(dim=1)
            region_logits = self.region_head(pooled)
            out["region_logits"] = region_logits
        return out


# === Helpers for data + loss ================================================


def encode_sequence(seq_str: str) -> np.ndarray:
    seq_str = str(seq_str).upper()
    arr = np.empty(len(seq_str), dtype=np.int64)
    for i, b in enumerate(seq_str):
        arr[i] = BASE2IDX.get(b, BASE2IDX["N"])
    return arr


def build_region_labels(record) -> np.ndarray:
    """Rebuild per-base region labels from GenBank features."""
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
        parts = loc.parts if isinstance(loc, CompoundLocation) else [loc]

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


def circular_windows(seq_idx: np.ndarray, window: int, stride: int):
    """
    Build circular windows from a single plasmid sequence.

    Returns:
        x_windows: [N, window] int64
        starts:    [N] start positions (0-based) in original plasmid
    """
    L = len(seq_idx)
    if L == 0:
        return np.empty((0, window), dtype=np.int64), np.empty((0,), dtype=np.int64)

    seq_ext = np.concatenate([seq_idx, seq_idx[:window]])
    starts = list(range(0, L, stride))
    n_win = len(starts)

    x_windows = np.empty((n_win, window), dtype=np.int64)
    for i, s in enumerate(starts):
        x_windows[i] = seq_ext[s : s + window]

    return x_windows, np.array(starts, dtype=np.int64)


def make_masked_inputs(x: torch.Tensor, mask_prob: float, device):
    """
    x: [B, L] long, original tokens 0..4
    Returns:
        inputs:  [B, L] with some tokens replaced by MASK_TOKEN_ID
        targets: [B, L] with original tokens at masked positions, -100 elsewhere
    """
    x = x.to(device)
    B, L = x.shape
    mask = torch.rand((B, L), device=device) < mask_prob

    inputs = x.clone()
    inputs[mask] = MASK_TOKEN_ID

    targets = x.clone()
    targets[~mask] = -100
    return inputs, targets


def compute_loss_per_window(model, x_windows, mask_prob: float, device):
    """
    Compute masked LM loss and perplexity per window.

    x_windows: Tensor [N, W] on device
    Returns:
        loss_per_window: numpy [N]
        ppl_per_window:  numpy [N]
    """
    model.eval()
    with torch.no_grad():
        inputs, targets = make_masked_inputs(x_windows, mask_prob, device)
        outputs = model(inputs)
        lm_logits = outputs["lm_logits"]  # [N, W, vocab]

    vocab_size = model.vocab_size
    ce = nn.CrossEntropyLoss(ignore_index=-100, reduction="none")

    N, W = lm_logits.shape[0], lm_logits.shape[1]
    logits_flat = lm_logits.view(N * W, vocab_size)
    targets_flat = targets.view(N * W)

    token_losses_flat = ce(logits_flat, targets_flat)      # [N*W]
    token_losses = token_losses_flat.view(N, W)            # [N, W]

    mask = (targets != -100).float()                       # [N, W]
    sum_loss = (token_losses * mask).sum(dim=1)            # [N]
    count = mask.sum(dim=1) + 1e-9
    loss_per_window = (sum_loss / count).cpu().numpy()     # [N]

    ppl_per_window = np.exp(loss_per_window)
    return loss_per_window, ppl_per_window


def load_checkpoint(checkpoint_path: Path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    config = ckpt["config"]
    model = PlasmidTransformerLM(
        vocab_size=config["vocab_size"],
        seq_len=config["seq_len"],
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        n_layers=config["n_layers"],
        dim_feedforward=config["dim_feedforward"],
        dropout=config["dropout"],
        num_region_classes=config.get("num_region_classes", 0),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, config


def pick_plasmid(meta, plasmid_index=None, plasmid_name=None):
    plasmids = meta["plasmids"]
    if plasmid_name is not None:
        name_lower = plasmid_name.lower()
        matches = [
            (i, p)
            for i, p in enumerate(plasmids)
            if name_lower in p["name"].lower() or name_lower in p["path"].lower()
        ]
        if not matches:
            raise RuntimeError(f"No plasmid found matching name substring: {plasmid_name}")
        if len(matches) > 1:
            print("[!] Multiple matches; using the first:")
            for i, p in matches:
                print(f"    idx={i} name={p['name']} path={p['path']}")
        idx, plasmid = matches[0]
        return idx, plasmid

    if plasmid_index is None:
        plasmid_index = 0
    if not (0 <= plasmid_index < len(plasmids)):
        raise RuntimeError(f"plasmid_index {plasmid_index} out of range (0..{len(plasmids)-1})")
    return plasmid_index, plasmids[plasmid_index]


def ascii_track(values, charset=" .:-=+*#%@"):
    """
    Map a 1D array of values to ASCII characters.
    """
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return "", float("nan"), float("nan")
    v_min = float(np.nanmin(v))
    v_max = float(np.nanmax(v))
    if not np.isfinite(v_min) or not np.isfinite(v_max):
        return "", v_min, v_max
    if v_max <= v_min:
        norm = np.zeros_like(v)
    else:
        norm = (v - v_min) / (v_max - v_min + 1e-9)

    k = len(charset) - 1
    idx = np.clip((norm * k + 0.5).astype(int), 0, k)
    chars = [charset[i] for i in idx]
    return "".join(chars), v_min, v_max


def region_track(window_region_labels):
    """
    Map window-level region labels (0..3) to ASCII characters.

    OTHER        -> '.'
    CDS          -> 'C'
    ORI          -> 'O'
    PROMOTER_REG -> 'P'
    """
    mapping = {
        LABEL2ID["OTHER"]: ".",
        LABEL2ID["CDS"]: "C",
        LABEL2ID["ORI"]: "O",
        LABEL2ID["PROMOTER_REG"]: "P",
    }
    chars = [mapping.get(int(l), "?") for l in window_region_labels]
    return "".join(chars)


# === Curses UI ===============================================================


def draw_scope(stdscr, state, cur_idx):
    stdscr.erase()
    maxy, maxx = stdscr.getmaxyx()
    h = maxy
    w = maxx

    # Unpack state
    plasmid_name = state["plasmid_name"]
    plasmid_len = state["plasmid_len"]
    window = state["window"]
    stride = state["stride"]
    starts = state["starts"]          # np [N]
    loss = state["loss"]              # np [N]
    ppl = state["ppl"]                # np [N]
    win_region_ids = state["win_region_ids"]  # np [N]
    win_region_names = state["win_region_names"]
    ascii_loss = state["ascii_loss"]  # string length N
    ascii_region = state["ascii_region"]  # string length N
    seq_windows = state["seq_windows"]    # np [N, W] tokenized
    loss_min = state["loss_min"]
    loss_max = state["loss_max"]

    N = len(loss)
    cur_idx = max(0, min(cur_idx, N - 1))

    # Header
    line = 0
    title = "plasmoscope :: plasmid LM scope"
    stdscr.addnstr(line, 0, title, w - 1)
    line += 1

    info1 = (
        f"Plasmid: {plasmid_name}   len={plasmid_len} bp   "
        f"windows={N} (W={window}, stride={stride})"
    )
    stdscr.addnstr(line, 0, info1, w - 1)
    line += 1

    reg_id = int(win_region_ids[cur_idx])
    reg_label = win_region_names.get(reg_id, "?")
    info2 = (
        f"Window {cur_idx}/{N-1}  start={int(starts[cur_idx])} bp  "
        f"region={reg_label}  loss={loss[cur_idx]:.3f}  ppl={ppl[cur_idx]:.2f}"
    )
    stdscr.addnstr(line, 0, info2, w - 1)
    line += 1

    controls = "Controls: ←/→ or h/l ±1  |  ↑/↓ or j/k ±10  |  g/G start/end  |  q quit"
    stdscr.addnstr(line, 0, controls, w - 1)
    line += 1

    line += 1  # blank line

    # Track view
    if line + 5 >= h:
        # Not enough vertical space; minimal mode
        stdscr.addnstr(line, 0, "[!] Terminal too small for full view.", w - 1)
        stdscr.refresh()
        return

    track_width = max(10, w - 10)  # characters per track line
    if N <= track_width:
        start_idx = 0
        end_idx = N
    else:
        # Center view around cur_idx
        half = track_width // 2
        start_idx = max(0, cur_idx - half)
        end_idx = start_idx + track_width
        if end_idx > N:
            end_idx = N
            start_idx = max(0, end_idx - track_width)

    loss_sub = ascii_loss[start_idx:end_idx]
    region_sub = ascii_region[start_idx:end_idx]

    # Pointer line
    pointer_chars = []
    for i in range(start_idx, end_idx):
        pointer_chars.append("^" if i == cur_idx else " ")
    pointer_line = "".join(pointer_chars)

    stdscr.addnstr(line, 0, "Loss: ", w - 1)
    stdscr.addnstr(line, 6, loss_sub, w - 7)
    line += 1

    stdscr.addnstr(line, 0, "Reg : ", w - 1)
    stdscr.addnstr(line, 6, region_sub, w - 7)
    line += 1

    stdscr.addnstr(line, 0, "Pos : ", w - 1)
    stdscr.addnstr(line, 6, pointer_line, w - 7)
    line += 2

    legend1 = f"Loss scale: low={loss_min:.3f}  high={loss_max:.3f}   ' ' (low) -> '@' (high)"
    stdscr.addnstr(line, 0, legend1, w - 1)
    line += 1
    legend2 = "Region: '.'=OTHER  'C'=CDS  'O'=ORI  'P'=PROMOTER/REG"
    stdscr.addnstr(line, 0, legend2, w - 1)
    line += 1

    line += 1

    # Sequence view for current window
    if line + 3 < h:
        seq_tokens = seq_windows[cur_idx]  # [W]
        bases = "".join(IDX2BASE.get(int(t), "N") for t in seq_tokens)
        # Per-base region chars for window
        # For simplicity use the window majority label char for now
        reg_char_map = {
            LABEL2ID["OTHER"]: ".",
            LABEL2ID["CDS"]: "C",
            LABEL2ID["ORI"]: "O",
            LABEL2ID["PROMOTER_REG"]: "P",
        }
        reg_char = reg_char_map.get(reg_id, "?")
        region_line = reg_char * len(bases)

        max_seq_width = w - 6
        seq_snip = bases[:max_seq_width]
        reg_snip = region_line[:max_seq_width]

        stdscr.addnstr(line, 0, "Seq : ", w - 1)
        stdscr.addnstr(line, 6, seq_snip, w - 7)
        line += 1

        stdscr.addnstr(line, 0, "RegB: ", w - 1)
        stdscr.addnstr(line, 6, reg_snip, w - 7)
        line += 1

    stdscr.refresh()


def curses_scope(stdscr, state):
    curses.curs_set(0)
    stdscr.keypad(True)
    stdscr.nodelay(False)

    cur_idx = 0

    while True:
        draw_scope(stdscr, state, cur_idx)
        key = stdscr.getch()

        if key in (ord("q"), ord("Q")):
            break
        elif key in (curses.KEY_RIGHT, ord("l")):
            cur_idx += 1
        elif key in (curses.KEY_LEFT, ord("h")):
            cur_idx -= 1
        elif key in (curses.KEY_UP, ord("j")):
            cur_idx -= 10
        elif key in (curses.KEY_DOWN, ord("k")):
            cur_idx += 10
        elif key == ord("g"):
            cur_idx = 0
        elif key == ord("G"):
            cur_idx = len(state["loss"]) - 1

        # wrap around circularly
        N = len(state["loss"])
        if N > 0:
            cur_idx %= N
        else:
            cur_idx = 0


# === Main ====================================================================


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--meta", type=str, default="data/processed/meta.json")
    ap.add_argument("--plasmid-index", type=int, default=None)
    ap.add_argument("--plasmid-name", type=str, default=None)
    ap.add_argument("--mask-prob", type=float, default=0.15)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    checkpoint_path = Path(args.checkpoint)
    print(f"[+] Loading model from {checkpoint_path}")
    model, config = load_checkpoint(checkpoint_path, device)
    seq_len_model = config["seq_len"]

    meta_path = Path(args.meta)
    print(f"[+] Loading meta from {meta_path}")
    meta = json.loads(meta_path.read_text())

    window = meta["window"]
    stride = meta["stride"]
    if window != seq_len_model:
        print(
            f"[!] Warning: meta.window={window} differs from model.seq_len={seq_len_model} "
            f"(you probably want them to match)"
        )

    idx, plasmid_info = pick_plasmid(meta, args.plasmid_index, args.plasmid_name)
    gb_path = Path(plasmid_info["path"])

    print(f"[+] Preparing plasmid idx={idx}")
    print(f"    name: {plasmid_info['name']}")
    print(f"    path: {gb_path}")

    record = SeqIO.read(gb_path, "genbank")
    seq_idx = encode_sequence(record.seq)
    region_labels = build_region_labels(record)
    L = len(seq_idx)
    print(f"    length: {L} bp")

    print(f"[+] Building circular windows (window={window}, stride={stride})")
    x_windows_np, starts_np = circular_windows(seq_idx, window, stride)
    if x_windows_np.shape[0] == 0:
        print("[!] No windows generated, exiting.")
        return

    # Window-level region labels by majority vote within each window
    region_ext = np.concatenate([region_labels, region_labels[:window]])
    win_region_ids = []
    for s in starts_np:
        win_labels = region_ext[s : s + window]
        counts = np.bincount(win_labels, minlength=len(LABEL2ID))
        win_region_ids.append(int(counts.argmax()))
    win_region_ids = np.array(win_region_ids, dtype=np.int64)

    # Convert windows to tensor and compute loss
    x_windows = torch.from_numpy(x_windows_np).long().to(device)
    print(f"[+] Computing masked LM loss per window (mask_prob={args.mask_prob})")
    loss_per_window, ppl_per_window = compute_loss_per_window(
        model, x_windows, args.mask_prob, device
    )

    ascii_loss, loss_min, loss_max = ascii_track(loss_per_window)
    ascii_region = region_track(win_region_ids)

    # Pack state for curses
    state = {
        "plasmid_name": plasmid_info["name"],
        "plasmid_len": L,
        "window": window,
        "stride": stride,
        "starts": starts_np,
        "loss": loss_per_window,
        "ppl": ppl_per_window,
        "win_region_ids": win_region_ids,
        "win_region_names": ID2LABEL,
        "ascii_loss": ascii_loss,
        "ascii_region": ascii_region,
        "seq_windows": x_windows_np,
        "loss_min": loss_min,
        "loss_max": loss_max,
    }

    print("[+] Launching curses plasmoscope. Press 'q' to quit.")
    curses.wrapper(curses_scope, state)


if __name__ == "__main__":
    main()
