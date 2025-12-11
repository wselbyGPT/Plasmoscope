#!/usr/bin/env python3
"""
plasmid_lm.py — tiny Transformer masked-language model for plasmid DNA windows.

Assumes you already ran:
    python3 scripts/preprocess_plasmids.py \
        --raw-dir data/raw \
        --out-dir data/processed

This script will:
  - load windows_train.pt / windows_val.pt
  - train a masked LM on DNA tokens
  - optionally also train a region-type classifier head (CDS / ORI / etc.)
  - save model checkpoint

Example usage (from project root):

    python3 plasmid_lm.py \
        --data-dir data/processed \
        --epochs 20 \
        --batch-size 64 \
        --d-model 128 \
        --n-heads 4 \
        --n-layers 4 \
        --dim-feedforward 256 \
        --use-region-head \
        --region-loss-weight 0.2 \
        --save-path models/plasmid_lm_small.pt
"""

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


MASK_TOKEN_ID = 5  # 0..4 = A,C,G,T,N; 5 = [MASK]


# -----------------------------
# Dataset wrapper
# -----------------------------


class PlasmidWindowDataset(Dataset):
    """
    Wraps the preprocessed windows_*.pt file produced by preprocess_plasmids.py

    Each item:
        x:        [seq_len] LongTensor (0..4) base tokens
        y_region: scalar LongTensor (if available)
    """

    def __init__(self, path: Path):
        super().__init__()
        data = torch.load(path)
        self.x = data["x"].long()  # [N, L]
        self.y_region = data.get("y_region", None)
        if self.y_region is not None:
            self.y_region = self.y_region.long()

        self.plasmid_idx = data.get("plasmid_idx", None)
        self.start_pos = data.get("start_pos", None)

        self.N, self.L = self.x.shape[0], self.x.shape[1]

    def __len__(self):
        return self.N

    def __getitem__(self, idx):
        x = self.x[idx]
        sample = {"x": x}
        if self.y_region is not None:
            sample["y_region"] = self.y_region[idx]
        if self.plasmid_idx is not None:
            sample["plasmid_idx"] = self.plasmid_idx[idx]
        if self.start_pos is not None:
            sample["start_pos"] = self.start_pos[idx]
        return sample


# -----------------------------
# Model
# -----------------------------


class PlasmidTransformerLM(nn.Module):
    """
    Tiny Transformer encoder for DNA masked LM + optional region classifier.

    - Tokens: 0..4 = A,C,G,T,N; 5 = [MASK]
    """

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
        """
        x: [B, L] long tokens (0..vocab_size-1)

        Returns dict:
            lm_logits: [B, L, vocab_size]
            region_logits: [B, num_region_classes] (if enabled)
        """
        B, L = x.shape
        assert L <= self.seq_len, "Sequence length exceeds model max_seq_len"

        tok = self.token_emb(x)          # [B, L, d_model]
        pos = self.pos_emb[:, :L, :]     # [1, L, d_model]
        h = tok + pos

        h = self.encoder(h)              # [B, L, d_model]
        lm_logits = self.lm_head(h)      # [B, L, vocab_size]

        out = {"lm_logits": lm_logits}

        if self.region_head is not None:
            pooled = h.mean(dim=1)       # [B, d_model]
            region_logits = self.region_head(pooled)
            out["region_logits"] = region_logits

        return out


# -----------------------------
# Training / evaluation helpers
# -----------------------------


def make_masked_inputs(x, mask_prob: float, device):
    """
    Given original tokens x [B, L] with IDs in 0..4, create masked inputs:

        - some positions replaced with MASK_TOKEN_ID
        - targets = original tokens
        - positions not masked get target = -100 (ignored in loss)
    """
    x = x.to(device)
    B, L = x.shape

    mask = torch.rand((B, L), device=device) < mask_prob

    inputs = x.clone()
    inputs[mask] = MASK_TOKEN_ID

    targets = x.clone()
    targets[~mask] = -100  # ignore_index

    return inputs, targets


def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    mask_prob: float,
    ce_lm,
    ce_region,
    use_region_head: bool,
    region_loss_weight: float,
):
    model.train()
    total_lm_loss = 0.0
    total_region_loss = 0.0
    total_steps = 0
    total_region_correct = 0
    total_region_count = 0

    for batch in loader:
        x = batch["x"].to(device)

        inputs, lm_targets = make_masked_inputs(x, mask_prob, device)
        outputs = model(inputs)
        lm_logits = outputs["lm_logits"]

        loss_lm = ce_lm(
            lm_logits.view(-1, model.vocab_size),
            lm_targets.view(-1),
        )

        loss = loss_lm
        loss_region = torch.tensor(0.0, device=device)

        if use_region_head and "y_region" in batch and model.region_head is not None:
            y_region = batch["y_region"].to(device)
            region_logits = outputs["region_logits"]
            loss_region = ce_region(region_logits, y_region)
            loss = loss + region_loss_weight * loss_region

            with torch.no_grad():
                preds = region_logits.argmax(dim=1)
                total_region_correct += (preds == y_region).sum().item()
                total_region_count += y_region.numel()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_lm_loss += loss_lm.item()
        total_region_loss += loss_region.item()
        total_steps += 1

    avg_lm = total_lm_loss / max(1, total_steps)
    avg_region = total_region_loss / max(1, total_steps)
    region_acc = (
        total_region_correct / total_region_count if total_region_count > 0 else float("nan")
    )

    return avg_lm, avg_region, region_acc


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    mask_prob: float,
    ce_lm,
    ce_region,
    use_region_head: bool,
    region_loss_weight: float,
):
    model.eval()
    if loader is None or len(loader) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")

    total_lm_loss = 0.0
    total_region_loss = 0.0
    total_steps = 0
    total_region_correct = 0
    total_region_count = 0

    for batch in loader:
        x = batch["x"].to(device)
        inputs, lm_targets = make_masked_inputs(x, mask_prob, device)
        outputs = model(inputs)
        lm_logits = outputs["lm_logits"]

        loss_lm = ce_lm(
            lm_logits.view(-1, model.vocab_size),
            lm_targets.view(-1),
        )
        loss_region = torch.tensor(0.0, device=device)

        if use_region_head and "y_region" in batch and model.region_head is not None:
            y_region = batch["y_region"].to(device)
            region_logits = outputs["region_logits"]
            loss_region = ce_region(region_logits, y_region)

            preds = region_logits.argmax(dim=1)
            total_region_correct += (preds == y_region).sum().item()
            total_region_count += y_region.numel()

        total_lm_loss += loss_lm.item()
        total_region_loss += loss_region.item()
        total_steps += 1

    avg_lm = total_lm_loss / max(1, total_steps)
    avg_region = total_region_loss / max(1, total_steps)
    region_acc = (
        total_region_correct / total_region_count if total_region_count > 0 else float("nan")
    )
    ppl = math.exp(avg_lm) if avg_lm < 20 else float("inf")

    return avg_lm, avg_region, region_acc, ppl


# -----------------------------
# Main
# -----------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="data/processed")
    ap.add_argument("--train-file", type=str, default="windows_train.pt")
    ap.add_argument("--val-file", type=str, default="windows_val.pt")

    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mask-prob", type=float, default=0.15)

    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--dim-feedforward", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)

    ap.add_argument("--use-region-head", action="store_true")
    ap.add_argument("--region-loss-weight", type=float, default=0.2)
    ap.add_argument("--num-region-classes", type=int, default=4)

    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--save-path", type=str, default="models/plasmid_lm.pt")

    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    train_path = data_dir / args.train_file
    val_path = data_dir / args.val_file

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print(f"[+] Using device: {device}")
    print(f"[+] Loading train dataset from {train_path}")
    train_ds = PlasmidWindowDataset(train_path)
    print(f"    Train windows: {len(train_ds)}, seq_len={train_ds.L}")

    if val_path.exists():
        print(f"[+] Loading val dataset from {val_path}")
        val_ds = PlasmidWindowDataset(val_path)
        print(f"    Val windows: {len(val_ds)}, seq_len={val_ds.L}")
    else:
        print(f"[!] Val file {val_path} not found; skipping validation.")
        val_ds = None

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        if val_ds is not None and len(val_ds) > 0
        else None
    )

    seq_len = train_ds.L
    vocab_size = MASK_TOKEN_ID + 1  # 0..5
    use_region_head = args.use_region_head and (train_ds.y_region is not None)
    num_region_classes = args.num_region_classes if use_region_head else 0

    print(f"[+] Building model: vocab_size={vocab_size}, seq_len={seq_len}")
    print(
        f"    d_model={args.d_model}, n_heads={args.n_heads}, "
        f"n_layers={args.n_layers}, dim_ff={args.dim_feedforward}, dropout={args.dropout}"
    )
    if use_region_head:
        print(
            f"    Region head enabled: {num_region_classes} classes, "
            f"region_loss_weight={args.region_loss_weight}"
        )
    else:
        print("    Region head disabled.")

    model = PlasmidTransformerLM(
        vocab_size=vocab_size,
        seq_len=seq_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        num_region_classes=num_region_classes,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    ce_lm = nn.CrossEntropyLoss(ignore_index=-100)
    ce_region = nn.CrossEntropyLoss()

    print("[+] Starting training...")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_lm, train_reg, train_reg_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            args.mask_prob,
            ce_lm,
            ce_region,
            use_region_head,
            args.region_loss_weight,
        )

        val_lm = val_reg = val_reg_acc = val_ppl = float("nan")
        if val_loader is not None:
            val_lm, val_reg, val_reg_acc, val_ppl = evaluate(
                model,
                val_loader,
                device,
                args.mask_prob,
                ce_lm,
                ce_region,
                use_region_head,
                args.region_loss_weight,
            )

        dt = time.time() - t0
        print(
            f"[Epoch {epoch:03d}] "
            f"train_lm={train_lm:.4f} "
            f"train_reg={train_reg:.4f} "
            f"train_reg_acc={train_reg_acc:.4f} "
            f"| val_lm={val_lm:.4f} "
            f"val_reg={val_reg:.4f} "
            f"val_reg_acc={val_reg_acc:.4f} "
            f"val_ppl={val_ppl:.2f} "
            f"({dt:.1f}s)"
        )

    # Save checkpoint
    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_obj = {
        "model_state_dict": model.state_dict(),
        "config": {
            "vocab_size": vocab_size,
            "seq_len": seq_len,
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "n_layers": args.n_layers,
            "dim_feedforward": args.dim_feedforward,
            "dropout": args.dropout,
            "num_region_classes": num_region_classes,
        },
    }
    torch.save(save_obj, save_path)
    print(f"[+] Saved model checkpoint to {save_path}")


if __name__ == "__main__":
    main()
