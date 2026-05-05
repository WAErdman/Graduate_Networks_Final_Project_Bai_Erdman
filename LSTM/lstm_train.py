#!/usr/bin/env python3
"""
Train LSTM on bundled PCAPs using the same dominant flows as MLP-RF (dominant_flows.csv)
and the same 70/30 split (MLP-RF/train_test_split.txt). This folder is self-contained:
only features.py, flow_extract.py, lstm_pooled_model.py, and this script are required
for training (plus Python deps). No reverse_dns / PTR path.

Sequence: up to MAX_SEQ packets taken from the middle of each flow (center crop).
Model: bidirectional LSTM + masked temporal mean/max pooling before the linear head.

Evaluation protocol:
  - 5-fold stratified cross-validation on the TRAIN split only (~70% of pcaps).
    The TEST holdout (~30%) is never used during CV.
  - Final model: trained on all TRAIN rows; reported test accuracy and confusion
    matrix on the fixed TEST rows (same filenames as MLP-RF [TEST] section).

Uses `features.py` and `flow_extract.py` in this directory.
Does not modify MLP-RF/ (reads CSV + split file only).
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import random
import sys
from typing import List, Optional, Tuple

import matplotlib

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset

_LSTM_DIR = os.path.dirname(os.path.abspath(__file__))
_PAPER_ROOT = os.path.normpath(os.path.join(_LSTM_DIR, ".."))
if _LSTM_DIR not in sys.path:
    sys.path.insert(0, _LSTM_DIR)

from features import N_FEAT, flow_to_matrix  # noqa: E402
from flow_extract import extract_flows  # noqa: E402

from lstm_pooled_model import LSTMClassifierMeanMax  # noqa: E402

MAX_SEQ = 512
SEQ_WINDOW = "middle"
POOLING = "meanmax"
SEED = 42
_RESULTS = os.path.join(_LSTM_DIR, "results")
os.makedirs(_RESULTS, exist_ok=True)


def read_split_filenames(split_path: str, section: str) -> set[str]:
    wanted = "[TEST]" if section == "test" else "[TRAIN]"
    other = "[TRAIN]" if section == "test" else "[TEST]"
    names: list[str] = []
    mode = None
    with open(split_path, encoding="utf-8") as fp:
        for line in fp:
            line = line.rstrip("\n")
            if line.startswith("[") and line.endswith("]"):
                mode = "collect" if line == wanted else "skip" if line == other else None
                continue
            if mode != "collect" or not line.strip() or line.startswith("#"):
                continue
            names.append(line.split("\t", 1)[0].strip())
    return set(names)


def read_test_label_map(split_path: str) -> dict[str, int]:
    """filename -> label for [TEST] section only."""
    out: dict[str, int] = {}
    mode = None
    with open(split_path, encoding="utf-8") as fp:
        for line in fp:
            line = line.rstrip("\n")
            if line == "[TEST]":
                mode = "t"
                continue
            if line.startswith("[") and line.endswith("]"):
                mode = None
                continue
            if mode != "t" or not line.strip() or line.startswith("#"):
                continue
            fn, lab = line.split("\t", 1)
            out[fn.strip()] = int(lab.strip())
    return out


def read_cv_metrics_file(cv_txt: str) -> tuple[list[float], float, float]:
    fold_accs: list[float] = []
    mean_cv = 0.0
    std_cv = 0.0
    with open(cv_txt, encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line.startswith("fold_") and ":" in line:
                fold_accs.append(float(line.split(":", 1)[1].strip()))
            elif line.startswith("mean:"):
                mean_cv = float(line.split(":", 1)[1].strip())
            elif line.startswith("std:"):
                std_cv = float(line.split(":", 1)[1].strip())
    if len(fold_accs) != 5:
        raise ValueError(f"expected 5 folds in {cv_txt}, got {len(fold_accs)}")
    return fold_accs, mean_cv, std_cv


def save_training_summary_png(
    fold_accs: list[float],
    mean_cv: float,
    std_cv: float,
    cm: np.ndarray,
    acc_sk: float,
    n_train: int,
    n_test: int,
    png_path: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(range(1, 6), [a * 100 for a in fold_accs], color="steelblue", edgecolor="navy")
    axes[0].axhline(mean_cv * 100, color="crimson", linestyle="--", label=f"mean={mean_cv*100:.1f}%")
    axes[0].set_xticks(range(1, 6))
    axes[0].set_xlabel("Fold")
    axes[0].set_ylabel("Validation accuracy (%)")
    axes[0].set_title(f"5-fold CV on train — {n_train} pcaps")
    axes[0].legend()
    axes[0].set_ylim(0, 100)

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Purples",
        xticklabels=["Normal", "AI"],
        yticklabels=["Normal", "AI"],
        ax=axes[1],
    )
    axes[1].set_title(f"LSTM test — {acc_sk*100:.1f}%  | n={n_test}")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")

    fig.suptitle(
        f"LSTM | 5-fold CV: {mean_cv*100:.1f}% ± {std_cv*100:.1f}%  |  Test acc: {acc_sk*100:.1f}%",
        fontsize=12,
    )
    plt.tight_layout()
    plt.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def regenerate_training_summary_plot_only() -> None:
    split_path = os.path.join(_PAPER_ROOT, "MLP-RF", "train_test_split.txt")
    cv_txt = os.path.join(_RESULTS, "cv_metrics.txt")
    inf_path = os.path.join(_RESULTS, "inference_test.csv")
    meta_path = os.path.join(_RESULTS, "lstm_run_manifest.json")
    png_path = os.path.join(_RESULTS, "training_summary.png")

    for p in (cv_txt, inf_path, meta_path, split_path):
        if not os.path.isfile(p):
            print(f"missing required file: {p}", file=sys.stderr)
            sys.exit(1)

    fold_accs, mean_cv, std_cv = read_cv_metrics_file(cv_txt)
    with open(meta_path, encoding="utf-8") as fp:
        man = json.load(fp)
    n_train = int(man["train_rows_for_cv_and_final_train"])
    n_test = int(man["test_rows"])

    lab_map = read_test_label_map(split_path)
    inf = pd.read_csv(inf_path)
    y_true: list[int] = []
    y_pred: list[int] = []
    for _, row in inf.iterrows():
        fn = str(row["filename"])
        pr = float(row["lstm_p_ai"])
        y_true.append(lab_map[fn])
        y_pred.append(1 if pr >= 0.5 else 0)
    cm = confusion_matrix(np.asarray(y_true), np.asarray(y_pred), labels=[0, 1])
    acc_sk = float(accuracy_score(y_true, y_pred))

    save_training_summary_png(
        fold_accs, mean_cv, std_cv, cm, acc_sk, n_train, n_test, png_path
    )
    print(f"Regenerated {png_path}", flush=True)


def parse_dominant_key(key: str) -> tuple[tuple[str, int], tuple[str, int]]:
    left, right = key.split(" <-> ", 1)

    def ep(side: str) -> tuple[str, int]:
        ip_s, port_s = side.rsplit(":", 1)
        ip_n = str(ipaddress.ip_address(ip_s.strip()))
        return (ip_n, int(port_s))

    return ep(left), ep(right)


def _endpoint_frozenset(a: tuple[str, int], b: tuple[str, int]) -> frozenset[tuple[str, int]]:
    return frozenset({a, b})


def find_flow_for_dominant(
    flows: dict,
    ep_a: tuple[str, int],
    ep_b: tuple[str, int],
    transport: str,
):
    """Match FlowRecord to MLP-RF dominant_flow_key + transport."""
    want = _endpoint_frozenset(ep_a, ep_b)
    proto_primary = 17 if "QUIC" in transport.upper() or transport.upper().startswith("UDP") else 6
    for proto_try in (proto_primary, 17 if proto_primary == 6 else 6):
        for k, fr in flows.items():
            proto, e1, e2 = k
            if proto != proto_try:
                continue
            if _endpoint_frozenset(e1, e2) == want and fr.client:
                return fr
    return None


def pcap_path(filename: str, label: int) -> str:
    sub = "AI" if int(label) == 1 else "NORMAL"
    return os.path.join(_PAPER_ROOT, sub, filename)


def middle_window(mat: np.ndarray, max_len: int) -> np.ndarray:
    """Return up to max_len consecutive rows from the center of mat [T, D]."""
    t = mat.shape[0]
    if t <= max_len:
        return mat
    start = (t - max_len) // 2
    return mat[start : start + max_len]


class FlowSeqDataset(Dataset):
    def __init__(
        self,
        items: List[Tuple[np.ndarray, int, str]],
        mean: np.ndarray,
        std: np.ndarray,
    ):
        self.items = items
        self.mean = mean.astype(np.float32)
        self.std = np.maximum(std.astype(np.float32), 1e-6)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        x, y, name = self.items[idx]
        x = middle_window(x, MAX_SEQ)
        x = (x - self.mean) / self.std
        t = x.shape[0]
        if t < 1:
            x = np.zeros((1, N_FEAT), dtype=np.float32)
            t = 1
        return (
            torch.from_numpy(x),
            torch.tensor(y, dtype=torch.float32),
            t,
            name,
        )


def collate(batch):
    xs, ys, lens, names = zip(*batch)
    max_t = max(lens)
    b = len(batch)
    d = xs[0].shape[1]
    padded = torch.zeros(b, max_t, d)
    for i, (x, ln) in enumerate(zip(xs, lens)):
        padded[i, :ln] = x
    y = torch.stack(ys)
    lengths = torch.tensor(lens, dtype=torch.long)
    return padded, y, lengths, names


def compute_norm(train_items: List[Tuple[np.ndarray, int, str]]) -> tuple[np.ndarray, np.ndarray]:
    parts: list[np.ndarray] = []
    for mat, _, _ in train_items:
        parts.append(middle_window(mat, MAX_SEQ))
    if not parts:
        return np.zeros(N_FEAT, dtype=np.float32), np.ones(N_FEAT, dtype=np.float32)
    cat = np.concatenate(parts, axis=0)
    return cat.mean(axis=0).astype(np.float32), cat.std(axis=0).astype(np.float32)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> float:
    train = optimizer is not None
    model.train(train)
    total_loss = 0.0
    n = 0
    crit = nn.BCEWithLogitsLoss()
    for padded, y, lengths, _names in loader:
        padded = padded.to(device)
        y = y.to(device)
        lengths = lengths.to(device)
        logits = model(padded, lengths)
        loss = crit(logits, y)
        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        total_loss += float(loss.item()) * y.size(0)
        n += y.numel()
    return total_loss / max(n, 1)


@torch.no_grad()
def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for padded, y, lengths, _names in loader:
        padded = padded.to(device)
        y = y.to(device)
        lengths = lengths.to(device)
        logits = model(padded, lengths)
        pred = (torch.sigmoid(logits) >= 0.5).float()
        correct += int((pred == y).sum().item())
        total += y.numel()
    return correct / max(total, 1)


@torch.no_grad()
def collect_logits_probs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Return filenames, y_true, logits, sigmoid probs P(AI)."""
    names_o: list[str] = []
    ys: list[float] = []
    logits_o: list[float] = []
    probs_o: list[float] = []
    model.eval()
    for padded, y, lengths, names in loader:
        padded = padded.to(device)
        lengths = lengths.to(device)
        logits = model(padded, lengths).cpu().numpy()
        pr = 1.0 / (1.0 + np.exp(-logits))
        for i in range(len(names)):
            names_o.append(names[i])
            ys.append(float(y[i].item()))
            logits_o.append(float(logits[i]))
            probs_o.append(float(pr[i]))
    return (
        names_o,
        np.asarray(ys, dtype=np.float64),
        np.asarray(logits_o, dtype=np.float64),
        np.asarray(probs_o, dtype=np.float64),
    )


def train_one_model(
    train_items: List[Tuple[np.ndarray, int, str]],
    val_items: List[Tuple[np.ndarray, int, str]],
    device: torch.device,
    hidden: int,
    layers: int,
    lr: float,
    epochs: int,
    seed: int,
) -> tuple[LSTMClassifierMeanMax, np.ndarray, np.ndarray, float]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    mean, std = compute_norm(train_items)
    train_ds = FlowSeqDataset(train_items, mean, std)
    val_ds = FlowSeqDataset(val_items, mean, std)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, collate_fn=collate)

    model = LSTMClassifierMeanMax(N_FEAT, hidden, layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    best_state = None
    best_va = -1.0
    for _ in range(epochs):
        run_epoch(model, train_loader, opt, device)
        va = accuracy(model, val_loader, device)
        if va >= best_va:
            best_va = va
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, mean, std, best_va


def load_training_items() -> list[Tuple[np.ndarray, int, str]]:
    dom_path = os.path.join(_PAPER_ROOT, "MLP-RF", "data", "dominant_flows.csv")
    net_path = os.path.join(_PAPER_ROOT, "MLP-RF", "data", "network_data.csv")
    dom = pd.read_csv(dom_path)
    net = pd.read_csv(net_path)
    dom_ok = dom[dom["status"] == "ok"].copy()
    dom_cols = ["filename", "transport", "dominant_flow_key"]
    merged = net.merge(dom_ok[dom_cols], on="filename", how="inner")
    if len(merged) != len(net):
        print(
            f"warning: merged rows {len(merged)} != network_data {len(net)}",
            file=sys.stderr,
        )

    items: list[Tuple[np.ndarray, int, str]] = []
    for _, row in merged.iterrows():
        fn = str(row["filename"])
        label = int(row["label"])  # from network_data.csv
        path = pcap_path(fn, label)
        if not os.path.isfile(path):
            print(f"skip missing pcap: {path}", file=sys.stderr)
            continue
        ep1, ep2 = parse_dominant_key(str(row["dominant_flow_key"]))
        transport = str(row["transport"])
        flows = extract_flows(path)
        fr = find_flow_for_dominant(flows, ep1, ep2, transport)
        if fr is None:
            print(f"skip no matching flow: {fn} key={row['dominant_flow_key']}", file=sys.stderr)
            continue
        mat = flow_to_matrix(fr.packets, fr.client)
        if mat.shape[0] < 2:
            print(f"skip short flow: {fn}", file=sys.stderr)
            continue
        items.append((mat, label, fn))

    items.sort(key=lambda t: t[2])
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs-cv", type=int, default=28, help="Epochs per 5-fold fold")
    ap.add_argument("--epochs-final", type=int, default=20, help="Epochs for final 70%% train model")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--regenerate-plot-only",
        action="store_true",
        help="Rebuild training_summary.png from results/ CSV + metrics; no training.",
    )
    args = ap.parse_args()

    if args.regenerate_plot_only:
        regenerate_training_summary_plot_only()
        return

    device = torch.device(args.device)
    split_path = os.path.join(_PAPER_ROOT, "MLP-RF", "train_test_split.txt")

    items = load_training_items()
    if len(items) < 5:
        print("Need at least 5 sequences.", file=sys.stderr)
        sys.exit(1)

    # ----- Same 70/30 assignment as MLP-RF (train_test_split.txt) -----
    train_names = read_split_filenames(split_path, "train")
    test_names = read_split_filenames(split_path, "test")
    train_items = [t for t in items if t[2] in train_names]
    test_items = [t for t in items if t[2] in test_names]
    if not train_items or not test_items:
        print("Train/test split produced empty set.", file=sys.stderr)
        sys.exit(1)
    split_union = train_names | test_names
    orphans = [t[2] for t in items if t[2] not in split_union]
    if orphans:
        print(f"warning: {len(orphans)} sequences not in train_test_split.txt (skipped for CV/test)", file=sys.stderr)

    if len(train_items) < 5:
        print("Need at least 5 training sequences for 5-fold CV.", file=sys.stderr)
        sys.exit(1)

    # ----- 5-fold CV (train portion only — does not touch the 30% test holdout) -----
    y_tr_cv = np.array([t[1] for t in train_items], dtype=int)
    dummy_x = np.zeros((len(train_items), 1))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_accs: list[float] = []
    for fold, (tr_idx, va_idx) in enumerate(skf.split(dummy_x, y_tr_cv)):
        tr_fold = [train_items[i] for i in tr_idx]
        va_fold = [train_items[i] for i in va_idx]
        _, _, _, va = train_one_model(
            tr_fold,
            va_fold,
            device,
            args.hidden,
            args.layers,
            args.lr,
            args.epochs_cv,
            SEED + fold,
        )
        fold_accs.append(va)
        print(f"CV fold {fold + 1}/5  val_acc={va*100:.2f}%  (on train subset only)", flush=True)

    mean_cv = float(np.mean(fold_accs))
    std_cv = float(np.std(fold_accs))
    print(
        f"\n5-fold CV accuracy (train 70% only, stratified, seed={SEED}): "
        f"{mean_cv*100:.2f}% ± {std_cv*100:.2f}%",
        flush=True,
    )

    cv_txt = os.path.join(_RESULTS, "cv_metrics.txt")
    with open(cv_txt, "w", encoding="utf-8") as fp:
        fp.write(
            "# 5-fold stratified CV on the TRAIN split only (same [TRAIN] filenames as MLP-RF/train_test_split.txt).\n"
            f"# The 30%% test holdout is NOT used in any CV fold.\n"
            f"# StratifiedKFold shuffle random_state={SEED}\n\n"
        )
        for i, a in enumerate(fold_accs, start=1):
            fp.write(f"fold_{i}: {a:.6f}\n")
        fp.write(f"mean: {mean_cv:.6f}\nstd: {std_cv:.6f}\n")
    print(f"Wrote {cv_txt}", flush=True)

    # ----- Final model: train on full 70%, test accuracy on fixed 30% (same as MLP-RF) -----

    random.seed(SEED + 100)
    np.random.seed(SEED + 100)
    torch.manual_seed(SEED + 100)
    mean, std = compute_norm(train_items)
    mean_n = mean.astype(np.float32)
    std_n = np.maximum(std.astype(np.float32), 1e-6)
    train_ds = FlowSeqDataset(train_items, mean_n, std_n)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, collate_fn=collate)
    model = LSTMClassifierMeanMax(N_FEAT, args.hidden, args.layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    for _ep in range(args.epochs_final):
        run_epoch(model, train_loader, opt, device)
    test_ds = FlowSeqDataset(test_items, mean_n, std_n)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, collate_fn=collate)
    hold_acc = accuracy(model, test_loader, device)

    t_names, y_te, logits_te, probs_te = collect_logits_probs(model, test_loader, device)
    y_pred = (probs_te >= 0.5).astype(int)
    cm = confusion_matrix(y_te.astype(int), y_pred, labels=[0, 1])
    acc_sk = accuracy_score(y_te.astype(int), y_pred)

    png_path = os.path.join(_RESULTS, "training_summary.png")
    save_training_summary_png(
        fold_accs,
        mean_cv,
        std_cv,
        cm,
        acc_sk,
        len(train_items),
        len(test_items),
        png_path,
    )
    print(f"Saved {png_path}", flush=True)
    print(
        f"Test accuracy (30% holdout, same filenames as MLP-RF [TEST]): "
        f"{hold_acc*100:.2f}% (sklearn {acc_sk*100:.2f}%)",
        flush=True,
    )

    ckpt_path = os.path.join(_RESULTS, "lstm_classifier.pt")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "mean": mean_n,
            "std": std_n,
            "n_feat": N_FEAT,
            "max_seq": MAX_SEQ,
            "seq_window": SEQ_WINDOW,
            "pooling": POOLING,
            "arch": "LSTMClassifierMeanMax",
            "hidden": args.hidden,
            "layers": args.layers,
            "test_accuracy_30pct_holdout_mlp_rf_split": float(acc_sk),
            "cv_mean_accuracy_train_only": mean_cv,
            "cv_std_accuracy_train_only": std_cv,
            "cv_folds": 5,
            "cv_split": "StratifiedKFold on [TRAIN] rows only; test rows never in CV",
            "fold_accuracies": fold_accs,
        },
        ckpt_path,
    )
    print(f"Saved {ckpt_path}", flush=True)

    inf_path = os.path.join(_RESULTS, "inference_test.csv")
    pd.DataFrame({"filename": t_names, "lstm_p_ai": probs_te}).to_csv(inf_path, index=False)
    print(f"Wrote {inf_path} ({len(t_names)} rows)", flush=True)

    meta_path = os.path.join(_RESULTS, "lstm_run_manifest.json")
    with open(meta_path, "w", encoding="utf-8") as fp:
        json.dump(
            {
                "dominant_flows_source": "MLP-RF/data/dominant_flows.csv (read-only)",
                "split_source": "MLP-RF/train_test_split.txt (read-only)",
                "network_data_rows_used": len(items),
                "n_feat": N_FEAT,
                "hidden": args.hidden,
                "layers": args.layers,
                "max_seq": MAX_SEQ,
                "seq_window": SEQ_WINDOW,
                "pooling": POOLING,
                "arch": "LSTMClassifierMeanMax",
                "cv_mean_accuracy_train_70pct_only": mean_cv,
                "cv_std_accuracy_train_70pct_only": std_cv,
                "test_accuracy_30pct_holdout_mlp_rf_split": float(acc_sk),
                "train_rows_for_cv_and_final_train": len(train_items),
                "test_rows": len(test_items),
                "confidence": "lstm_p_ai = sigmoid(logit) = P(AI)",
            },
            fp,
            indent=2,
        )
    print(f"Wrote {meta_path}", flush=True)


if __name__ == "__main__":
    main()
