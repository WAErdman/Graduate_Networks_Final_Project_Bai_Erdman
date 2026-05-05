#!/usr/bin/env python3
"""
Hybrid rule using only MLP-RF and LSTM inference_test.csv scores.

For each test filename: if 0.15 < lstm_p_ai < 0.85, combine by averaging
logit(lstm_p), logit(mlp_p), logit(rf_p); otherwise use lstm_p_ai only.
Classification: hybrid_p >= 0.5 -> AI.

True labels come from MLP-RF/train_test_split.txt [TEST] (not stored in
inference CSVs). Paths default to sibling folders under final_paper_models/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix

_DIR = os.path.dirname(os.path.abspath(__file__))
_PAPER = os.path.normpath(os.path.join(_DIR, ".."))
_DEFAULT_MLP_INF = os.path.join(_PAPER, "MLP-RF", "results", "inference_test.csv")
_DEFAULT_LSTM_INF = os.path.join(_PAPER, "LSTM", "results", "inference_test.csv")
_DEFAULT_SPLIT = os.path.join(_PAPER, "MLP-RF", "train_test_split.txt")
_OUT_DIR = os.path.join(_DIR, "results")


def read_test_labels(split_path: str) -> dict[str, int]:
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


def prob_to_logit(p: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    p = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def logit_to_prob(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlp-inference", default=_DEFAULT_MLP_INF)
    ap.add_argument("--lstm-inference", default=_DEFAULT_LSTM_INF)
    ap.add_argument("--test-split", default=_DEFAULT_SPLIT, help="[TEST] labels filename\\tlabel")
    ap.add_argument("--low", type=float, default=0.15, help="exclusive lower bound on LSTM p for hybrid")
    ap.add_argument("--high", type=float, default=0.85, help="exclusive upper bound on LSTM p for hybrid")
    ap.add_argument("--out-dir", default=_OUT_DIR)
    args = ap.parse_args()

    for p in (args.mlp_inference, args.lstm_inference, args.test_split):
        if not os.path.isfile(p):
            print(f"missing file: {p}", file=sys.stderr)
            sys.exit(1)

    os.makedirs(args.out_dir, exist_ok=True)

    mlp_df = pd.read_csv(args.mlp_inference)
    lstm_df = pd.read_csv(args.lstm_inference)
    lab_map = read_test_labels(args.test_split)

    merged = mlp_df.merge(lstm_df, on="filename", how="inner")
    if merged.empty:
        print("No overlapping filenames between MLP-RF and LSTM inference CSVs.", file=sys.stderr)
        sys.exit(1)

    missing = [f for f in merged["filename"] if f not in lab_map]
    if missing:
        print(f"{len(missing)} rows missing from test split labels.", file=sys.stderr)
        sys.exit(1)

    y_true: list[int] = []
    mlp_p = merged["mlp_p_ai"].to_numpy(dtype=np.float64)
    rf_p = merged["rf_p_ai"].to_numpy(dtype=np.float64)
    lstm_p = merged["lstm_p_ai"].to_numpy(dtype=np.float64)

    uncertain = (lstm_p > args.low) & (lstm_p < args.high)
    z_l = prob_to_logit(lstm_p)
    z_m = prob_to_logit(mlp_p)
    z_r = prob_to_logit(rf_p)
    z_hybrid = np.where(uncertain, (z_l + z_m + z_r) / 3.0, z_l)
    hybrid_p = logit_to_prob(z_hybrid)

    for fn in merged["filename"]:
        y_true.append(lab_map[str(fn)])

    y_true_arr = np.asarray(y_true, dtype=int)
    pred_mlp = (mlp_p >= 0.5).astype(int)
    pred_rf = (rf_p >= 0.5).astype(int)
    pred_lstm = (lstm_p >= 0.5).astype(int)
    pred_hybrid = (hybrid_p >= 0.5).astype(int)

    acc_mlp = accuracy_score(y_true_arr, pred_mlp)
    acc_rf = accuracy_score(y_true_arr, pred_rf)
    acc_lstm = accuracy_score(y_true_arr, pred_lstm)
    acc_hybrid = accuracy_score(y_true_arr, pred_hybrid)

    cm = confusion_matrix(y_true_arr, pred_hybrid, labels=[0, 1])

    print(f"n_test={len(merged)}  uncertain_lstm_rows={int(uncertain.sum())}")
    print(f"MLP accuracy:   {acc_mlp*100:.2f}%")
    print(f"RF accuracy:    {acc_rf*100:.2f}%")
    print(f"LSTM accuracy:  {acc_lstm*100:.2f}%")
    print(f"Hybrid accuracy: {acc_hybrid*100:.2f}%")

    fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "AI"],
        yticklabels=["Normal", "AI"],
        ax=ax_cm,
    )
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("True")
    ax_cm.set_title(f"Hybrid model — accuracy {acc_hybrid*100:.1f}%  | n={len(merged)}")
    fig_cm.tight_layout()
    cm_path = os.path.join(args.out_dir, "hybrid_confusion_matrix.png")
    fig_cm.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close(fig_cm)
    print(f"Wrote {cm_path}")

    names = ["MLP", "RF", "LSTM", "Hybrid"]
    accs = [acc_mlp * 100, acc_rf * 100, acc_lstm * 100, acc_hybrid * 100]
    fig_bar, ax_bar = plt.subplots(figsize=(8, 5))
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B3"]
    ax_bar.bar(names, accs, color=colors, edgecolor="black", linewidth=0.6)
    ax_bar.set_ylabel("Accuracy %")
    ax_bar.set_ylim(0, 100)
    ax_bar.set_title("Test set accuracy by model")
    for i, v in enumerate(accs):
        ax_bar.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=11)
    fig_bar.tight_layout()
    bar_path = os.path.join(args.out_dir, "hybrid_accuracy_comparison.png")
    fig_bar.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close(fig_bar)
    print(f"Wrote {bar_path}")

    meta = {
        "n_test": len(merged),
        "uncertain_count": int(uncertain.sum()),
        "lstm_p_band_exclusive": [args.low, args.high],
        "accuracy_mlp": acc_mlp,
        "accuracy_rf": acc_rf,
        "accuracy_lstm": acc_lstm,
        "accuracy_hybrid": acc_hybrid,
        "sources": {
            "mlp_inference_csv": os.path.abspath(args.mlp_inference),
            "lstm_inference_csv": os.path.abspath(args.lstm_inference),
            "labels_test_split": os.path.abspath(args.test_split),
        },
    }
    meta_path = os.path.join(args.out_dir, "hybrid_eval_manifest.json")
    with open(meta_path, "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)
    print(f"Wrote {meta_path}")


if __name__ == "__main__":
    main()
