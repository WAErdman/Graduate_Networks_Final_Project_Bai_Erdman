#!/usr/bin/env python3
"""
Load MLP + RF bundle from this directory and run inference.

P(AI) = predict_proba[:, 1] with label 1 = AI. MLP uses mlp_scaler; RF uses raw features.

Usage (from MLP-RF/):
  python infer.py --features-csv network_data.csv -o results/inference_custom.csv
  python infer.py --split test
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_RESULTS_DIR = os.path.join(_SCRIPT_DIR, "results")


def load_bundle(root: str) -> tuple[object, object, object, list[str], dict]:
    manifest_path = os.path.join(root, "model_manifest.json")
    with open(manifest_path, encoding="utf-8") as fp:
        manifest = json.load(fp)
    feat_cols: list[str] = list(manifest["feature_columns"])
    mlp = joblib.load(os.path.join(root, manifest["artifacts"]["mlp"]))
    rf = joblib.load(os.path.join(root, manifest["artifacts"]["rf"]))
    scaler = joblib.load(os.path.join(root, manifest["artifacts"]["mlp_scaler"]))
    return mlp, rf, scaler, feat_cols, manifest


def read_split_filenames(root: str, split: str) -> set[str]:
    path = os.path.join(root, "train_test_split.txt")
    wanted = "[TEST]" if split == "test" else "[TRAIN]"
    other = "[TRAIN]" if split == "test" else "[TEST]"
    names: list[str] = []
    mode = None
    with open(path, encoding="utf-8") as fp:
        for line in fp:
            line = line.rstrip("\n")
            if line.startswith("[") and line.endswith("]"):
                if line == wanted:
                    mode = "collect"
                elif line == other:
                    mode = "skip"
                else:
                    mode = None
                continue
            if mode != "collect" or not line.strip() or line.startswith("#"):
                continue
            parts = line.split("\t")
            names.append(parts[0].strip())
    return set(names)


def predict_proba_ai(
    X: np.ndarray,
    mlp: object,
    rf: object,
    scaler: object,
) -> tuple[np.ndarray, np.ndarray]:
    mlp_p = mlp.predict_proba(scaler.transform(X))[:, 1]
    rf_p = rf.predict_proba(X)[:, 1]
    return mlp_p.astype(np.float64), rf_p.astype(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser(description="MLP+RF inference (final_paper_models/MLP-RF)")
    ap.add_argument(
        "--root",
        default=_SCRIPT_DIR,
        help="MLP-RF directory (model_manifest.json + joblibs)",
    )
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--features-csv",
        metavar="PATH",
        help="CSV with the same feature columns as training (+ filename optional)",
    )
    g.add_argument(
        "--split",
        choices=("train", "test"),
        help="Filter network_data.csv to filenames in train_test_split.txt",
    )
    ap.add_argument(
        "-o",
        "--output",
        default="",
        help="Output CSV (default: results/inference_<tag>.csv under --root)",
    )
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    os.makedirs(os.path.join(root, "results"), exist_ok=True)

    mlp, rf, scaler, feat_cols, manifest = load_bundle(root)
    net_rel = manifest["artifacts"]["network_data_csv"]

    if args.features_csv:
        df = pd.read_csv(os.path.abspath(args.features_csv))
        tag = os.path.splitext(os.path.basename(args.features_csv))[0]
    else:
        df = pd.read_csv(os.path.join(root, net_rel))
        want = read_split_filenames(root, args.split)
        df = df[df["filename"].astype(str).isin(want)].copy()
        tag = args.split

    missing = [c for c in feat_cols if c not in df.columns]
    if missing:
        print(f"Missing columns: {missing}", file=sys.stderr)
        sys.exit(1)

    X = df[feat_cols].values.astype(np.float64)
    mlp_p, rf_p = predict_proba_ai(X, mlp, rf, scaler)

    out = df[["filename"]].copy() if "filename" in df.columns else pd.DataFrame()
    out["mlp_p_ai"] = mlp_p
    out["rf_p_ai"] = rf_p

    out_path = args.output or os.path.join(root, "results", f"inference_{tag}.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(out)} rows)")


if __name__ == "__main__":
    main()
