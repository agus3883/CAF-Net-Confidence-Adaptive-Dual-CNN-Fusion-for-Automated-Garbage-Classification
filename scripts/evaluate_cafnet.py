"""Reproduce Table 4-style CAF-Net fusion results from cached expert predictions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cafnet import cafnet_fusion, equal_probability_fusion


def metrics(y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    _, _, wf1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": p,
        "macro_recall": r,
        "macro_f1": f1,
        "weighted_f1": wf1,
    }


def load_npz(path):
    data = np.load(path)
    if "y_true" not in data or "y_prob" not in data:
        raise KeyError(f"{path} must contain y_true and y_prob.")
    return data["y_true"].astype(int), data["y_prob"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mobilenet", required=True)
    parser.add_argument("--resnet", required=True)
    parser.add_argument("--output", default="results/tables")
    args = parser.parse_args()

    y_m, p_m = load_npz(args.mobilenet)
    y_r, p_r = load_npz(args.resnet)

    if not np.array_equal(y_m, y_r):
        raise ValueError("Ground-truth ordering differs between experts.")
    if p_m.shape != p_r.shape:
        raise ValueError("Expert probability matrices have different shapes.")

    y_true = y_m
    p_equal = equal_probability_fusion(p_m, p_r)
    p_caf, alpha_m, alpha_r = cafnet_fusion(p_m, p_r)

    methods = {
        "MobileNetV2": np.argmax(p_m, axis=1),
        "ResNet50": np.argmax(p_r, axis=1),
        "Equal Probability Fusion": np.argmax(p_equal, axis=1),
        "CAF-Net": np.argmax(p_caf, axis=1),
    }

    rows = []
    for name, pred in methods.items():
        row = {"method": name, **metrics(y_true, pred)}
        rows.append(row)

    df = pd.DataFrame(rows)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "CAFNet_Table4_Performance.csv"
    df.to_csv(out_csv, index=False)

    print(df.to_string(index=False))
    print()
    print(f"Mean alpha_M: {alpha_m.mean():.6f}")
    print(f"Mean alpha_R: {alpha_r.mean():.6f}")
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
