"""Convert a private experiment manifest to a public relative-path manifest."""

from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd


def make_relative(filepath: str) -> str:
    """Keep only the path beginning at standardized_256 when possible."""
    s = str(filepath).replace("\\", "/")
    marker = "standardized_256/"
    idx = s.lower().find(marker.lower())
    if idx >= 0:
        return s[idx:]
    return Path(s).name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.input)

    if "filepath" not in df.columns:
        raise KeyError("Input manifest must contain a filepath column.")

    df["filepath"] = df["filepath"].map(make_relative)

    keep = [c for c in ["filepath", "label", "label_id", "split"] if c in df.columns]
    df = df[keep]

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"Saved sanitized manifest to: {out}")
    print(df.head())


if __name__ == "__main__":
    main()
