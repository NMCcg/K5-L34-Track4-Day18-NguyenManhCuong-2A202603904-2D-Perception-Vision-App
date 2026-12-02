"""Evaluate the locked model once on the held-out test split and save logs.

Usage:
    python src/eval_test.py --data /path/to/data.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data.yaml"
DEFAULT_WEIGHTS = ROOT / "models" / "final.pt"
ALT_WEIGHTS = ROOT / "models" / "best.pt"
FALLBACK_WEIGHTS = ROOT / "yolo_traffic_runs" / "exp_traffic_vehicles" / "weights" / "best.pt"
CONF_PATH = ROOT / "models" / "conf.txt"
OUT_METRICS = ROOT / "docs" / "test-metrics.txt"


def resolve_weights() -> Path:
    for path in (DEFAULT_WEIGHTS, ALT_WEIGHTS, FALLBACK_WEIGHTS):
        if path.exists():
            return path
    return DEFAULT_WEIGHTS


def read_conf(path: Path) -> float:
    if path.exists():
        return float(path.read_text(encoding="utf-8").strip())
    return 0.35


def main() -> None:
    parser = argparse.ArgumentParser(description="Run final test evaluation.")
    parser.add_argument(
        "--data",
        default=str(DEFAULT_DATA if DEFAULT_DATA.exists() else "/content/dataset/data.yaml"),
        help="Path to data.yaml containing test split.",
    )
    parser.add_argument(
        "--weights",
        default=str(resolve_weights()),
        help="Path to model weights (.pt).",
    )
    parser.add_argument("--conf", type=float, default=read_conf(CONF_PATH), help="Confidence threshold.")
    parser.add_argument("--predict-dir", default=None, help="Optional folder of test images to save predictions for error analysis.")
    args = parser.parse_args()

    model = YOLO(args.weights)
    metrics = model.val(data=args.data, split="test", conf=args.conf)

    OUT_METRICS.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"weights: {args.weights}",
        f"data: {args.data}",
        f"split: test",
        f"conf: {args.conf}",
        f"Precision(B): {metrics.box.mp:.4f}",
        f"Recall(B): {metrics.box.mr:.4f}",
        f"mAP50(B): {metrics.box.map50:.4f}",
        f"mAP50-95(B): {metrics.box.map:.4f}",
    ]
    OUT_METRICS.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved test metrics to: {OUT_METRICS}")

    if args.predict_dir:
        model.predict(
            source=args.predict_dir,
            conf=args.conf,
            save=True,
            project=str(ROOT / "runs"),
            name="test_error_check",
            exist_ok=True,
        )


if __name__ == "__main__":
    main()

