"""Measure the effect of Stage-1 initialization with a matched grouped CV run."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error

from .data import labels
from .train import ROOT, metrics, run


def _summary(truth, scores):
    result = metrics(truth, scores)
    for severity in (4, 5):
        counts = result["confusion"][severity - 1]
        result[f"level_{severity}"] = {
            "correct": counts[severity - 1], "support": sum(counts),
            "recall": counts[severity - 1] / sum(counts) if sum(counts) else None,
        }
    if not np.isfinite(result["qwk"]):
        result["qwk"] = None
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="microsoft/deberta-v3-base")
    parser.add_argument("--backbone", type=Path, default=ROOT / "checkpoints/backbone_pretrained.pt")
    parser.add_argument("--stage1-manifest", type=Path, default=ROOT / "checkpoints/stage1/stage1_manifest.json")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/stage1_cv")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/colab.json")
    parser.add_argument("--folds", type=int, choices=[3, 5], default=3)
    parser.add_argument("--smoke", action="store_true", help="Check the comparison on a disposable test dataset")
    args = parser.parse_args(argv)
    if not args.smoke and not torch.cuda.is_available():
        parser.exit(2, "The matched full comparison requires CUDA in this environment.\n")
    for path in (args.stage1_manifest, args.backbone):
        if not path.is_file():
            parser.exit(2, f"Missing Stage-1 artifact: {path}\n")
    manifest = json.loads(args.stage1_manifest.read_text(encoding="utf-8-sig"))
    if manifest["base_model"] != args.model:
        parser.error("Use the same --model value for pretraining and comparison")
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if {"init_from", "backbone_checkpoint", "stage1_state"}.intersection(cfg):
        parser.error("Supply a base training config without checkpoint overrides")
    cfg.update(preserve_context=True)
    data = args.data.resolve()
    aug = [data / "augmented_pairs.jsonl", data / "augmented_tail.jsonl"]
    protected = pd.read_json(data / "split_manifest.jsonl", lines=True, dtype={"example_id": str})
    held_ids = set(protected.loc[protected.split.ne("train"), "example_id"])
    for path in aug:
        frame = pd.read_json(path, lines=True, dtype={"example_id": str})
        if held_ids.intersection(frame.example_id):
            raise ValueError(f"Held-out example ID in {path}")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    model = f"{args.model}@coral"
    stage = "smoke" if args.smoke else "cv"
    frames = {}
    for name in ("baseline", "stage1"):
        dest = out / name
        dest.mkdir(exist_ok=True)
        config_path = dest / "comparison_config.json"
        settings = {**cfg, "stage1_state": str(args.backbone.resolve())} if name == "stage1" else cfg
        config_path.write_text(json.dumps(settings, indent=2), encoding="utf8")
        run("colab", [
            stage, "--data", str(data), "--out", str(dest), "--config", str(config_path),
            "--models", model, "--modes", "full", "--folds", str(args.folds),
            "--aug-data", *(str(path) for path in aug),
        ])
        frames[name] = pd.read_csv((dest / "smoke" if args.smoke else dest) / "oof.csv", dtype={"example_id": str})
    columns = ["example_id", "fold", "truth"]
    pd.testing.assert_frame_equal(frames["baseline"][columns], frames["stage1"][columns])
    paired = frames["baseline"][columns].copy()
    for name, table in frames.items():
        paired[name] = table[f"{model}|full"]
    y = paired.truth
    baseline = _summary(y, paired.baseline)
    pretrained = _summary(y, paired.stage1)
    fold_results = []
    for fold, rows in paired.groupby("fold"):
        scores = {arm: mean_absolute_error(rows.truth, labels(rows[arm])) for arm in frames}
        fold_results.append({"fold": int(fold), **scores, "mae_delta": scores["stage1"] - scores["baseline"]})
    report = {
        "mode": stage, "model": args.model, "folds": fold_results, "baseline": baseline, "stage1": pretrained,
        "mae_delta": pretrained["mae"] - baseline["mae"],
        "stage1_manifest_sha256": hashlib.sha256(args.stage1_manifest.read_bytes()).hexdigest(),
    }
    paired.to_csv(out / "paired_oof.csv", index=False)
    (out / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(f"Matched CV MAE change (Stage 1 minus baseline): {report['mae_delta']:+.4f}")


if __name__ == "__main__":
    main()
