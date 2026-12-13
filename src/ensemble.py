"""Compare two shortlisted pipelines with nested, scenario-grouped calibration."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, mean_absolute_error, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from .data import encode_aux_labels, labels, load, load_augmented, represent
from .train import build
from .cache import inner_predictions


def fit_rule(scores, y, method):
    cuts = np.arange(1.5, 5)
    weights = {"single": [1.0], "average": [0.5], "weighted": [0.0, 0.25, 0.5, 0.75, 1.0],
               "ordinal": [0.0, 0.25, 0.5, 0.75, 1.0]}[method]
    best = None
    for w in weights:
        blended = scores[:, 0] * w + scores[:, 1] * (1 - w)
        thresholds = cuts.copy()
        if method == "ordinal":
            # MAE equals the number of incorrect threshold decisions. Disjoint
            # search intervals preserve ordering across the four binary tasks.
            for j in range(4):
                grid = cuts[j] + np.linspace(-0.45, 0.45, 19)
                thresholds[j] = min(grid, key=lambda t: (np.sum((blended >= t) != (y > j + 1)), abs(t - cuts[j])))
        error = np.abs(np.digitize(blended, thresholds) + 1 - y).mean()
        candidate = (error, abs(w - 0.5), w, thresholds.tolist())
        if best is None or candidate < best:
            best = candidate
    return {"weight": best[2], "thresholds": best[3]}


def compare(out, data):
    frame = load(data)["train"]
    results = pd.read_csv(out / "model_comparison.csv")
    pair = results.head(2).to_dict("records")
    frozen = json.loads((out / "best_hyperparameters.json").read_text())
    aug_path = frozen.get("aug_data")
    aug = load_augmented(aug_path, frame) if aug_path else None
    full = pd.read_csv(out / "oof.csv")
    if list(full.example_id) != list(frame.example_id):
        raise ValueError("Mismatched OOF identities")
    y = frame.risk_severity.to_numpy()
    dom_all, drv_all = encode_aux_labels(frame)
    arrays = [np.array(represent(frame, row["representation"])) for row in pair]
    aug_arrays = [np.array(represent(aug, row["representation"])) for row in pair] if aug is not None else [None, None]
    aug_y = aug.risk_severity.to_numpy() if aug is not None else None
    aug_dom, aug_drv = encode_aux_labels(aug) if aug is not None else (None, None)
    scores = full[[r["model"] + "|" + r["representation"] for r in pair]].to_numpy()
    errors = {m: [] for m in ("single", "average", "weighted", "ordinal")}
    preds_by_method = {m: np.empty(len(y), dtype=int) for m in errors}
    for fold in sorted(full.fold.unique()):
        tr = np.flatnonzero(full.fold != fold)
        va = np.flatnonzero(full.fold == fold)
        inner = np.empty((len(tr), 2))
        folds = StratifiedGroupKFold(3, shuffle=True, random_state=42)
        for a, b in folds.split(tr, y[tr], frame.group.iloc[tr]):
            inner_groups = set(frame.group.iloc[tr[a]])
            aug_mask = aug.group.isin(inner_groups).to_numpy() if aug is not None else None
            for j, row in enumerate(pair):
                w_scheme = row.get("class_weight", frozen.get("class_weight", "none"))
                extra_x = aug_arrays[j][aug_mask] if aug_mask is not None and aug_mask.any() else None
                extra_y = aug_y[aug_mask] if aug_mask is not None and aug_mask.any() else None
                extra_d = aug_dom[aug_mask] if aug_mask is not None and aug_mask.any() else None
                extra_r = aug_drv[aug_mask] if aug_mask is not None and aug_mask.any() else None
                inner[b, j] = inner_predictions(
                    out.parent / ".inner-predictions",
                    frozen["train_hash"],
                    row["model"],
                    json.loads(row["config"]),
                    row["representation"],
                    tr[a],
                    tr[b],
                    arrays[j],
                    y,
                    build,
                    extra_texts=extra_x,
                    extra_y=extra_y,
                    weight_scheme=w_scheme,
                    y_domains=dom_all,
                    y_drivers=drv_all,
                    extra_domains=extra_d,
                    extra_drivers=extra_r,
                )
        for method in errors:
            rule = fit_rule(inner, y[tr], method)
            w = rule["weight"]
            pred = np.digitize(scores[va, 0] * w + scores[va, 1] * (1 - w), rule["thresholds"]) + 1
            preds_by_method[method][va] = pred
            errors[method].append(float(np.abs(pred - y[va]).mean()))

    summary = {}
    classes = [1, 2, 3, 4, 5]
    for method, pred in preds_by_method.items():
        summary[method] = {
            "mae": float(mean_absolute_error(y, pred)),
            "accuracy": float(np.mean(pred == y)),
            "qwk": float(cohen_kappa_score(y, pred, weights="quadratic", labels=classes)),
            "macro_f1": float(f1_score(y, pred, labels=classes, average="macro", zero_division=0)),
            "recall": [float(r) for r in recall_score(y, pred, labels=classes, average=None, zero_division=0)],
            "fold_mae": errors[method],
            "fold_std": float(np.std(errors[method])),
        }

    selected = "single"
    for method in list(errors)[1:]:
        if np.all(np.array(errors[method]) < np.array(errors[selected])):
            selected = method
    (out / "ensemble_comparison.json").write_text(json.dumps(dict(fold_mae=errors, summary=summary, selected=selected), indent=2))
    if selected != "single":
        frozen["blend"] = dict(
            second_model=pair[1]["model"],
            second_mode=pair[1]["representation"],
            second_config=json.loads(pair[1]["config"]),
            **fit_rule(scores, y, selected),
        )
    else:
        frozen.pop("blend", None)
    (out / "best_hyperparameters.json").write_text(json.dumps(frozen, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    compare(args.out, args.data)
