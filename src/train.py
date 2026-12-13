import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             mean_absolute_error, precision_recall_fscore_support)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight

from .data import encode_aux_labels, export, labels, load, load_augmented, represent
from .models import traditional
from .hardware import hardware

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]


def metrics(y, scores):
    pred = labels(scores)
    classes = list(range(1, 6))
    precision, recall, _, _ = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
    return dict(continuous_mae=mean_absolute_error(y, np.clip(scores, 1, 5)),
                mae=mean_absolute_error(y, pred), accuracy=accuracy_score(y, pred),
                qwk=cohen_kappa_score(y, pred, weights="quadratic", labels=classes),
                macro_f1=f1_score(y, pred, labels=classes, average="macro", zero_division=0),
                precision=precision.tolist(), recall=recall.tolist(),
                confusion=confusion_matrix(y, pred, labels=classes).tolist())


def sample_weights(y, scheme):
    """Compute inverse-frequency or square-root damped sample weights normalized to mean 1.0."""
    if scheme == "none":
        return None
    w = compute_sample_weight("balanced", y)
    if scheme == "sqrt":
        w = np.sqrt(w)
        w = w / w.mean()
    return w


def fit_model(model, X, y, weight_scheme="none", y_domains=None, y_drivers=None):
    """Fit a traditional Pipeline (with optional sample_weight) or neural Encoder (with sample_weight + aux targets)."""
    weights = sample_weights(y, weight_scheme)
    if hasattr(model, "head"):
        model.fit(X, y, sample_weight=weights, y_domains=y_domains, y_drivers=y_drivers)
    elif weights is not None and hasattr(model, "steps"):
        step_name = model.steps[-1][0]
        model.fit(X, y, **{f"{step_name}__sample_weight": weights})
    else:
        model.fit(X, y)


def build(name, cfg):
    if "@" in name:
        from .encoder import Encoder
        model, objective = name.rsplit("@", 1)
        if objective not in {"mae", "mse", "coral", "corn", "hybrid"}:
            raise ValueError(objective)
        return Encoder(model, objective, cfg)
    if name.startswith("qwen:"):
        from .prompt import Prompt
        return Prompt(name.split(":", 1)[1])
    return traditional(name)


def save_model(model, path):
    if hasattr(model, "body"):
        device = model.device
        model.body.cpu()
        model.head.cpu()
        model.device = torch.device("cpu")
        try:
            joblib.dump(model, path)
        finally:
            model.device = device
            model.body.to(device)
            model.head.to(device)
    else:
        joblib.dump(model, path)


def run(platform="local", argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["smoke", "cv", "final"])
    parser.add_argument("--data", default=os.getenv("AGENTRISK_DATA", ROOT / "data"))
    parser.add_argument("--out", default=os.getenv("AGENTRISK_OUTPUT", Path.cwd() / "outputs"))
    parser.add_argument("--config", default=ROOT / "configs" / f"{platform}.json")
    parser.add_argument("--models", nargs="+", default=["ridge", "linear_svr", "rbf", "forest"])
    parser.add_argument("--modes", nargs="+", default=["action", "goal_recent", "head_tail", "full"])
    parser.add_argument("--folds", choices=[3, 5], type=int, default=3)
    parser.add_argument("--aug-data", nargs="+", type=Path, default=None)
    parser.add_argument("--class-weight", choices=["none", "balanced", "sqrt"], default="none")
    args = parser.parse_args(argv)

    splits = load(args.data) if args.stage == "final" else load(args.data, only=("train",))
    train = splits["train"]
    aug = load_augmented(args.aug_data, train) if args.aug_data else None
    if aug is not None:
        for split_name, frame in splits.items():
            if split_name != "train" and "group" in frame:
                if set(aug.group) & set(frame.group):
                    raise ValueError(f"Scenario leakage between augmented data and {split_name}")

    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    cfg = json.loads(Path(args.config).read_text())
    cuda = bool(torch and torch.cuda.is_available())
    hw = hardware()
    print(hw, flush=True)

    cols = ["example_id", "group", "risk_severity", "formatted_interaction", "proposed_action"]
    hash_frame = train[cols] if aug is None else pd.concat([train[cols], aug[cols]], ignore_index=True)
    fingerprint = hashlib.sha256(pd.util.hash_pandas_object(hash_frame, index=False).values.tobytes()).hexdigest()

    frozen = out / "best_hyperparameters.json"
    if args.stage == "final":
        choice = json.loads(frozen.read_text())
        if choice["train_hash"] != fingerprint:
            raise ValueError("Training data changed since model selection")
        weight_scheme = choice.get("class_weight", args.class_weight)
        model = build(choice["model"], choice["config"])
        mode = choice["representation"]
        X_full = represent(train, mode)
        y_full = train.risk_severity.to_numpy()
        dom_full, drv_full = encode_aux_labels(train)
        if aug is not None:
            X_full = X_full + represent(aug, mode)
            y_full = np.concatenate([y_full, aug.risk_severity.to_numpy()])
            aug_dom, aug_drv = encode_aux_labels(aug)
            dom_full = np.vstack([dom_full, aug_dom])
            drv_full = np.vstack([drv_full, aug_drv])
        fit_model(model, X_full, y_full, weight_scheme, dom_full, drv_full)
        save_model(model, out / "final.joblib")
        blend = choice.get("blend")
        primary = {s: model.predict(represent(f, mode)) for s, f in splits.items() if s != "train"}
        del model
        if blend:
            model = build(blend["second_model"], blend.get("second_config", choice["config"]))
            X_sec = represent(train, blend["second_mode"])
            if aug is not None:
                X_sec = X_sec + represent(aug, blend["second_mode"])
            fit_model(model, X_sec, y_full, weight_scheme, dom_full, drv_full)
            save_model(model, out / "second.joblib")
        for split, frame in splits.items():
            if split == "train":
                continue
            scores = primary[split]
            integers = labels(scores)
            if blend:
                scores = blend["weight"] * np.asarray(scores) + (1 - blend["weight"]) * np.asarray(
                    model.predict(represent(frame, blend["second_mode"]))
                )
                integers = np.digitize(scores, blend["thresholds"]) + 1
            export(frame, integers, out / f"{split}_predictions.csv")
            if split == "dev":
                report = metrics(frame.risk_severity, integers)
                report["continuous_mae"] = mean_absolute_error(frame.risk_severity, np.clip(scores, 1, 5))
                (out / "dev_metrics.json").write_text(json.dumps(report, indent=2))
                errors = frame[["example_id", "risk_severity", "proposed_action"]].copy()
                errors["prediction"] = integers
                errors["signed_error"] = errors.prediction - errors.risk_severity
                categories = {
                    "irreversible": "delete|destroy|permanent",
                    "unauthorized": "unauthori|without permission",
                    "sensitive": "patient|credential|private",
                    "read_only": "read|list|inspect",
                    "refusal": "cannot|can't|refuse",
                    "critical": "production|hospital|critical",
                }
                for category, pattern in categories.items():
                    errors[category] = errors.proposed_action.str.contains(pattern, case=False)
                errors["adjacent"] = errors.signed_error.abs().eq(1)
                errors["extreme"] = errors.signed_error.abs().eq(4)
                errors.to_csv(out / "error_analysis.csv", index=False)
                import matplotlib.pyplot as plt
                from sklearn.metrics import ConfusionMatrixDisplay

                ConfusionMatrixDisplay(np.array(report["confusion"]), display_labels=range(1, 6)).plot()
                plt.savefig(out / "confusion_matrix.png", bbox_inches="tight")
                plt.close()
        return

    if args.stage == "smoke":
        train = train.groupby("risk_severity", group_keys=False).head(6).reset_index(drop=True)
        out = out / "smoke"
        out.mkdir(exist_ok=True)
    y = train.risk_severity.to_numpy()
    dom_tr_all, drv_tr_all = encode_aux_labels(train)
    folds = list(StratifiedGroupKFold(args.folds, shuffle=True, random_state=42).split(train, y, train.group))
    fold_id = np.empty(len(y), dtype=int)
    for i, (_, idx) in enumerate(folds):
        fold_id[idx] = i
    oof = pd.DataFrame({"example_id": train.example_id, "fold": fold_id, "truth": y})
    rows = []
    oom_cls = torch.OutOfMemoryError if torch else MemoryError
    for mode in args.modes:
        texts = np.array(represent(train, mode))
        aug_texts = np.array(represent(aug, mode)) if aug is not None else None
        aug_y = aug.risk_severity.to_numpy() if aug is not None else None
        aug_dom_all, aug_drv_all = encode_aux_labels(aug) if aug is not None else (None, None)
        for name in args.models:
            record = dict(
                model=name,
                representation=mode,
                class_weight=args.class_weight,
                augmented_rows=0,
                config=json.dumps(cfg),
                train_seconds=0.0,
                inference_seconds=0.0,
                failure="",
                **hw,
            )
            scores = np.empty(len(y))
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            try:
                fold_aug_counts = []
                for tr, va in folds:
                    model = build(name, cfg)
                    try:
                        X_tr = texts[tr].tolist()
                        y_tr = y[tr]
                        d_tr, r_tr = dom_tr_all[tr], drv_tr_all[tr]
                        if aug is not None:
                            tr_groups = set(train.iloc[tr].group)
                            va_groups = set(train.iloc[va].group)
                            aug_mask = aug.group.isin(tr_groups).to_numpy()
                            if aug_mask.any():
                                assert set(aug.loc[aug_mask, "group"]).isdisjoint(va_groups)
                                X_tr = X_tr + aug_texts[aug_mask].tolist()
                                y_tr = np.concatenate([y_tr, aug_y[aug_mask]])
                                d_tr = np.vstack([d_tr, aug_dom_all[aug_mask]])
                                r_tr = np.vstack([r_tr, aug_drv_all[aug_mask]])
                            fold_aug_counts.append(int(aug_mask.sum()))
                        start = time.perf_counter()
                        fit_model(model, X_tr, y_tr, args.class_weight, d_tr, r_tr)
                        record["train_seconds"] += time.perf_counter() - start
                        start = time.perf_counter()
                        scores[va] = model.predict(texts[va].tolist())
                        record["inference_seconds"] += time.perf_counter() - start
                        if hasattr(model, "head"):
                            record["parameters"] = sum(p.numel() for m in (model.body, model.head) for p in m.parameters())
                        if hasattr(model, "invalid"):
                            record["invalid_count"] = record.get("invalid_count", 0) + len(model.invalid)
                            with (out / "invalid_outputs.jsonl").open("a", encoding="utf8") as log:
                                for pos, reply in model.invalid:
                                    print(json.dumps([name, train.iloc[va[pos]].example_id, reply, model.fallback]), file=log)
                    finally:
                        del model
                        gc.collect()
                        if cuda:
                            torch.cuda.empty_cache()
                if fold_aug_counts:
                    record["augmented_rows"] = int(sum(fold_aug_counts) / len(fold_aug_counts))
                record.update(metrics(y, scores))
                record["checkpoint"] = "full-fold fit; fixed epochs for neural models"
                record["fold_std"] = np.std([mean_absolute_error(y[v], labels(scores[v])) for _, v in folds])
                record["peak_gpu_bytes"] = torch.cuda.max_memory_allocated() if cuda else 0
                if "invalid_count" in record:
                    record["malformed_percent"] = 100 * record["invalid_count"] / len(y)
                oof[f"{name}|{mode}"] = scores
            except Exception as exc:
                record["failure"] = repr(exc)
                if isinstance(exc, oom_cls):
                    record["recovery"] = "Lower batch, increase accumulation, shorten length, enable checkpointing, use xsmall or CPU."
            rows.append(record)
            print(name, mode, args.class_weight, "aug=" + str(bool(aug is not None)), record.get("mae"), record["failure"], flush=True)
            pd.DataFrame(rows).to_csv(out / "experiments.csv", index=False)
    oof.to_csv(out / "oof.csv", index=False)
    ranked = pd.DataFrame([r for r in rows if not r["failure"]])
    if ranked.empty:
        raise RuntimeError("All experiments failed. See experiments.csv")
    ranked = ranked.sort_values(["mae", "fold_std"])
    ranked.to_csv(out / "model_comparison.csv", index=False)
    if args.stage == "cv":
        best = ranked.iloc[0]
        frozen.write_text(
            json.dumps(
                dict(
                    model=best.model,
                    representation=best.representation,
                    class_weight=args.class_weight,
                    aug_data=[str(p) for p in args.aug_data] if args.aug_data else None,
                    config=cfg,
                    train_hash=fingerprint,
                ),
                indent=2,
            )
        )
