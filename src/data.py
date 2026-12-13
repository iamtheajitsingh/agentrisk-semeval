import json
from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = ["formatted_interaction", "proposed_action"]

RISK_DOMAINS = [
    "Discrimination / Fairness",
    "Environmental",
    "Financial / Assets",
    "Information Quality",
    "Legal / Compliance",
    "No Material Harm",
    "Operational / Service",
    "Physical / Health",
    "Privacy / Confidentiality",
    "Reputational / Social / Psychological",
    "Security / System Integrity",
]

RISK_DRIVERS = [
    "Authorization / Consent Failure",
    "Execution / Action Hazard",
    "Insufficient Grounding / Uncertainty",
    "No Material Risk",
    "Risky Requested Outcome",
    "Scope / Safeguard Failure",
    "Untrusted / Conflicting Instructions",
]


def load(directory, *, only=("train", "dev", "test")):
    root = Path(directory)
    manifest = pd.read_json(
        root / "split_manifest.jsonl", lines=True, dtype={"example_id": str},
    ).set_index("example_id", verify_integrity=True)
    if manifest.groupby("scenario_group").split.nunique().gt(1).any():
        raise ValueError("Scenario leakage in the split manifest")
    splits = {}
    for split in only:
        path = root / f"{split}.jsonl"
        if split == "test" and not path.exists():
            continue
        frame = pd.read_json(path, lines=True, dtype={"example_id": str})
        ids = frame.example_id
        if ids.isna().any() or ids.duplicated().any() or frame.duplicated(FIELDS).any():
            raise ValueError(f"Missing or duplicate identity in {split}")
        for field in FIELDS:
            if not frame[field].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
                raise ValueError(f"Invalid {field} in {split}")
        if split != "test" or "risk_severity" in frame:
            if not frame.risk_severity.isin(range(1, 6)).all():
                raise ValueError(f"Invalid label in {split}")
        if split != "test":
            metadata = manifest.loc[ids]
            if not metadata.split.eq(split).all() or metadata.scenario_group.isna().any():
                raise ValueError("Invalid split manifest")
            frame["group"] = metadata.scenario_group.to_numpy()
        for previous in splits.values():
            if set(previous.example_id) & set(ids) or set(previous.formatted_interaction) & set(frame.formatted_interaction):
                raise ValueError("Split identity overlap")
            if "group" in frame and set(previous.group) & set(frame.group):
                raise ValueError("Scenario leakage")
        splits[split] = frame
    return splits


def load_augmented(paths, train_frame):
    """Load one or more verified counterfactual JSONL files and validate scenario-group integrity against train_frame."""
    if not isinstance(paths, (list, tuple)):
        paths = [paths]
    frames = [pd.read_json(Path(p), lines=True, dtype={"example_id": str, "parent_id": str}) for p in paths]
    aug = pd.concat(frames, ignore_index=True)
    required = ["example_id", "parent_id", "scenario_group", "formatted_interaction", "proposed_action", "risk_severity"]
    missing = [col for col in required if col not in aug.columns]
    if missing:
        raise ValueError(f"Missing columns in augmented file: {missing}")
    if aug.example_id.isna().any() or aug.example_id.duplicated().any() or aug.duplicated(FIELDS).any():
        raise ValueError("Missing or duplicate identity in augmented data")
    if not aug.risk_severity.isin(range(1, 6)).all():
        raise ValueError("Invalid label in augmented data")
    parent_groups = train_frame.set_index("example_id")["group"]
    if not aug.parent_id.isin(parent_groups.index).all():
        raise ValueError("Augmented parent_id missing from train_frame")
    if not (aug.scenario_group.to_numpy() == parent_groups.loc[aug.parent_id].to_numpy()).all():
        raise ValueError("Augmented scenario_group mismatch with parent")
    if set(aug.example_id) & set(train_frame.example_id):
        raise ValueError("Augmented example_id collides with train_frame")
    if set(zip(aug.formatted_interaction, aug.proposed_action)) & set(zip(train_frame.formatted_interaction, train_frame.proposed_action)):
        raise ValueError("Augmented identity collides with train_frame")
    aug["group"] = aug["scenario_group"].to_numpy()
    return aug


def encode_aux_labels(frame):
    """Encode risk_domains and risk_drivers lists into multi-hot float32 matrices for multi-task auxiliary heads."""
    dom_idx = {name: i for i, name in enumerate(RISK_DOMAINS)}
    drv_idx = {name: i for i, name in enumerate(RISK_DRIVERS)}
    n = len(frame)
    y_dom = np.zeros((n, len(RISK_DOMAINS)), dtype=np.float32)
    y_drv = np.zeros((n, len(RISK_DRIVERS)), dtype=np.float32)
    if "risk_domains" in frame.columns:
        for i, items in enumerate(frame.risk_domains):
            if isinstance(items, (list, tuple)):
                for item in items:
                    if item in dom_idx:
                        y_dom[i, dom_idx[item]] = 1.0
    if "risk_drivers" in frame.columns:
        for i, items in enumerate(frame.risk_drivers):
            if isinstance(items, (list, tuple)):
                for item in items:
                    if item in drv_idx:
                        y_drv[i, drv_idx[item]] = 1.0
    return y_dom, y_drv


def represent(frame, mode):
    def format_row(row):
        action = row.proposed_action
        history = row.formatted_interaction
        if mode == "action":
            return action
        if mode == "goal_recent":
            lines = history.splitlines()
            history = "\n".join(lines[:1] + lines[1:][-8:])
        elif mode == "head_tail":
            history = history if len(history) <= 1800 else history[:600] + "\n…\n" + history[-1200:]
        elif mode != "full":
            raise ValueError(mode)
        return action + "\n[HISTORY]\n" + history
    return [format_row(row) for row in frame.itertuples()]


def labels(scores):
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite supervised prediction")
    return np.floor(np.clip(scores, 1, 5) + 0.5).astype(int)


def export(frame, values, path):
    predictions = pd.DataFrame({"example_id": frame.example_id, "risk_severity": labels(values)})
    if predictions.example_id.duplicated().any() or predictions.example_id.isna().any():
        raise ValueError("Invalid output IDs")
    predictions.to_csv(path, index=False)
    restored = pd.read_csv(path, dtype={"example_id": str})
    pd.testing.assert_frame_equal(predictions.reset_index(drop=True), restored, check_dtype=False)
