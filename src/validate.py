import argparse
import hashlib
import json
from pathlib import Path
from .data import FIELDS, load


def report(path):
    result = {}
    for split, frame in load(path).items():
        result[split] = dict(rows=len(frame), columns=frame.columns.tolist(),
                             missing=frame.isna().sum().to_dict(),
                             duplicates=int(frame.duplicated(FIELDS).sum()),
                             text_lengths={col:frame[col].str.len().describe().to_dict() for col in FIELDS},
                             sha256=hashlib.sha256((path/f"{split}.jsonl").read_bytes()).hexdigest())
        if "risk_severity" in frame:
            result[split]["levels"] = frame.risk_severity.value_counts().sort_index().to_dict()
        if "group" in frame:
            result[split]["scenario_groups"] = frame.group.nunique()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("outputs/validation.json"))
    args = p.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report(args.data), indent=2))
