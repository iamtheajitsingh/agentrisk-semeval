import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from .data import export, labels, represent


def predict(directory, frame):
    choice = json.loads((directory/"best_hyperparameters.json").read_text())
    model = joblib.load(directory/"final.joblib")
    first = model.predict(represent(frame, choice["representation"]))
    del model
    if "blend" not in choice:
        return labels(first)
    rule = choice["blend"]
    second = joblib.load(directory/"second.joblib").predict(represent(frame, rule["second_mode"]))
    return np.digitize(rule["weight"]*np.asarray(first)+(1-rule["weight"])*np.asarray(second), rule["thresholds"])+1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    frame = pd.read_json(args.input, lines=True, dtype={"example_id":str})
    export(frame, predict(args.directory, frame), args.output)
