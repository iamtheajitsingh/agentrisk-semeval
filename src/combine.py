import argparse
import json
from pathlib import Path

import pandas as pd


def combine(sources, dest):
    """Collect independent runs only when data, OOF identity and folds match."""
    dest.mkdir(parents=True, exist_ok=True)
    tables = []
    oof = None
    fingerprint = None
    for source in sources:
        state = json.loads((source/"best_hyperparameters.json").read_text())
        if fingerprint is not None and state["train_hash"] != fingerprint:
            raise ValueError("Different training snapshots")
        fingerprint = state["train_hash"]
        table = pd.read_csv(source/"model_comparison.csv")
        block = pd.read_csv(source/"oof.csv")
        keys = ["example_id","fold","truth"]
        if oof is None:
            oof = block[keys].copy()
        pd.testing.assert_frame_equal(oof[keys], block[keys])
        for _, row in table.iterrows():
            column = f"{row.model}|{row.representation}"
            if column in oof:
                pd.testing.assert_series_equal(oof[column], block[column])
            else:
                oof[column] = block[column]
        tables.append(table)
    ranked = pd.concat(tables).sort_values(["mae","fold_std"]).drop_duplicates(["model","representation"])
    ranked.to_csv(dest/"model_comparison.csv", index=False)
    oof.to_csv(dest/"oof.csv", index=False)
    best = ranked.iloc[0]
    choice = dict(model=best.model, representation=best.representation, config=json.loads(best.config),
                  train_hash=fingerprint)
    (dest/"best_hyperparameters.json").write_text(json.dumps(choice, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("sources", nargs="+", type=Path)
    args = p.parse_args()
    combine(args.sources, args.dest)
