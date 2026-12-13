import argparse
import json
from pathlib import Path

import optuna
from .train import ROOT, run


def tune(model, mode, data, out, trials):
    base = json.loads((ROOT/"configs/local.json").read_text())
    def objective(trial):
        config = dict(base, lr=trial.suggest_float("lr", 8e-6, 4e-5, log=True),
                      epochs=trial.suggest_int("epochs", 2, 5), decay=trial.suggest_float("decay", 0., .05),
                      warmup=trial.suggest_float("warmup", 0., .15), dropout=trial.suggest_float("dropout", .05,.2),
                      batch=trial.suggest_categorical("batch",[1,2]), accum=trial.suggest_categorical("accum",[4,8]),
                      length=trial.suggest_categorical("length",[128,256,512]))
        if model.endswith("@hybrid"):
            config["weight"] = trial.suggest_float("weight", .2, .8)
        dest = out/f"trial-{trial.number}"
        dest.mkdir(parents=True, exist_ok=True)
        path = dest/"config.json"
        path.write_text(json.dumps(config))
        run(argv=["cv","--models",model,"--modes",mode,"--data",str(data),"--out",str(dest),"--config",str(path)])
        import pandas as pd
        return pd.read_csv(dest/"model_comparison.csv").iloc[0].mae
    out.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=trials, catch=(RuntimeError,))
    (out/"selected_config.json").write_bytes((out/f"trial-{study.best_trial.number}"/"config.json").read_bytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--mode", default="head_tail")
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("outputs/tuning"))
    args = p.parse_args()
    tune(args.model, args.mode, args.data, args.out, args.trials)
