import hashlib
import json
from pathlib import Path

import numpy as np

from .train import fit_model


def inner_predictions(
    cache,
    train_hash,
    model_name,
    config,
    mode,
    fit_rows,
    score_rows,
    texts,
    y,
    build,
    extra_texts=None,
    extra_y=None,
    weight_scheme="none",
    y_domains=None,
    y_drivers=None,
    extra_domains=None,
    extra_drivers=None,
):
    # Include implementation digests so a changed estimator cannot reuse old scores.
    source = Path(__file__).parent
    digest = hashlib.sha256()
    for filename in ("models.py", "encoder.py", "ordinal.py", "prompt.py", "data.py", "train.py"):
        digest.update((source / filename).read_bytes())
    digest.update(json.dumps([train_hash, model_name, config, mode, weight_scheme, len(extra_y) if extra_y is not None else 0], sort_keys=True).encode())
    digest.update(fit_rows.astype("<i8").tobytes())
    digest.update(score_rows.astype("<i8").tobytes())
    path = cache / (digest.hexdigest() + ".npy")
    if path.is_file():
        return np.load(path, allow_pickle=False)
    model = build(model_name, config)
    X_fit = texts[fit_rows].tolist()
    y_fit = y[fit_rows]
    d_fit = y_domains[fit_rows] if y_domains is not None else None
    r_fit = y_drivers[fit_rows] if y_drivers is not None else None
    if extra_texts is not None and len(extra_texts):
        X_fit = X_fit + extra_texts.tolist()
        y_fit = np.concatenate([y_fit, extra_y])
        if d_fit is not None and extra_domains is not None:
            d_fit = np.vstack([d_fit, extra_domains])
        if r_fit is not None and extra_drivers is not None:
            r_fit = np.vstack([r_fit, extra_drivers])
    fit_model(model, X_fit, y_fit, weight_scheme, d_fit, r_fit)
    scores = np.asarray(model.predict(texts[score_rows].tolist()), dtype=float)
    if scores.shape != (len(score_rows),) or not np.isfinite(scores).all():
        raise ValueError("Invalid inner-fold scores")
    cache.mkdir(exist_ok=True, parents=True)
    import os

    tmp = path.with_suffix(f".{os.getpid()}.npy")
    np.save(tmp, scores, allow_pickle=False)
    tmp.replace(path)
    return scores
