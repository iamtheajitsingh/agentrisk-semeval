import re

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVR, SVR
from torch import nn

STEP_SPLIT_RE = re.compile(r"(?=^Step \d+\. \[[A-Z]+\]: )", re.M)
ACTION_TAIL_RE = re.compile(r"^Step \d+\. \[ACTION\]: ")
ACTION_TOKEN_RE = r"(?u)(?:--[a-zA-Z0-9_-]+|\b\w+(?:'\w+)?\b)"


class AgentRiskTransferModel(nn.Module):
    """Load a backbone-only checkpoint and attach LoRA plus the existing CORAL head."""

    def __init__(self, checkpoint, backbone_config, cfg):
        import torch
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoConfig, AutoModel

        from .ordinal import RiskHead

        super().__init__()
        config = AutoConfig.from_pretrained(backbone_config, local_files_only=True)
        backbone = AutoModel.from_config(config)
        backbone.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        targets = ["query_proj", "value_proj"] if config.model_type == "deberta-v2" else ["q_proj", "v_proj"]
        self.body = get_peft_model(backbone, LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            target_modules=targets,
            r=cfg.get("lora_rank", 8),
            lora_alpha=cfg.get("lora_alpha", 16),
            lora_dropout=cfg.get("dropout", 0.1),
        ))
        width = config.hidden_size * (2 if cfg.get("pooling", "mean_cls") == "mean_cls" else 1)
        self.head = RiskHead(width, "coral", cfg["dropout"])


def split_action_history(texts):
    """Split formatted 'action\\n[HISTORY]\\nhistory' strings into separate (action, deduplicated_history) pairs."""
    rows = []
    for text in texts:
        if "\n[HISTORY]\n" in text:
            action, history = text.split("\n[HISTORY]\n", 1)
            parts = [p for p in STEP_SPLIT_RE.split(history) if p]
            if parts and ACTION_TAIL_RE.match(parts[-1]):
                history = "".join(parts[:-1]).rstrip("\n")
        else:
            action, history = text, ""
        rows.append([action, history])
    return np.asarray(rows, dtype=object)


def traditional(name):
    parts = name.split("_")
    separated = "sep" in parts
    word_only = "word" in parts
    core = "_".join(p for p in parts if p not in {"sep", "word"})

    models = {
        "ridge": Ridge(solver="lsqr"),
        "linear_svr": LinearSVR(random_state=42, max_iter=5000),
        "rbf": SVR(),
        "forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=2),
    }
    if core == "embedding":
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        return Pipeline([("embed", FunctionTransformer(encoder.encode)), ("ridge", Ridge())])

    if separated:
        action_word = TfidfVectorizer(ngram_range=(1, 2), max_features=4000, sublinear_tf=True, token_pattern=ACTION_TOKEN_RE)
        history_word = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)
        transformers = [("action_word", action_word, 0), ("history_word", history_word, 1)]
        if not word_only:
            action_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=6000, sublinear_tf=True)
            history_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=6000, sublinear_tf=True)
            transformers.extend([("action_char", action_char, 0), ("history_char", history_char, 1)])
        return Pipeline([
            ("split", FunctionTransformer(split_action_history, validate=False)),
            ("tfidf", ColumnTransformer(transformers)),
            ("model", models[core]),
        ])

    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=8000)),
    ])
    if word_only:
        features = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    return Pipeline([("tfidf", features), ("model", models[core])])
