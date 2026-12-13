import math
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import RISK_DOMAINS, RISK_DRIVERS
from .models import AgentRiskTransferModel, split_action_history
from .ordinal import RiskHead


PRECEDENTS_START = "\n[RETRIEVED_PRECEDENTS]\n"


def _head_tail(tokens, limit):
    if len(tokens) <= limit:
        return tokens
    head = (limit + 2) // 3
    tail = limit - head
    return tokens[:head] + (tokens[-tail:] if tail else [])


def encode_pairs(tokenizer, actions, histories, max_length, device, *, precedents=None):
    """Allocate the token budget to the proposed action first."""
    special = tokenizer.num_special_tokens_to_add(pair=True)
    if max_length <= special:
        raise ValueError("Sequence length must leave room for action tokens")
    action_ids = tokenizer(list(actions), add_special_tokens=False)["input_ids"]
    history_ids = tokenizer(list(histories), add_special_tokens=False)["input_ids"]
    precedent_ids = (
        tokenizer(list(precedents), add_special_tokens=False)["input_ids"]
        if precedents is not None else [[] for _ in histories]
    )
    rows = []
    for action, history, precedent in zip(action_ids, history_ids, precedent_ids):
        action = action[:max_length - special]
        budget = max_length - special - len(action)
        # Give a long interaction at least three quarters of the context budget.
        reserve = min(len(precedent), max(budget // 4, budget - len(history)))
        context = _head_tail(history, budget - reserve) + precedent[:reserve]
        rows.append({"input_ids": tokenizer.build_inputs_with_special_tokens(action, context)})
    return tokenizer.pad(rows, padding=True, return_attention_mask=True, return_tensors="pt").to(device)


class Encoder:
    """Transformer encoder with action-preserving pair tokenization, attention pooling, ordinal loss, and auxiliary heads."""

    def __init__(self, model, objective, cfg):
        from transformers import AutoModel, AutoTokenizer

        self.cfg = cfg
        self.pooling = cfg.get("pooling", "mean_cls")
        self.aux_weight = float(cfg.get("aux_weight", 0.25))
        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        backbone_source = cfg.get("init_from") or model
        self.tokenizer = AutoTokenizer.from_pretrained(backbone_source)
        if cfg.get("backbone_checkpoint"):
            if objective != "coral":
                raise ValueError("The transfer model uses CORAL")
            transfer = AgentRiskTransferModel(cfg["backbone_checkpoint"], backbone_source, cfg).to(self.device)
            self.body, self.head = transfer.body, transfer.head
        else:
            self.body = AutoModel.from_pretrained(backbone_source).to(self.device)
            if cfg.get("stage1_state"):
                state = torch.load(cfg["stage1_state"], map_location="cpu", weights_only=True)
                self.body.load_state_dict(state, strict=True)
                del state
            hidden_size = self.body.config.hidden_size
            head_width = hidden_size * 2 if self.pooling == "mean_cls" else hidden_size
            n_domains = len(RISK_DOMAINS) if cfg.get("use_aux", True) else 0
            n_drivers = len(RISK_DRIVERS) if cfg.get("use_aux", True) else 0
            self.head = RiskHead(head_width, objective, cfg["dropout"], n_domains=n_domains, n_drivers=n_drivers).to(self.device)
        if cfg.get("checkpointing"):
            if cfg.get("backbone_checkpoint"):
                self.body.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            else:
                self.body.gradient_checkpointing_enable()

    def batch(self, texts):
        max_len = int(self.cfg["length"])
        if self.cfg.get("backbone_checkpoint") or self.cfg.get("preserve_context"):
            pairs = [text.partition("\n[HISTORY]\n") for text in texts]
            actions, _, histories = zip(*pairs)
            contexts = [text.rpartition(PRECEDENTS_START) for text in histories]
            histories = [history if separator else remainder for history, separator, remainder in contexts]
            precedents = [separator + remainder if separator else "" for _, separator, remainder in contexts]
            return encode_pairs(self.tokenizer, actions, histories, max_len, self.device, precedents=precedents)
        pairs = split_action_history(list(texts))
        actions = pairs[:, 0].tolist()
        histories = pairs[:, 1].tolist()
        if any(h for h in histories):
            trunc = "only_second" if max_len >= 128 else True
            try:
                return self.tokenizer(
                    actions,
                    histories,
                    return_token_type_ids=False,
                    padding=True,
                    truncation=trunc,
                    max_length=max_len,
                    return_tensors="pt",
                ).to(self.device)
            except ValueError:
                pass
        return self.tokenizer(
            list(texts),
            return_token_type_ids=False,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(self.device)

    def pool(self, encoded):
        hidden_states = self.body(**encoded).last_hidden_state
        cls_vec = hidden_states[:, 0]
        if self.pooling == "cls":
            return cls_vec
        mask = encoded["attention_mask"].unsqueeze(-1).float()
        mean_vec = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        if self.pooling == "mean":
            return mean_vec
        return torch.cat([cls_vec, mean_vec], dim=-1)

    def fit(self, texts, y, sample_weight=None, y_domains=None, y_drivers=None):
        from transformers import get_linear_schedule_with_warmup

        c = self.cfg
        n = len(texts)
        sw = torch.ones(n, dtype=torch.float32) if sample_weight is None else torch.as_tensor(sample_weight, dtype=torch.float32)
        dom = torch.zeros((n, len(RISK_DOMAINS)), dtype=torch.float32) if y_domains is None else torch.as_tensor(y_domains, dtype=torch.float32)
        drv = torch.zeros((n, len(RISK_DRIVERS)), dtype=torch.float32) if y_drivers is None else torch.as_tensor(y_drivers, dtype=torch.float32)
        has_aux = (y_domains is not None) or (y_drivers is not None)

        dataset = list(zip(list(texts), list(y), sw, dom, drv))
        loader = DataLoader(dataset, batch_size=c["batch"], shuffle=True)
        parameters = [p for p in (*self.body.parameters(), *self.head.parameters()) if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=c["lr"], weight_decay=c["decay"])
        steps = math.ceil(len(loader) / c["accum"]) * c["epochs"]
        scheduler = get_linear_schedule_with_warmup(optimizer, round(c["warmup"] * steps), steps)

        self.body.train()
        self.head.train()
        for epoch in range(c["epochs"]):
            for i, (batch_txt, target, batch_w, batch_dom, batch_drv) in enumerate(loader):
                encoded = self.batch(batch_txt)
                hidden = self.pool(encoded)
                w_tensor = batch_w.to(self.device) if sample_weight is not None else None
                dom_tensor = batch_dom.to(self.device) if (has_aux and y_domains is not None) else None
                drv_tensor = batch_drv.to(self.device) if (has_aux and y_drivers is not None) else None
                _, loss = self.head(
                    hidden,
                    target.to(self.device),
                    c["weight"],
                    sample_weight=w_tensor,
                    y_domains=dom_tensor,
                    y_drivers=drv_tensor,
                    aux_weight=self.aux_weight,
                )
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                group_size = min(c["accum"], len(loader) - (i // c["accum"]) * c["accum"])
                (loss / group_size).backward()
                if (i + 1) % c["accum"] == 0 or i + 1 == len(loader):
                    torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
        return self

    @torch.inference_mode()
    def predict(self, texts):
        self.body.eval()
        self.head.eval()
        scores = []
        for batch_txt in DataLoader(list(texts), batch_size=self.cfg["batch"]):
            encoded = self.batch(batch_txt)
            hidden = self.pool(encoded)
            scores.extend(self.head(hidden, weight=self.cfg["weight"])[0].cpu().tolist())
        return np.array(scores)
