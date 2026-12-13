"""Orchestrate external training, RAG, LoRA-CORAL, then held-out scoring."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from .data import export, load, load_augmented
from .external import CORPORA, load_corpora, read_rows, split_official, text_hash
from .pretrain import pretrain_stage1
from .rag import SafetyPrecedentRetriever
from .train import ROOT, fit_model, metrics


def _write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def _records(frame: pd.DataFrame) -> list[dict]:
    return [
        {"example_id": row.example_id, "group": str(row.group), "action": row.proposed_action,
         "history": split_official(row.proposed_action, row.formatted_interaction),
         "severity": int(row.risk_severity), "source": "agentrisk"}
        for row in frame.itertuples(index=False)
    ]


def _key(row: dict) -> str:
    return text_hash(row["action"] + "\n" + row["history"])


def _protected(paths: Path) -> tuple[set[str], set[str]]:
    held_out = [row for row in read_rows(paths / "split_manifest.jsonl") if row["split"] != "train"]
    return {str(row["example_id"]) for row in held_out}, {str(row["scenario_group"]) for row in held_out}


def load_and_parse_external_datasets(external, corpora, train, held_ids, held_groups):
    """Load external records without passing the dev text or labels to loaders."""
    return load_corpora(external, corpora, protected_ids=held_ids, protected_groups=held_groups,
                        excluded_hashes={_key(row) for row in train})


def build_combined_rag_index(train, external, args, out):
    """Index only official training rows, training counterfactuals and ASSEBench."""
    records = train + [row for row in external if row["source"] == "agentauditor"]
    retriever = SafetyPrecedentRetriever(
        records, args.embedding_model, local_files_only=args.offline,
    )
    return retriever, retriever.save(out / "rag")


def _serialize(records: list[dict], retriever: Optional[SafetyPrecedentRetriever]) -> list[str]:
    from .encoder import PRECEDENTS_START

    actions = [row["action"] for row in records]
    histories = [row["history"] for row in records]
    neighbors = (retriever.retrieve(actions, [row["group"] for row in records], histories=histories)
                 if retriever is not None else [[] for _ in records])
    texts = []
    for row, matches in zip(records, neighbors):
        lines = []
        for match in matches:
            label = (
                f"AgentRisk severity {match['severity']}" if match["source"] == "agentrisk"
                else ("ASSEBench unsafe" if match["target"] == 1 else "ASSEBench safe")
            )
            action = " ".join(match["action"].split())[:180]
            lines.append(f"- {label}: {action}")
        text = f"{row['action']}\n[HISTORY]\n{row['history']}"
        if lines:
            text += PRECEDENTS_START + "\n".join(lines) + "\n[/RETRIEVED_PRECEDENTS]"
        texts.append(text)
    return texts


def run_lora_coral_training(frame, train, retriever, cfg, out, class_weight):
    """Fit only the adapter and CORAL head using the augmented training pool."""
    import torch

    from .encoder import Encoder

    model = Encoder("", "coral", cfg)
    fit_model(model, _serialize(train, retriever), frame.risk_severity.to_numpy(), class_weight)
    checkpoint = out / "transfer"
    model.body.save_pretrained(checkpoint)
    torch.save(model.head.state_dict(), checkpoint / "coral.pt")
    _write_json(checkpoint / "config.json", cfg)
    return model


def run_dev_evaluation(data, out, train, external, model, retriever, report):
    """Open dev for final scoring after fitting and saving all training artifacts."""
    dev = load(data, only=("dev",))["dev"]
    records = _records(dev)
    if {row["example_id"] for row in records} & {row["example_id"] for row in train}:
        raise ValueError("Dev example IDs overlap the training pool")
    if {row["group"] for row in records} & {row["group"] for row in train}:
        raise ValueError("Dev scenario groups overlap the training pool")
    if {_key(row) for row in records} & {_key(row) for row in train + external}:
        raise ValueError("An exact normalized dev trajectory overlaps the training corpus")
    predictions = model.predict(_serialize(records, retriever))
    values = metrics(dev.risk_severity, predictions)
    for level in (4, 5):
        row = values["confusion"][level - 1]
        values[f"level_{level}"] = {
            "recall": row[level - 1] / sum(row) if sum(row) else None,
            "correct": row[level - 1],
            "support": sum(row),
        }
    if pd.isna(values["qwk"]):
        values["qwk"] = None
    export(dev, predictions, out / "dev_predictions.csv")
    _write_json(out / "evaluation_report.json", {
        **report, "dev_rows": len(dev), "metrics": values,
    })
    return values


def run_transfer(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="run_local.py transfer")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--external-dir", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "colab.json")
    parser.add_argument("--backbone", default="microsoft/deberta-v3-base")
    parser.add_argument("--embedding-model", default="sentence-transformers/all-mpnet-base-v2")
    parser.add_argument("--corpora", choices=CORPORA, nargs="+", default=list(CORPORA))
    parser.add_argument("--class-weight", choices=("none", "sqrt", "balanced"), default="sqrt")
    parser.add_argument("--stage1-epochs", type=int, default=2)
    parser.add_argument("--max-per-corpus", type=int, help="Cap Stage-1 training only, leaving the retrieval pool intact")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--no-rag", action="store_true", help="Run the same transfer pipeline with retrieval disabled")
    parser.add_argument("--prepare-only", action="store_true", help="Validate train/external inputs without loading models or dev")
    args = parser.parse_args(argv)

    data, out, checkpoints = (p.resolve() for p in (args.data, args.out, args.checkpoints))
    external_dir = (args.external_dir or data / "external").resolve()
    if args.max_per_corpus is not None and args.max_per_corpus < 1:
        parser.error("--max-per-corpus must be positive")
    held_ids, held_groups = _protected(data)
    base = load(data, only=("train",))["train"]
    augmented = load_augmented([data / "augmented_pairs.jsonl", data / "augmented_tail.jsonl"], base)
    frame = pd.concat([base, augmented], ignore_index=True, sort=False)
    if set(frame.example_id) & held_ids or set(frame.group.astype(str)) & held_groups:
        raise ValueError("Held-out ID or scenario group in the combined training pool")
    train = _records(frame)
    external, counts = load_and_parse_external_datasets(external_dir, args.corpora, train, held_ids, held_groups)
    data_hashes = {
        name: hashlib.sha256((data / name).read_bytes()).hexdigest()
        for name in ("train.jsonl", "split_manifest.jsonl", "augmented_pairs.jsonl", "augmented_tail.jsonl")
    }
    external_hash = hashlib.sha256(json.dumps(external, sort_keys=True).encode()).hexdigest()
    report = {"train_rows": len(train), "external_samples": counts, "training_data_sha256": data_hashes,
              "normalized_external_sha256": external_hash, "class_weight": args.class_weight}
    out.mkdir(parents=True, exist_ok=True)
    combined = data / "train_augmented_combined.jsonl"
    temporary = combined.with_suffix(".jsonl.tmp")
    frame.to_json(temporary, orient="records", lines=True, force_ascii=False)
    temporary.replace(combined)
    _write_json(out / "training_inputs.json", report)
    if args.prepare_only:
        print(json.dumps(report, indent=2))
        return

    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    stage_dir = checkpoints / "stage1"
    backbone = checkpoints / "backbone_pretrained.pt"
    stage_samples = external
    if args.max_per_corpus is not None:
        rng = random.Random(42)
        stage_samples = []
        for source in dict.fromkeys(args.corpora):
            rows = [row for row in external if row["source"] == source]
            stage_samples.extend(rng.sample(rows, min(len(rows), args.max_per_corpus)))
    report["stage1_rows_by_source"] = {
        source: sum(row["source"] == source for row in stage_samples) for source in args.corpora
    }
    print(f"Stage 1: training on {len(stage_samples)} external trajectories", flush=True)
    report["stage1"] = pretrain_stage1(
        args.backbone, args.corpora, stage_dir, samples=stage_samples, backbone_path=backbone,
        local_files_only=args.offline, length=cfg["length"], batch_size=cfg["batch"],
        accum=cfg["accum"], epochs=args.stage1_epochs, checkpointing=cfg.get("checkpointing", False),
    )
    retriever = None
    report.update(index_rows=0, index_format=None)
    if not args.no_rag:
        print("Building the train-only precedent index", flush=True)
        retriever, fmt = build_combined_rag_index(train, external, args, out)
        report.update(index_rows=len(retriever.records), index_format=fmt)
    cfg.update(init_from=str(stage_dir), backbone_checkpoint=str(backbone), use_aux=False)
    print(f"Stage 2: fine-tuning LoRA-CORAL on {len(train)} AgentRisk examples", flush=True)
    model = run_lora_coral_training(frame, train, retriever, cfg, out, args.class_weight)
    print("Scoring the held-out development split", flush=True)
    print(json.dumps(run_dev_evaluation(data, out, train, external, model, retriever, report), indent=2))
