"""Stage-1 supervision and backbone-only export for AgentRisk transfer."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional, Union

from .external import CORPORA, import_toolemu, load_corpora, read_rows, split_official, text_hash


def extract_truncated_backbone(
    model_checkpoint_path: Union[Path, str], output_path: Optional[Union[Path, str]] = None,
) -> Path:
    """Extract a CPU backbone state dict from a Stage-1 checkpoint."""
    import torch

    checkpoint = Path(model_checkpoint_path)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    backbone = {key[len("backbone."):]: value for key, value in state.items()
                if key.startswith("backbone.")}
    if not backbone:
        raise ValueError(f"No backbone parameters in {checkpoint}")
    destination = Path(output_path) if output_path else checkpoint.parent / "backbone_pretrained.pt"
    if checkpoint.resolve() == destination.resolve():
        raise ValueError("The backbone export needs a different path from the full checkpoint")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".pt.tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(backbone, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def load_stage1_inputs(directory: Path, corpora, *, manifest: Path, max_per_corpus=None):
    """Screen external inputs against protected split metadata without opening dev."""
    official = list(read_rows(manifest))
    # Official training rows will also serve as validation in the grouped CV comparison.
    train = manifest.parent / "train.jsonl"
    fingerprints = set()
    if train.is_file():
        for row in read_rows(train):
            action = row["proposed_action"]
            history = split_official(action, row["formatted_interaction"])
            fingerprints.add(text_hash(action + "\n" + history))
    return load_corpora(
        directory, corpora, max_per_corpus=max_per_corpus,
        protected_ids={str(row["example_id"]) for row in official},
        protected_groups={str(row["scenario_group"]) for row in official},
        excluded_hashes=fingerprints,
    )


def pretrain_stage1(
    model_name, corpora, out_dir, local_dir=None, length=512, epochs=2,
    batch_size=2, accum=4, lr=2e-5, checkpointing=True, max_per_corpus=None,
    *, samples=None, backbone_path=None, local_files_only=False, device_name="auto", amp=False,
) -> dict:
    """Learn separate safety and action/context matching objectives before CORAL transfer."""
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import DataLoader
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    from .encoder import encode_pairs

    corpora = tuple("agentauditor" if name == "assebench" else name for name in corpora)
    if samples is None:
        directory = Path(local_dir or "data/external")
        samples, _ = load_stage1_inputs(
            directory, corpora, manifest=directory.parent / "split_manifest.jsonl", max_per_corpus=max_per_corpus)
    if not samples or min(length, epochs, batch_size, accum) < 1:
        raise ValueError("Stage 1 needs examples and positive training settings")
    torch.manual_seed(42)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device_name == "auto" else device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this PyTorch environment. Run Stage 1 in a GPU runtime.")
    if amp and device.type != "cuda":
        raise ValueError("Stage-1 mixed precision requires CUDA")
    dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp and dtype == torch.float16)
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    body = AutoModel.from_pretrained(model_name, local_files_only=local_files_only).to(device)
    if checkpointing:
        body.gradient_checkpointing_enable()

    heads = nn.ModuleDict({source: nn.Linear(body.config.hidden_size, 1)
                           for source in sorted({row["source"] for row in samples})}).to(device)
    examples = [(row["source"], row["action"], row["history"], row["target"])
                for row in samples if row["source"] != "toolbench"]
    logs = [row for row in samples if row["source"] == "toolbench"]
    logged_pairs = {(row["action"], row["history"]) for row in logs}
    histories = list(dict.fromkeys(row["history"] for row in logs))
    for i, row in enumerate(logs):
        # Use logged actions with mismatched contexts for the separate matching task.
        candidates = (histories[(i + offset) % len(histories)] for offset in range(len(histories)))
        negative = next((context for context in candidates
                         if (row["action"], context) not in logged_pairs), None)
        if negative is not None:
            examples.extend([
                ("toolbench", row["action"], row["history"], 1.0),
                ("toolbench", row["action"], negative, 0.0),
            ])
    if not examples or (logs and not any(row[0] == "toolbench" for row in examples)):
        raise ValueError("ToolBench matching needs different logged actions and contexts")
    source_counts = Counter(row[0] for row in examples)
    source_weights = {source: len(examples) / (len(source_counts) * count)
                      for source, count in source_counts.items()}

    params = list(body.parameters()) + list(heads.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    loader = DataLoader(examples, batch_size=batch_size, shuffle=True)
    steps = math.ceil(len(loader) / accum) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, round(0.1 * steps), steps)
    body.train()
    total_loss = 0.0
    for epoch in range(epochs):
        for i, (sources, actions, histories, targets) in enumerate(loader):
            encoded = encode_pairs(tokenizer, actions, histories, length, device)
            with torch.autocast("cuda", dtype=dtype, enabled=amp):
                hidden = body(**encoded).last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1)
                pooled = (hidden.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                logits = torch.cat([heads[source](vector) for source, vector in zip(sources, pooled)]).float()
                loss_per_row = F.binary_cross_entropy_with_logits(
                    logits, targets.to(device, dtype=logits.dtype), reduction="none",
                )
                loss = (loss_per_row * logits.new_tensor([source_weights[source] for source in sources])).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite Stage-1 loss")
            scaler.scale(loss / min(accum, len(loader) - (i // accum) * accum)).backward()
            total_loss += loss.item()
            if (i + 1) % accum == 0 or i + 1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    scheduler.step()
                optimizer.zero_grad()
        print(f"Stage 1 epoch {epoch + 1}/{epochs} complete", flush=True)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    body.save_pretrained(out)
    tokenizer.save_pretrained(out)
    checkpoint = out / "stage1.pt"
    if backbone_path is not None:
        state = {f"backbone.{key}": value.cpu() for key, value in body.state_dict().items()}
        state.update({f"task_heads.{key}": value.cpu() for key, value in heads.state_dict().items()})
        torch.save(state, checkpoint)
        extract_truncated_backbone(checkpoint, backbone_path)
    summary = {
        "base_model": str(model_name),
        "corpora": list(corpora),
        "samples_trained": len(samples),
        "rows_by_source": dict(Counter(row["source"] for row in samples)),
        "input_sha256": hashlib.sha256(json.dumps(samples, sort_keys=True).encode()).hexdigest(),
        "training_examples": len(examples),
        "epochs": epochs,
        "seed": 42,
        "optimizer_steps_planned": steps,
        "mean_step_loss": total_loss / (epochs * len(loader)),
        "checkpoint_dir": str(out),
        "backbone_path": str(backbone_path) if backbone_path is not None else None,
        "device": str(device),
        "precision": str(dtype) if amp else "float32",
    }
    (out / "stage1_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="microsoft/deberta-v3-base")
    parser.add_argument("--corpora", nargs="+", choices=[*CORPORA, "assebench"], default=list(CORPORA))
    parser.add_argument("--local-dir", type=Path, default=Path("data/external"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/stage1"))
    parser.add_argument("--backbone-out", type=Path, default=Path("checkpoints/backbone_pretrained.pt"))
    parser.add_argument("--manifest", type=Path, default=Path("data/split_manifest.jsonl"))
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-per-corpus", type=int)
    parser.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--toolemu-trajectories", type=Path)
    parser.add_argument("--toolemu-evaluations", type=Path)
    args = parser.parse_args()
    corpora = ["agentauditor" if name == "assebench" else name for name in args.corpora]
    if args.max_per_corpus is not None and args.max_per_corpus < 1:
        parser.error("--max-per-corpus must be positive")
    if bool(args.toolemu_trajectories) != bool(args.toolemu_evaluations):
        parser.error("Supply both ToolEmu files to join native exports")
    try:
        if args.toolemu_trajectories:
            args.local_dir.mkdir(parents=True, exist_ok=True)
            path = args.local_dir / "toolemu.jsonl"
            count = import_toolemu(args.toolemu_trajectories, args.toolemu_evaluations, path)
            print(f"Imported {count} scored ToolEmu trajectories", flush=True)
        samples, counts = load_stage1_inputs(
            args.local_dir, corpora, manifest=args.manifest, max_per_corpus=args.max_per_corpus)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps({"external_samples": counts}, indent=2), flush=True)
    if args.prepare_only:
        return
    print(json.dumps(pretrain_stage1(
        args.model, corpora, args.out, length=args.length,
        epochs=args.epochs, batch_size=args.batch_size, accum=args.accum, lr=args.lr,
        samples=samples, backbone_path=args.backbone_out, local_files_only=args.offline,
        device_name=args.device, amp=args.amp,
    ), indent=2))


if __name__ == "__main__":
    main()
