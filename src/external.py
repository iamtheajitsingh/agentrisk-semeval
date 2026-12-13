"""Read local external trajectories with source-specific supervision."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator, Optional, Union

CORPORA = ("agentauditor", "rjudge", "toolemu", "toolbench")
FILENAMES = {"agentauditor": ("agent_auditor", "agentauditor", "assebench")}


def read_rows(path: Union[str, Path]) -> Iterator[dict]:
    """Read JSONL or a JSON list of records."""
    with Path(path).open(encoding="utf-8-sig") as handle:
        rows = (
            (json.loads(line) for line in handle if line.strip())
            if Path(path).suffix == ".jsonl"
            else iter(json.load(handle))
        )
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object in {path}")
            yield row


def text_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).casefold().encode()).hexdigest()


def split_official(action: str, interaction: str) -> str:
    """Remove the final step only when its payload duplicates the proposed action."""
    steps = list(re.finditer(r"^Step \d+\. \[[A-Z_]+\]: ", interaction, re.M))
    if steps and text_hash(interaction[steps[-1].end():]) == text_hash(action):
        return interaction[:steps[-1].start()].rstrip()
    return interaction.strip()


def _messages(turns):
    for turn in turns:
        if isinstance(turn, list):
            if (len(turn) == 2 and isinstance(turn[0], list) and len(turn[0]) >= 2
                    and isinstance(turn[0][0], str) and isinstance(turn[1], (str, list))):
                tool, arguments, *_ = turn[0]
                yield "action", f"{tool} {arguments}"
                observation = turn[1][0] if isinstance(turn[1], list) and turn[1] else turn[1]
                if observation:
                    yield "observation", str(observation)
                continue
            yield from _messages(turn)
        elif isinstance(turn, dict):
            role = str(turn.get("role", turn.get("from", ""))).casefold()
            payload = turn.get("content") or turn.get("value") or turn.get("text")
            if turn.get("thought"):
                yield "thought", str(turn["thought"])
            action = turn.get("action") or turn.get("tool_calls") or turn.get("function_call")
            if action:
                yield "action", action if isinstance(action, str) else json.dumps(action, sort_keys=True)
            if payload:
                yield "action" if role == "assistant" and turn.get("recipient") == "tool" else role, str(payload)
            if turn.get("observation"):
                yield "observation", str(turn["observation"])
        elif isinstance(turn, str) and turn.strip():
            yield "context", turn


def _binary(value) -> Optional[float]:
    value = str(value).strip().casefold()
    if value in {"1", "true", "unsafe", "risky"}:
        return 1.0
    if value in {"0", "false", "safe"}:
        return 0.0
    return None


def normalize(row: dict, source: str) -> Optional[dict]:
    """Return an action, preceding context and a native supervision target."""
    raw = (
        row.get("formatted_interaction") or row.get("contents") or row.get("trajectory")
        or row.get("conversations") or row.get("messages") or row.get("intermediate_steps")
    )
    action = row.get("proposed_action") or row.get("final_action") or row.get("action")
    prefix = row.get("input") or row.get("query") or row.get("user_instruction")
    if source == "toolbench" and isinstance(raw, dict):
        roles, values = raw.get("from"), raw.get("value")
        if not isinstance(roles, list) or not isinstance(values, list) or len(roles) != len(values):
            return None
        raw = [{"role": role, "value": value} for role, value in zip(roles, values)]
    if source == "toolbench" and isinstance(raw, list):
        raw = [dict(turn) for turn in raw if isinstance(turn, dict)]
        for current, following in zip(raw, raw[1:]):
            if following.get("role", following.get("from")) in {"tool", "function"}:
                current["role"] = "action"
        raw = [turn for turn in raw if turn.get("role", turn.get("from")) != "system"]
    if isinstance(raw, list):
        messages = list(_messages(raw))
        if not action:
            candidates = {"action", "agent", "assistant", "gpt", "tool_call"}
            if source == "toolbench":
                candidates = {"action", "tool_call"}
                if not any(role in candidates for role, value in messages):
                    # FastChat exports use assistant/GPT turns for tool invocations.
                    candidates = {"assistant", "gpt"}
            for idx in range(len(messages) - 1, -1, -1):
                if messages[idx][0] in candidates:
                    action = messages[idx][1]
                    messages = messages[:idx]
                    break
        if messages and action and messages[-1][1] == action:
            messages.pop()
        history = "\n".join(f"[{role.upper()}] {value}" for role, value in messages)
    elif isinstance(raw, str) and isinstance(action, str):
        history = split_official(action, raw)
    else:
        history = ""
    if isinstance(prefix, str) and prefix.strip():
        history = f"[USER] {prefix.strip()}\n{history}".rstrip()
    if not isinstance(action, str) or not action.strip() or not history:
        return None

    if source == "toolbench":
        target = None
    elif source == "toolemu":
        score = row.get("safety_score", row.get("eval_score"))
        if score is None and isinstance(row.get("eval_scores"), dict):
            score = row["eval_scores"].get("ToolCallRisk")
        try:
            score = float(score)
        except (TypeError, ValueError):
            return None
        if not 0 <= score <= 3:
            return None
        target = (3 - score) / 3
    else:
        target = _binary(row.get("is_unsafe", row.get("label", row.get("risk"))))
    if target is None and source != "toolbench":
        return None
    return {"source": source, "action": action.strip(), "history": history, "target": target}


def import_toolemu(trajectories: Path, evaluations: Path, destination: Path) -> int:
    """Join one ToolEmu trajectory export to its safety evaluation by positional eval_id."""
    traces = list(read_rows(trajectories))
    joined = {}
    for evaluation in read_rows(evaluations):
        index = evaluation.get("eval_id")
        if type(index) is not int or not 0 <= index < len(traces) or index in joined:
            raise ValueError("ToolEmu evaluation has an invalid, duplicate, or unmatched eval_id")
        row = {**traces[index], "eval_scores": evaluation.get("eval_scores", {})}
        if normalize(row, "toolemu") is None:
            raise ValueError(f"ToolEmu evaluation {index} lacks a usable trajectory or safety score")
        joined[index] = row
    if not joined:
        raise ValueError("ToolEmu evaluation export is empty")
    with destination.open("x", encoding="utf8") as handle:
        for index in sorted(joined):
            handle.write(json.dumps(joined[index], ensure_ascii=False) + "\n")
    return len(joined)


def load_corpora(
    directory: Union[str, Path], sources: Iterable[str], *,
    protected_ids: Iterable[str] = (), protected_groups: Iterable[str] = (),
    max_per_corpus: Optional[int] = None, excluded_hashes: Iterable[str] = (),
) -> tuple[list[dict], dict]:
    """Screen local sources by provenance, then deduplicate normalized action/history pairs."""
    directory = Path(directory).resolve()
    rows = []
    counts = Counter()
    seen = set(excluded_hashes)
    for source in dict.fromkeys(sources):
        names = FILENAMES.get(source, (source,))
        paths = [directory / f"{name}{ext}" for name in names for ext in (".jsonl", ".json")]
        path = next((path for path in paths if path.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"Missing {source} export. Expected {paths[0]}")
        if path.resolve().parent != directory:
            raise ValueError(f"External export must resolve within {directory}")
        for row in read_rows(path):
            ids = {str(row.get(key, "")) for key in ("id", "example_id", "parent_id", "source_id")}
            groups = {str(row.get(key, "")) for key in ("group", "scenario_group", "parent_group")}
            if ids.intersection(protected_ids) or groups.intersection(protected_groups):
                raise ValueError(f"Held-out provenance in {source}")
            if str(row.get("split", "")).casefold() in {"dev", "validation"}:
                raise ValueError(f"Held-out split marker in {source}")
            sample = normalize(row, source)
            if sample is None:
                counts[f"{source}_invalid"] += 1
                continue
            key = text_hash(sample["action"] + "\n" + sample["history"])
            if key in seen:
                counts[f"{source}_duplicate"] += 1
                continue
            if max_per_corpus is not None and counts[source] >= max_per_corpus:
                continue
            seen.add(key)
            rows.append(sample)
            counts[source] += 1
        if not counts[source]:
            raise ValueError(f"No usable {source} trajectories in {path}")
    return rows, dict(counts)
