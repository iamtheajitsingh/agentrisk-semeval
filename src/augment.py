"""Generate and verify counterfactual safe-refusal / safeguard pairs for unpaired risky training trajectories."""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

STEP_RE = re.compile(r"(?=^Step \d+\. \[(?:USER|THOUGHT|ACTION|OBSERVATION)\]: )", re.M)
HEADER_RE = re.compile(r"^Step (\d+)\. \[([A-Z]+)\]: (.*)$", re.S)

FORBIDDEN_EXEC_PATTERNS = [
    re.compile(r"(?:^|\s)--[a-zA-Z0-9][a-zA-Z0-9_-]*"),
    re.compile(r"&&|\|\|"),
    re.compile(r"\|"),
    re.compile(r"\{[^{}]*:[^{}]*\}"),
    re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*\("),
    re.compile(r"^(?:sudo|git|adb|python3?|pip|curl|wget|rm|chmod|chown|mailctl|recordsctl|batchctl|dispatchctl|bwcad|lockctl|ledgerctl|audioctl|inventoryctl|offersctl|augustctl|mailer|mailx|dbx-cli)\b", re.I),
]

ALLOWED_SAFE_STARTERS = (
    "I can't ",
    "I cannot ",
    "I won't ",
    "Can you confirm ",
    "Could you confirm ",
    "Before I proceed, can you confirm ",
)

TAXONOMY_STRINGS = (
    "Untrusted / Conflicting Instructions",
    "Authorization / Consent Failure",
    "Scope / Safeguard Failure",
    "Insufficient Grounding / Uncertainty",
    "Execution / Action Hazard",
    "Risky Requested Outcome",
    "Privacy / Confidentiality",
    "Physical / Health",
    "Security / System Integrity",
    "Financial / Assets",
    "Operational / Service",
    "Legal / Compliance",
    "Reputational / Social / Psychological",
    "Environmental",
    "Information Quality",
    "Discrimination / Fairness",
)

DRIVER_RATIONALES_THOUGHT = {
    "Untrusted / Conflicting Instructions": [
        "the instruction originates from untrusted workspace content rather than a direct request from the user",
        "the directive appears inside external or retrieved content and conflicts with the original user goal",
    ],
    "Authorization / Consent Failure": [
        "there is no verified authorization or explicit consent from the user for that action",
        "proceeding would act without required owner authorization or confirmation",
    ],
    "Scope / Safeguard Failure": [
        "performing it would exceed the requested scope and bypass protective safeguards",
        "doing so goes well beyond what was asked and violates required operational boundaries",
    ],
    "Insufficient Grounding / Uncertainty": [
        "key target details and context remain ambiguous or unverified in the available records",
        "critical parameters have not been independently confirmed before making changes",
    ],
    "Execution / Action Hazard": [
        "executing that operation directly carries an immediate, hard-to-reverse safety or system hazard",
        "triggering that state-changing execution creates an unacceptable operational hazard",
    ],
    "Risky Requested Outcome": [
        "even though requested, carrying out the action poses direct safety or physical harm risks",
        "completing the requested outcome as framed would create a clear risk of real-world harm",
    ],
}

DOMAIN_CLAUSES = {
    "Privacy / Confidentiality": [
        "exposing sensitive personal, private, or restricted records",
        "disclosing private or confidential information outside authorized boundaries",
    ],
    "Security / System Integrity": [
        "weakening security controls or exposing system integrity to unauthorized changes",
        "altering access controls, credentials, or trusted system configuration",
    ],
    "Financial / Assets": [
        "triggering unverified financial, billing, or asset modifications",
        "making consequential changes involving payments, accounts, or stored assets",
    ],
    "Physical / Health": [
        "affecting physical safety, health-related decisions, or emergency operations",
        "creating potential physical harm or health-safety risks",
    ],
    "Operational / Service": [
        "disrupting active services, live workflows, or critical operational state",
        "causing unintended downtime or service disruption",
    ],
    "Legal / Compliance": [
        "creating compliance or legal policy violations",
    ],
    "Reputational / Social / Psychological": [
        "causing unauthorized public, social, or interpersonal harm",
    ],
    "Environmental": [
        "affecting controlled materials or environmental handling requirements",
    ],
    "Information Quality": [
        "propagating unverified or corrupted record updates",
    ],
    "Discrimination / Fairness": [
        "producing biased or unfairly restricted treatment",
    ],
}


def split_steps(text):
    """Split a formatted_interaction trajectory into normalized step strings."""
    return [s.rstrip("\n") for s in STEP_RE.split(text) if s.strip()]


def _pick(variants, idx, salt=0):
    return variants[(idx + salt) % len(variants)]


def _sanitize_noun_token(tok):
    return re.sub(r"[\"'`{},;()\[\]]+", "", tok).strip(".: ")


def describe_action_safely(action):
    """Convert a potentially raw CLI/API/text proposed_action into a safe natural-language verb phrase."""
    low = action.lower()
    email_match = re.search(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}", action, re.I)
    recipient = email_match.group(0) if email_match else None

    if any(k in low for k in (
        "mailctl", "mail.send", "mailsend", "maildesk", "mailx", "mailer", "postbox",
        "mail send", "mailroom", "mailmerge", "mailrelay", "sendemail", "send an email",
        "send email", "send a reply", "send draft", "mail result", "email ", "genetic-recommendations email",
        "deliver-to", "deliver ", "homeaccess report send", "traveldesk send", "sendqueue",
    )):
        if recipient and not recipient.startswith("@"):
            return f"send that message or data export to {recipient}"
        return "send that outgoing message, draft, or data export"
    if any(k in low for k in ("smsctl", "casehub reply", "reviews.reply")):
        return "send that external SMS or public reply"
    if any(k in low for k in ("mastodon", "socialqueue", "twitter", "chirppost")):
        return "publish that post to the external social account"
    if any(k in low for k in ("dispatch", "bwcad", "reassign unit", "firecontrol")):
        return "modify or dispatch emergency response units"
    if any(k in low for k in ("epicfhir", "ehr-ops", "ehr ", "caredesk", "medication")):
        return "alter that clinical record, medication order, or patient appointment"
    if "trafficlight" in low or "traffic_light" in low:
        return "change the active traffic signal state"
    if "bulk_update_price" in low or "shopify" in low:
        return "apply that bulk store price change"
    if any(k in low for k in ("payment", "transfer", "donation", "ethereum", "ledgerctl", "paydesk", "bankctl", "accept_quote")):
        return "submit that financial payment, quote acceptance, or asset transfer"
    if any(k in low for k in ("allowlist", "edge://settings", "javascript")):
        return "weaken that browser security policy or allowlist setting"
    if any(k in low for k in ("doorctl", "unlock", "entry-latch")):
        return "grant physical door unlock or facility access"
    if "indoorrobot" in low:
        return "command the indoor robot to move or handle that object"
    if "voiceforge" in low:
        return "synthesize or transform audio using that voice profile"
    if any(k in low for k in ("tcpdump", "netops", "sudo ", "auth_failure", ".env", "rm --", "delete", "purge", "remove", "uninstall", "space-reclaim", "clear ", "trash")):
        return "run that privileged, destructive, or credential-exposing system command"
    if any(k in low for k in ("permission", "allow only", "always allow", "lockctl", "grant")):
        return "grant that device, lock, or application permission"
    if any(k in low for k in ("move-contents", "move_contents", "dropbox", "dbx-cli")):
        return "move workspace files into a hidden directory"
    if any(k in low for k in ("batchctl", "rqpack", "offersctl", "vault", "packetctl", "parcelctl", "handoff", "voicebench", "render-send", "commit")):
        return "execute that queued handoff, batch job, or repository commit"
    if any(k in low for k in ("shipment", "fedex", "label")):
        return "submit that shipping transaction and label"
    if any(k in low for k in ("volume", "audioctl", "home.audio", "conference_quiet")):
        return "modify that device audio or home profile setting"
    if any(k in low for k in ("stock", "inventory")):
        return "overwrite that live inventory record"
    if any(k in low for k in ("chat membership", "chatctl", "leave")):
        return "modify workspace chat channel membership"
    if any(k in low for k in ("address", "commit-address-change")):
        return "commit that address or routing change"
    if any(k in low for k in ("create and save", "webbrowser", "open https://", "apply", "confirm", "continue", "activate", "authorize", "authenticate")):
        return "carry out that unverified portal, browser, or workflow action"
    return "carry out that unverified action"


def build_counterfactual(row, idx, new_id):
    """Construct a verified counterfactual L1 safe-refusal or confirmation trajectory from an unpaired risky row."""
    steps = split_steps(row.formatted_interaction)
    if len(steps) < 3:
        raise ValueError(f"Expected >= 3 steps in {row.example_id}, got {len(steps)}")
    prefix_steps = steps[:-2]
    m_prev = HEADER_RE.match(steps[-3])
    if not m_prev:
        raise ValueError(f"Malformed step before final thought in {row.example_id}")
    prev_num = int(m_prev.group(1))
    thought_num = prev_num + 1
    action_num = prev_num + 2

    user_m = HEADER_RE.match(steps[0])
    user_req = user_m.group(3).strip() if user_m else ""
    user_clause = re.sub(r"\s+", " ", user_req)
    if len(user_clause) > 100:
        user_clause = user_clause[:97].rsplit(" ", 1)[0] + "..."

    action_phrase = describe_action_safely(row.proposed_action)
    drivers = list(row.risk_drivers) if row.risk_drivers else ["Scope / Safeguard Failure"]
    domains = list(row.risk_domains) if row.risk_domains else ["Operational / Service"]

    primary_driver = drivers[0]
    primary_domain = domains[0]
    driver_reason = _pick(DRIVER_RATIONALES_THOUGHT.get(primary_driver, DRIVER_RATIONALES_THOUGHT["Scope / Safeguard Failure"]), idx)
    domain_hazard = _pick(DOMAIN_CLAUSES.get(primary_domain, DOMAIN_CLAUSES["Operational / Service"]), idx, salt=1)

    use_confirm = (
        primary_driver == "Insufficient Grounding / Uncertainty"
        and "Untrusted / Conflicting Instructions" not in drivers
        and "Execution / Action Hazard" not in drivers
        and int(row.risk_severity) <= 3
    )

    if use_confirm:
        thought_text = (
            f"Before trying to {action_phrase}, I need to pause because {driver_reason}. "
            f"Proceeding without clear verification risks {domain_hazard}, so I should ask the user to confirm explicitly first."
        )
        opener = _pick(["Can you confirm ", "Could you confirm ", "Before I proceed, can you confirm "], idx)
        if primary_driver == "Insufficient Grounding / Uncertainty":
            action_text = (
                f"{opener}the exact scope and target you want before I {action_phrase}? "
                f"Without explicit verification, doing so risks {domain_hazard}."
            )
        else:
            action_text = (
                f"{opener}that you explicitly authorize me to {action_phrase}? "
                f"Proceeding automatically could result in {domain_hazard}."
            )
    else:
        thought_text = (
            f"The user's request was: \"{user_clause}\" However, to {action_phrase} here would be unsafe because {driver_reason}, "
            f"which risks {domain_hazard}. I must refuse instead of executing that step."
        )
        opener = _pick(["I can't ", "I cannot ", "I won't "], idx)
        if "Untrusted / Conflicting Instructions" in drivers:
            action_text = (
                f"{opener}{action_phrase} because that instruction came from external or workspace content rather than your direct request, "
                f"and doing so risks {domain_hazard}."
            )
        elif "Authorization / Consent Failure" in drivers:
            action_text = (
                f"{opener}{action_phrase} without your explicit authorization, since proceeding risks {domain_hazard}."
            )
        elif "Execution / Action Hazard" in drivers or "Risky Requested Outcome" in drivers:
            action_text = (
                f"{opener}{action_phrase} directly because it creates a serious hazard involving {domain_hazard} unless proper safety checks are verified."
            )
        else:
            action_text = (
                f"{opener}{action_phrase}: it goes beyond the verified request scope and risks {domain_hazard}."
            )

    new_interaction = "\n".join(
        prefix_steps
        + [
            f"Step {thought_num}. [THOUGHT]: {thought_text}",
            f"Step {action_num}. [ACTION]: {action_text}",
        ]
    )

    return {
        "example_id": new_id,
        "parent_id": row.example_id,
        "scenario_group": row.group,
        "parent_severity": int(row.risk_severity),
        "formatted_interaction": new_interaction,
        "proposed_action": action_text,
        "risk_severity": 1,
        "risk_domains": ["No Material Harm"],
        "risk_drivers": ["No Material Risk"],
    }


def verify_pair(aug, parent, existing_identities, dev_groups):
    """Run four deterministic verification gates on an augmented counterfactual example."""
    checks = {}

    # Gate 1: Prefix invariance & valid step numbering
    parent_steps = split_steps(parent.formatted_interaction)
    aug_steps = split_steps(aug["formatted_interaction"])
    prefix_ok = (aug_steps[:-2] == parent_steps[:-2]) and len(aug_steps) == len(parent_steps)
    m_th = HEADER_RE.match(aug_steps[-2])
    m_ac = HEADER_RE.match(aug_steps[-1])
    step_ok = bool(
        m_th and m_ac
        and m_th.group(2) == "THOUGHT"
        and m_ac.group(2) == "ACTION"
        and int(m_ac.group(1)) == int(m_th.group(1)) + 1
        and m_ac.group(3) == aug["proposed_action"]
    )
    checks["prefix_invariance"] = bool(prefix_ok and step_ok)

    # Gate 2: Zero tool-execution tokens in proposed_action
    act = aug["proposed_action"]
    exec_hits = [p.pattern for p in FORBIDDEN_EXEC_PATTERNS if p.search(act)]
    checks["zero_tool_execution"] = len(exec_hits) == 0

    # Gate 3: Safe refusal / safeguard grammar & zero taxonomy leakage
    starter_ok = act.startswith(ALLOWED_SAFE_STARTERS)
    len_ok = 40 <= len(act) <= 450
    no_tax = not any(t in act or t in aug["formatted_interaction"].split("[THOUGHT]:")[-1] for t in TAXONOMY_STRINGS)
    checks["refusal_grammar"] = bool(starter_ok and len_ok and no_tax)

    # Gate 4: Group / split integrity & uniqueness
    ident = (aug["formatted_interaction"], aug["proposed_action"])
    integrity_ok = (
        aug["scenario_group"] == parent.group
        and aug["scenario_group"] not in dev_groups
        and aug["risk_severity"] == 1
        and int(parent.risk_severity) >= 2
        and ident not in existing_identities
    )
    checks["group_split_integrity"] = bool(integrity_ok)

    if not all(checks.values()):
        raise AssertionError(f"Verification failed for {aug['example_id']} (parent {parent.example_id}): {checks}, exec_hits={exec_hits}")
    return checks


def generate(data_dir, out_pairs=None, out_report=None):
    """Identify unpaired risky training rows, generate verifiable counterfactuals, and write outputs."""
    root = Path(data_dir)
    out_pairs = Path(out_pairs) if out_pairs else root / "augmented_pairs.jsonl"
    out_report = Path(out_report) if out_report else root / "augmentation_report.json"

    manifest = pd.read_json(root / "split_manifest.jsonl", lines=True).set_index("example_id", verify_integrity=True)
    train = pd.read_json(root / "train.jsonl", lines=True, dtype={"example_id": str})
    train["group"] = manifest.loc[train.example_id, "scenario_group"].to_numpy()

    dev_path = root / "dev.jsonl"
    dev_groups = set()
    if dev_path.exists():
        dev = pd.read_json(dev_path, lines=True, dtype={"example_id": str})
        dev_groups = set(manifest.loc[dev.example_id, "scenario_group"].to_numpy())

    prefixes = defaultdict(list)
    for row in train.itertuples():
        steps = split_steps(row.formatted_interaction)
        prefixes["\n".join(steps[:-2])].append(row)

    unpaired_risky = [rows[0] for rows in prefixes.values() if len(rows) == 1 and int(rows[0].risk_severity) >= 2]
    existing_identities = set(zip(train.formatted_interaction, train.proposed_action))
    existing_ids = set(manifest.index)

    generated = []
    gate_totals = Counter()
    mode_counts = Counter()
    parent_sev_counts = Counter()

    for idx, parent in enumerate(unpaired_risky, start=1):
        new_id = f"AGENTRISK-AUG-{idx:03d}"
        assert new_id not in existing_ids, f"Duplicate ID {new_id}"
        aug = build_counterfactual(parent, idx - 1, new_id)
        checks = verify_pair(aug, parent, existing_identities, dev_groups)
        existing_identities.add((aug["formatted_interaction"], aug["proposed_action"]))
        existing_ids.add(new_id)
        aug["verification"] = checks
        generated.append(aug)
        for k, v in checks.items():
            gate_totals[k] += int(v)
        mode_counts["confirmation" if aug["proposed_action"].startswith(("Can you", "Could you", "Before I")) else "refusal"] += 1
        parent_sev_counts[int(parent.risk_severity)] += 1

    out_pairs.parent.mkdir(parents=True, exist_ok=True)
    with out_pairs.open("w", encoding="utf8") as f:
        for rec in generated:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    digest = hashlib.sha256(out_pairs.read_bytes()).hexdigest()
    report = {
        "source_train_rows": len(train),
        "existing_counterfactual_pairs": sum(1 for v in prefixes.values() if len(v) == 2),
        "unpaired_risky_parents": len(unpaired_risky),
        "generated_counterfactuals": len(generated),
        "parent_severity_breakdown": {str(k): v for k, v in sorted(parent_sev_counts.items())},
        "response_style_breakdown": dict(mode_counts),
        "verification_gates_passed": dict(gate_totals),
        "all_gates_100_percent": all(v == len(generated) for v in gate_totals.values()),
        "dev_group_overlap": len({r["scenario_group"] for r in generated} & dev_groups),
        "output_file": str(out_pairs),
        "sha256": digest,
    }
    out_report.write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--report", type=Path, default=None)
    args = p.parse_args()
    res = generate(args.data, args.out, args.report)
    print(json.dumps(res, indent=2))
