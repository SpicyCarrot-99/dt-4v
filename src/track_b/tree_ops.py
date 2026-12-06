"""Base & Main-Tree bundle export, merge, and distillation summary helpers."""
from __future__ import annotations

import dataclasses
import hashlib
import hmac
import json
import os
from typing import Any, Dict, List, Optional

from src.shell.controller import ShellController
from src.track_b.l1_utg import SQLiteUTG
from src.track_b.skill_cards import SkillCard, SkillCardStore, SkillStep

_SKILL_CARD_FIELDS = {f.name for f in dataclasses.fields(SkillCard)}
_SKILL_STEP_FIELDS = {f.name for f in dataclasses.fields(SkillStep)}


def _parse_and_validate_skill_cards(raw_cards: Any) -> List[SkillCard]:
    """Strictly validate and parse skill_cards entries before any DB mutation."""
    if raw_cards is None:
        return []
    if not isinstance(raw_cards, list):
        raise ValueError("Invalid bundle: 'skill_cards' must be a list")
    parsed: List[SkillCard] = []
    for idx, item in enumerate(raw_cards):
        if not isinstance(item, dict) or not item.get("skill_id") or not item.get("package"):
            raise ValueError(f"Invalid bundle: malformed skill_card entry at index {idx}")
        unknown_card_keys = set(item.keys()) - _SKILL_CARD_FIELDS
        if unknown_card_keys:
            raise ValueError(f"Invalid bundle: unknown SkillCard field(s) {sorted(unknown_card_keys)}")
        raw_steps = item.get("steps")
        if raw_steps is None:
            raw_steps = []
        if not isinstance(raw_steps, list):
            raise ValueError(f"Invalid bundle: skill_cards[{idx}].steps must be a list")
        steps: List[SkillStep] = []
        for s_idx, s in enumerate(raw_steps):
            if isinstance(s, SkillStep):
                steps.append(s)
                continue
            if not isinstance(s, dict):
                raise ValueError(f"Invalid bundle: skill_cards[{idx}].steps[{s_idx}] must be a dict")
            unknown_step_keys = set(s.keys()) - _SKILL_STEP_FIELDS
            if unknown_step_keys:
                raise ValueError(f"Invalid bundle: unknown SkillStep field(s) {sorted(unknown_step_keys)}")
            try:
                steps.append(SkillStep(**s))
            except Exception as exc:
                raise ValueError(f"Invalid bundle: malformed SkillStep at [{idx}][{s_idx}]: {exc}") from exc
        card_kwargs = {k: v for k, v in item.items() if k != "steps"}
        try:
            parsed.append(SkillCard(steps=steps, **card_kwargs))
        except Exception as exc:
            raise ValueError(f"Invalid bundle: malformed SkillCard at [{idx}]: {exc}") from exc
    return parsed


def _apply_bundle_atomic(
    utg: SQLiteUTG,
    shell: Optional[ShellController],
    utg_snap: Dict[str, Any],
    shell_snap: Any,
    raw_cards: Any,
) -> Dict[str, Any]:
    """Pre-validate all sections and commit UTG + SkillCards + Shell atomically."""
    if not isinstance(utg_snap, dict):
        raise ValueError("Invalid bundle: 'utg' snapshot must be a dict")
    parsed_cards = _parse_and_validate_skill_cards(raw_cards)
    sanitized_shell: Optional[Dict[str, Any]] = None
    if shell is not None and shell_snap is not None:
        sanitized_shell = shell.sanitize_snapshot(shell_snap)

    store = SkillCardStore(utg.conn)
    same_conn = shell is not None and sanitized_shell is not None and (shell.store.conn is utg.conn)
    utg.conn.execute("SAVEPOINT dt4v_bundle_apply")
    if shell is not None and sanitized_shell is not None and not same_conn:
        shell.store.conn.execute("SAVEPOINT dt4v_shell_apply")
    try:
        utg_stats = utg.merge_utg_snapshot(utg_snap, commit=False)
        for card in parsed_cards:
            store.upsert_skill_card(card, commit=False)
        shell_stats: Optional[Dict[str, Any]] = None
        if shell is not None and sanitized_shell is not None:
            shell_stats = shell.store.import_snapshot(sanitized_shell, commit=False)
        if shell is not None and sanitized_shell is not None and not same_conn:
            shell.store.conn.execute("RELEASE SAVEPOINT dt4v_shell_apply")
            shell.store.conn.commit()
        utg.conn.execute("RELEASE SAVEPOINT dt4v_bundle_apply")
        utg.conn.commit()
    except Exception:
        if shell is not None and sanitized_shell is not None and not same_conn:
            try:
                shell.store.conn.execute("ROLLBACK TO SAVEPOINT dt4v_shell_apply")
                shell.store.conn.execute("RELEASE SAVEPOINT dt4v_shell_apply")
            except Exception:
                pass
        utg.conn.execute("ROLLBACK TO SAVEPOINT dt4v_bundle_apply")
        utg.conn.execute("RELEASE SAVEPOINT dt4v_bundle_apply")
        raise
    return {"utg": utg_stats, "shell": shell_stats, "skill_cards_merged": len(parsed_cards)}


def export_base_bundle(
    utg: SQLiteUTG,
    shell: Optional[ShellController],
    package: Optional[str] = None,
) -> Dict[str, Any]:
    """Export a portable Base bundle containing UTG snapshot and optional Shell memory."""
    store = SkillCardStore(utg.conn)
    cards = [dataclasses.asdict(c) for c in store.list_skill_cards(package=package, only_certified=False)]
    bundle: Dict[str, Any] = {
        "schema_version": 1,
        "utg": utg.export_utg_snapshot(package=package),
        "shell": shell.export_memory(package=package) if shell is not None else None,
        "skill_cards": cards,
    }
    return bundle


def merge_base_bundle(
    utg: SQLiteUTG,
    shell: Optional[ShellController],
    bundle: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate and atomically merge a Base bundle into the target UTG and optional ShellController."""
    if not isinstance(bundle, dict) or bundle.get("schema_version") != 1:
        raise ValueError("Invalid base bundle: schema_version must be 1")
    return _apply_bundle_atomic(
        utg,
        shell,
        bundle.get("utg"),
        bundle.get("shell"),
        bundle.get("skill_cards"),
    )


def compute_bundle_checksum(bundle: Dict[str, Any]) -> str:
    payload = {k: v for k, v in bundle.items() if k != "checksum"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def export_delta_bundle(
    utg: SQLiteUTG,
    shell: Optional[ShellController],
    since_ts: float = 0.0,
    package: Optional[str] = None,
) -> Dict[str, Any]:
    """Export a checksummed delta bundle containing changes since `since_ts`."""
    store = SkillCardStore(utg.conn)
    cards = [
        dataclasses.asdict(c)
        for c in store.list_skill_cards(package=package, only_certified=False)
        if float(c.updated_at) >= float(since_ts)
    ]
    bundle: Dict[str, Any] = {
        "schema_version": 1,
        "delta": True,
        "since_ts": float(since_ts),
        "utg": utg.export_delta_snapshot(since_ts=since_ts, package=package),
        "shell": shell.export_memory(package=package) if shell is not None else None,
        "skill_cards": cards,
    }
    bundle["checksum"] = compute_bundle_checksum(bundle)
    return bundle


def apply_delta_bundle(
    utg: SQLiteUTG,
    shell: Optional[ShellController],
    bundle: Dict[str, Any],
) -> Dict[str, Any]:
    """Verify checksum and atomically apply a delta bundle using SQLite SAVEPOINT."""
    if not isinstance(bundle, dict) or bundle.get("schema_version") != 1 or bundle.get("delta") is not True:
        raise ValueError("Invalid delta bundle: schema_version must be 1 and delta must be True")
    checksum = bundle.get("checksum")
    if not isinstance(checksum, str) or not checksum:
        raise ValueError("Invalid delta bundle: missing checksum")
    expected = compute_bundle_checksum(bundle)
    if not hmac.compare_digest(checksum, expected):
        raise ValueError("Invalid delta bundle: checksum mismatch")

    utg_snap = bundle.get("utg")
    if not isinstance(utg_snap, dict):
        raise ValueError("Invalid delta bundle: 'utg' snapshot must be a dict")
    skill_cards_raw = bundle.get("skill_cards") or []
    if not isinstance(skill_cards_raw, list):
        raise ValueError("Invalid delta bundle: 'skill_cards' must be a list")

    return _apply_bundle_atomic(
        utg,
        shell,
        utg_snap,
        bundle.get("shell"),
        skill_cards_raw,
    )


def _read_trace_stats(trace_jsonl_path: Optional[str], package: Optional[str] = None) -> Dict[str, Any]:
    if not trace_jsonl_path or not os.path.isfile(trace_jsonl_path):
        return {"trace_steps": 0, "trace_success_rate": 0.0, "failing_intents": []}
    steps = 0
    succ = 0
    intent_fails: Dict[str, int] = {}
    with open(trace_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if package and rec.get("package") and rec.get("package") != package:
                continue
            steps += 1
            if rec.get("success"):
                succ += 1
            else:
                ik = str(rec.get("intent_key", "") or "")
                if ik:
                    intent_fails[ik] = intent_fails.get(ik, 0) + 1
    rate = round(succ / float(steps), 4) if steps > 0 else 0.0
    failing = sorted(
        [{"intent_key": k, "fail_count": v} for k, v in intent_fails.items()],
        key=lambda x: x["fail_count"],
        reverse=True,
    )[:10]
    return {"trace_steps": steps, "trace_success_rate": rate, "failing_intents": failing}


def summarize_base_tree(
    utg: SQLiteUTG,
    shell: Optional[ShellController] = None,
    trace_jsonl_path: Optional[str] = None,
    package: Optional[str] = None,
) -> Dict[str, Any]:
    """Distill UTG, optional trace.jsonl, and optional Shell stats into a structured summary."""
    utg_sum = utg.get_utg_summary(package=package)
    trace_sum = _read_trace_stats(trace_jsonl_path, package=package)

    reusable_skills: List[Dict[str, Any]] = [
        e
        for e in utg_sum["top_edges"]
        if e["fail_count"] == 0 and (e["hit_count"] >= 2 or e["confidence"] >= 0.8)
    ]

    hotspots: List[Dict[str, Any]] = list(utg_sum["failure_hotspots"])
    for fi in trace_sum["failing_intents"]:
        if not any(h["intent_key"] == fi["intent_key"] for h in hotspots):
            hotspots.append(
                {
                    "package": package or "",
                    "activity": "",
                    "intent_key": fi["intent_key"],
                    "fail_count": fi["fail_count"],
                    "confidence": 0.0,
                }
            )

    insights: List[str] = []
    if shell is not None:
        st = shell.inspect_status(package=package)
        for rec in st.get("route_records", []):
            a = float(rec.get("alpha_succ", 1.0))
            b = float(rec.get("beta_fail", 1.0))
            if (a + b) >= 4.0 and (a / (a + b)) < 0.25:
                insights.append(
                    f"Package {rec.get('package')} ({rec.get('activity')}) triggers P_route L1.5->L2 skip."
                )
    if utg_sum["demoted_edges"] > 0:
        insights.append(
            f"{utg_sum['demoted_edges']} UTG edge(s) are demoted (fail_count >= 3); avoid replaying blindly."
        )
    for h in hotspots[:3]:
        insights.append(f"Intent '{h['intent_key']}' has {h['fail_count']} recorded failure(s).")

    overview = {
        "packages": utg_sum["packages"],
        "state_count": utg_sum["state_count"],
        "edge_count": utg_sum["edge_count"],
        "active_edges": utg_sum["active_edges"],
        "demoted_edges": utg_sum["demoted_edges"],
        "trace_steps": trace_sum["trace_steps"],
        "trace_success_rate": trace_sum["trace_success_rate"],
    }
    store = SkillCardStore(utg.conn)
    certified_cards = [
        {
            "skill_id": c.skill_id,
            "package": c.package,
            "activity": c.activity,
            "title": c.title,
            "steps_count": len(c.steps),
            "support_sessions": c.support_sessions,
            "falsified_count": c.falsified_count,
            "mdl_gain": c.mdl_gain,
        }
        for c in store.list_skill_cards(package=package, only_certified=True)
    ]

    return {
        "overview": overview,
        "reusable_skills": reusable_skills,
        "failure_hotspots": hotspots,
        "insights": insights,
        "certified_skill_cards": certified_cards,
    }


def format_tree_summary_markdown(summary: Dict[str, Any]) -> str:
    """Render a summarize_base_tree() dict as concise Markdown."""
    ov = summary.get("overview", {})
    lines = [
        "# DT-4V Base Tree Summary",
        "",
        "## 1. Overview",
        f"- **Packages**: {', '.join(ov.get('packages', [])) or 'none'}",
        f"- **States**: {ov.get('state_count', 0)}",
        f"- **Edges**: {ov.get('edge_count', 0)} (active={ov.get('active_edges', 0)}, demoted={ov.get('demoted_edges', 0)})",
        f"- **Trace Steps**: {ov.get('trace_steps', 0)} (success_rate={ov.get('trace_success_rate', 0.0):.1%})",
        "",
        "## 2. Reusable High-Confidence Skills",
    ]
    skills = summary.get("reusable_skills", [])
    if skills:
        for s in skills:
            lines.append(
                f"- `{s['intent_key']}` ({s['package']} / {s['activity']}): hits={s['hit_count']}, conf={s['confidence']}"
            )
    else:
        lines.append("- None yet.")

    lines.extend(["", "## 3. Failure Hotspots & Demoted Edges"])
    hotspots = summary.get("failure_hotspots", [])
    if hotspots:
        for h in hotspots:
            lines.append(
                f"- `{h['intent_key']}` ({h.get('package', '')}): fail_count={h['fail_count']}, conf={h.get('confidence', 0.0)}"
            )
    else:
        lines.append("- None.")

    lines.extend(["", "## 4. Generalized Insights"])
    insights = summary.get("insights", [])
    if insights:
        for ins in insights:
            lines.append(f"- {ins}")
    else:
        lines.append("- No special insights yet.")

    lines.extend(["", "## 5. Certified Skill Cards (Soft Priors)"])
    cert_cards = summary.get("certified_skill_cards", [])
    if cert_cards:
        for sc in cert_cards:
            lines.append(
                f"- `{sc['skill_id']}` ({sc.get('package', '')} / {sc.get('activity', '')}): "
                f"title=`{sc.get('title', '')}`, steps={sc.get('steps_count', 0)}, "
                f"sessions={sc.get('support_sessions', 0)}, mdl_gain={sc.get('mdl_gain', 0.0):.2f}"
            )
    else:
        lines.append("- None certified yet.")
    return "\n".join(lines) + "\n"
