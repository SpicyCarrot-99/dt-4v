"""Base & Main-Tree bundle export, merge, and distillation summary helpers."""
from __future__ import annotations

import dataclasses
import json
import os
from typing import Any, Dict, List, Optional

from src.shell.controller import ShellController
from src.track_b.l1_utg import SQLiteUTG
from src.track_b.skill_cards import SkillCard, SkillCardStore, SkillStep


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
    """Validate and merge a Base bundle into the target UTG and optional ShellController."""
    if not isinstance(bundle, dict) or bundle.get("schema_version") != 1:
        raise ValueError("Invalid base bundle: schema_version must be 1")
    utg_snap = bundle.get("utg")
    if not isinstance(utg_snap, dict):
        raise ValueError("Invalid base bundle: 'utg' snapshot must be a dict")

    utg_stats = utg.merge_utg_snapshot(utg_snap)
    shell_stats: Optional[Dict[str, Any]] = None
    shell_snap = bundle.get("shell")
    if shell is not None and shell_snap is not None:
        shell_stats = shell.import_memory(shell_snap)

    skill_cards_merged = 0
    raw_cards = bundle.get("skill_cards")
    if isinstance(raw_cards, list) and raw_cards:
        store = SkillCardStore(utg.conn)
        for item in raw_cards:
            if not isinstance(item, dict) or not item.get("skill_id"):
                continue
            steps = [
                SkillStep(**s) if isinstance(s, dict) else s
                for s in (item.get("steps") or [])
            ]
            card_kwargs = {k: v for k, v in item.items() if k != "steps"}
            store.upsert_skill_card(SkillCard(steps=steps, **card_kwargs))
            skill_cards_merged += 1

    return {"utg": utg_stats, "shell": shell_stats, "skill_cards_merged": skill_cards_merged}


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
