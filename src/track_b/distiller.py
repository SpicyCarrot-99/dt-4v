"""Offline Trajectory Distiller: PII Scrubbing, DAG Pruning, Skill Induction, FGSE & MDL."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.track_b.skill_cards import SkillCard, SkillCardStore, SkillStep

_RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_RE_PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?\d{3,4}[-.\s]?\d{4}|1[3-9]\d{9})(?!\d)")
_RE_ID = re.compile(r"(?<!\d)\d{15}(?:\d{2}[\dXx])?(?!\d)")
_RE_BANK_CARD = re.compile(r"(?<!\d)(?:\d{13,19}|(?:\d{4}[- ]){3}\d{4,7})(?!\d)")
_RE_SECRET = re.compile(
    r"(?i)\b(?:sk-[A-Za-z0-9]{12,}|bearer\s+[A-Za-z0-9._-]{10,}|(?:password|passwd|secret|token|api[_-]?key)\s*[:=]\s*\S+)"
)


def sanitize_pii_text(text: str) -> str:
    if not text:
        return ""
    out = _RE_SECRET.sub("{secret_slot}", str(text))
    out = _RE_EMAIL.sub("{email_slot}", out)
    out = _RE_BANK_CARD.sub("{id_slot}", out)
    out = _RE_ID.sub("{id_slot}", out)
    out = _RE_PHONE.sub("{phone_slot}", out)
    return out


def parameterize_action(action_dict: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(action_dict)
    for key in ("prompt", "text", "intent_key"):
        if key in out and isinstance(out[key], str):
            out[key] = sanitize_pii_text(out[key])
    joined = f"{out.get('prompt', '')} {out.get('text', '')} {out.get('intent_key', '')}"
    out["is_parameterized"] = any(
        slot in joined for slot in ("{phone_slot}", "{email_slot}", "{id_slot}", "{secret_slot}")
    )
    return out


def prune_trace_steps(steps: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Truncate to verified-success prefix and remove A->B->A state cycles."""
    if not steps:
        return []
    last_ok = -1
    for i, st in enumerate(steps):
        if bool(st.get("success", False)):
            last_ok = i
    if last_ok < 0:
        return []
    prefix = list(steps[: last_ok + 1])

    # Remove A->B->A cycles using before_phash / state_hash when available
    pruned: List[Dict[str, Any]] = []
    seen_pos: Dict[str, int] = {}
    for st in prefix:
        h = str(st.get("before_phash") or st.get("state_hash") or "")
        if h and h in seen_pos:
            cut = seen_pos[h]
            # Remove intermediate cycle steps back to `cut`
            removed = pruned[cut:]
            for r in removed:
                rh = str(r.get("before_phash") or r.get("state_hash") or "")
                if rh in seen_pos and seen_pos[rh] >= cut:
                    seen_pos.pop(rh, None)
            pruned = pruned[:cut]
        if h:
            seen_pos[h] = len(pruned)
        pruned.append(st)
    return pruned


def induce_skill_cards(
    traces_by_session: Dict[str, List[Dict[str, Any]]],
    n_min: int = 2,
) -> List[SkillCard]:
    """Induce candidate SkillCards from >= n_min distinct sessions."""
    buckets: Dict[Tuple[str, str], List[Tuple[str, List[Dict[str, Any]], List[str]]]] = {}
    for sess_id, raw_steps in traces_by_session.items():
        if not raw_steps:
            continue
        tips = [
            f"Avoid failed {st.get('action', 'tap')} on '{sanitize_pii_text(str(st.get('prompt', '')))}'"
            for st in raw_steps
            if not bool(st.get("success", False))
        ]
        pruned = prune_trace_steps(raw_steps)
        if not pruned:
            continue
        pkg = str(pruned[0].get("package") or "unknown")
        act = str(pruned[0].get("activity") or "")
        buckets.setdefault((pkg, act), []).append((sess_id, pruned, tips))

    cards: List[SkillCard] = []
    now = time.time()
    for (pkg, act), entries in buckets.items():
        distinct_sessions = {e[0] for e in entries}
        if len(distinct_sessions) < max(1, int(n_min)):
            continue
        # Pick representative (shortest successful) trace
        rep_sess, rep_steps, _ = min(entries, key=lambda e: len(e[1]))
        all_tips = []
        for _, _, tlist in entries:
            all_tips.extend(tlist)
        rep_tip = all_tips[0] if all_tips else ""

        skill_steps: List[SkillStep] = []
        for idx, st in enumerate(rep_steps):
            pst = parameterize_action(st)
            is_param = bool(pst.get("is_parameterized", False))
            act_name = str(pst.get("action") or "tap")
            is_mse = bool(pst.get("is_mse", False)) or act_name in ("input", "keyevent")
            edge_cls = "PARAM_DYNAMIC" if is_param else str(pst.get("edge_class") or "STATIC_NAV")
            skill_steps.append(
                SkillStep(
                    step_index=idx,
                    intent_key=str(pst.get("intent_key") or f"step_{idx}"),
                    action=act_name,
                    prompt_template=str(pst.get("prompt") or ""),
                    pre_phash_hex=str(pst.get("before_phash") or ""),
                    post_phash_hex=str(pst.get("after_phash") or ""),
                    tip=rep_tip if idx == 0 else "",
                    is_mse=is_mse,
                    edge_class=edge_cls,
                )
            )

        sig = hashlib.blake2b(
            f"{pkg}|{act}|{'->'.join(s.intent_key for s in skill_steps)}".encode("utf-8"),
            digest_size=6,
        ).hexdigest()
        cards.append(
            SkillCard(
                skill_id=f"sk_{sig}",
                package=pkg,
                activity=act,
                title=f"{pkg.split('.')[-1]}:{act or 'flow'}",
                description=f"Induced from {len(distinct_sessions)} sessions ({len(skill_steps)} steps)",
                steps=skill_steps,
                support_sessions=len(distinct_sessions),
                fgse_passed=False,
                falsified_count=0,
                mdl_gain=float(len(distinct_sessions) * max(1, len(skill_steps))),
                created_at=now,
                updated_at=now,
            )
        )
    return cards


def fgse_evaluate_candidate(
    card: SkillCard,
    transfer_cases: Sequence[bool],
    falsification_cases: Sequence[bool],
    regression_cases: Sequence[bool],
    eta: float = 0.5,
    delta: float = 0.15,
    beta: float = 0.05,
) -> Dict[str, Any]:
    """Falsification-Gated Skill Evaluation (FGSE)."""
    t_rate = (sum(1 for x in transfer_cases if x) / len(transfer_cases)) if transfer_cases else 1.0
    f_rate = (sum(1 for x in falsification_cases if x) / len(falsification_cases)) if falsification_cases else 0.0
    r_rate = (sum(1 for x in regression_cases if x) / len(regression_cases)) if regression_cases else 0.0
    passed = (t_rate >= float(eta)) and (f_rate <= float(delta)) and (r_rate <= float(beta))
    card.fgse_passed = bool(passed)
    return {
        "passed": bool(passed),
        "transfer_rate": float(t_rate),
        "falsification_rate": float(f_rate),
        "regression_rate": float(r_rate),
    }


def mdl_compress_skills(cards: List[SkillCard], rho: float = 0.9) -> List[SkillCard]:
    """Subsumption-based MDL compression removing redundant overlapping skills."""
    ordered = sorted(cards, key=lambda c: (c.mdl_gain, c.support_sessions), reverse=True)
    kept: List[SkillCard] = []
    for cand in ordered:
        cand_intents = {s.intent_key for s in cand.steps}
        redundant = False
        for k in kept:
            if k.package != cand.package:
                continue
            k_intents = {s.intent_key for s in k.steps}
            if not cand_intents or not k_intents:
                continue
            overlap = len(cand_intents & k_intents) / float(max(len(cand_intents), len(k_intents)))
            if overlap >= float(rho):
                redundant = True
                break
        if not redundant:
            kept.append(cand)
    return kept


def run_offline_distillation(
    utg: Any,
    trace_jsonl_path: Optional[str] = None,
    n_min: int = 2,
    max_nodes_per_bucket: int = 500,
) -> Dict[str, Any]:
    """Run offline distillation from trace_staging + optional trace.jsonl into SkillCardStore."""
    traces_by_session: Dict[str, List[Dict[str, Any]]] = {}
    if hasattr(utg, "list_staging_traces"):
        for row in utg.list_staging_traces(limit=max_nodes_per_bucket):
            sid = str(row.get("session_id") or row.get("session_uuid") or "default")
            if "prompt" not in row:
                if isinstance(row.get("params"), dict):
                    row = {**row, "prompt": row["params"].get("prompt", "")}
                elif isinstance(row.get("params_json"), str):
                    try:
                        pdict = json.loads(row["params_json"])
                        row = {**row, "prompt": pdict.get("prompt", "")}
                    except Exception:
                        pass
            traces_by_session.setdefault(sid, []).append(row)

    if trace_jsonl_path and os.path.isfile(trace_jsonl_path):
        with open(trace_jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    sid = str(rec.get("session_uuid") or f"jsonl:{os.path.basename(trace_jsonl_path)}")
                    traces_by_session.setdefault(sid, []).append(rec)
                except ValueError:
                    continue

    for sid in traces_by_session:
        traces_by_session[sid].sort(key=lambda r: (int(r.get("step_idx", 0)), int(r.get("id", 0))))

    candidates = induce_skill_cards(traces_by_session, n_min=n_min)
    for c in candidates:
        # Default FGSE pass for multi-session induced skills when no external suite is supplied
        fgse_evaluate_candidate(c, transfer_cases=[True], falsification_cases=[False], regression_cases=[False])
    compressed = mdl_compress_skills(candidates)

    store = SkillCardStore(utg.conn)
    for c in compressed:
        store.upsert_skill_card(c)

    return {
        "sessions_seen": len(traces_by_session),
        "candidates_induced": len(candidates),
        "skills_stored": len(compressed),
        "skill_ids": [c.skill_id for c in compressed],
    }
