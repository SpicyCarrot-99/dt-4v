"""Offline Trajectory Distiller: PII Scrubbing, DAG Pruning, Skill Induction, FGSE & MDL."""
from __future__ import annotations

import hashlib
import json
import math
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


def _compute_intent_cluster(pruned_steps: Sequence[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for st in pruned_steps[:3]:
        pst = parameterize_action(st)
        act = str(pst.get("action") or "tap").lower().strip()
        raw = str(pst.get("intent_key") or pst.get("prompt") or "").lower()
        tokens = [t for t in re.findall(r"[a-z0-9_]+", raw) if t not in ("the", "a", "an", "to", "for", "and", "or")]
        parts.append(f"{act}:{'_'.join(tokens[:4])}")
    return "|".join(parts) or "default"


def induce_skill_cards(
    traces_by_session: Dict[str, List[Dict[str, Any]]],
    n_min: int = 2,
) -> List[SkillCard]:
    """Induce candidate SkillCards from >= n_min distinct sessions."""
    buckets: Dict[Tuple[str, str, str], List[Tuple[str, List[Dict[str, Any]], List[str]]]] = {}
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
        cluster = _compute_intent_cluster(pruned)
        buckets.setdefault((pkg, act, cluster), []).append((sess_id, pruned, tips))

    cards: List[SkillCard] = []
    now = time.time()
    for (pkg, act, cluster), entries in buckets.items():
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
            f"{pkg}|{act}|{cluster}|{'->'.join(s.intent_key for s in skill_steps)}".encode("utf-8"),
            digest_size=6,
        ).hexdigest()
        cards.append(
            SkillCard(
                skill_id=f"sk_{sig}",
                package=pkg,
                activity=act,
                title=f"{pkg.split('.')[-1]}:{act or 'flow'}:{cluster[:28]}",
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
    t_rate = (sum(1 for x in transfer_cases if x) / len(transfer_cases)) if transfer_cases else 0.0
    f_rate = (sum(1 for x in falsification_cases if x) / len(falsification_cases)) if falsification_cases else 0.0
    r_rate = (sum(1 for x in regression_cases if x) / len(regression_cases)) if regression_cases else 0.0
    passed = bool(transfer_cases) and (t_rate >= float(eta)) and (f_rate <= float(delta)) and (r_rate <= float(beta))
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


def _route_signature(card: SkillCard) -> List[Tuple[str, str]]:
    return [(s.intent_key, s.action) for s in card.steps]


def _fresh_route_case(card: SkillCard, rows: Sequence[Dict[str, Any]], cutoff: float) -> Optional[bool]:
    """One session can attest a revoked route only with a complete, fresh run of its steps."""
    route = _route_signature(card)
    if not route:
        return None
    intents = {key for key, _ in route}
    observed = []
    for row in rows:
        try:
            ts = float(row.get("created_at") or row.get("timestamp") or 0.0)
        except (TypeError, ValueError, OverflowError):
            ts = 0.0
        if not math.isfinite(ts) or ts <= cutoff or row.get("package") != card.package:
            observed.append(None)  # Never bridge a stale step or another package.
            continue
        key = row.get("intent_key")
        if isinstance(key, str) and key in intents and row.get("success") != 1:  # SQLite 0/1 or JSON boolean.
            return False  # Keep fresh negative evidence, even for an unfinished route.
        observed.append((key, row.get("action")))
    for start in range(len(observed) - len(route) + 1):
        if card.activity and rows[start].get("activity") != card.activity:
            continue
        if observed[start:start + len(route)] == route:
            return True
    return None  # An incomplete or unrelated session is not a transfer case.


def _build_fgse_suites(
    card: SkillCard,
    traces_by_session: Dict[str, List[Dict[str, Any]]],
    existing_cards: Sequence[SkillCard],
    *,
    after_ts: Optional[float] = None,
) -> Tuple[List[bool], List[bool], List[bool]]:
    """Build transfer, falsification, and regression suites from session traces and existing certified cards."""
    card_intents = {s.intent_key for s in card.steps}
    transfer_cases: List[bool] = []
    falsification_cases: List[bool] = []
    for raw_steps in traces_by_session.values():
        if after_ts is not None:
            outcome = _fresh_route_case(card, raw_steps, after_ts)
            if outcome is not None:
                transfer_cases.append(outcome)
                falsification_cases.append(not outcome)
            continue
        if not raw_steps:
            continue
        pkg = str(raw_steps[0].get("package") or "unknown")
        if pkg != card.package:
            continue
        matching = [st for st in raw_steps if str(st.get("intent_key") or "") in card_intents]
        if not matching:
            continue
        all_ok = all(bool(st.get("success", False)) for st in matching)
        transfer_cases.append(all_ok)
        falsification_cases.append(not all_ok)

    regression_cases: List[bool] = []
    for ex in existing_cards:
        if ex.skill_id == card.skill_id or ex.package != card.package:
            continue
        ex_intents = {s.intent_key for s in ex.steps}
        conflict = bool(card_intents and ex_intents and card_intents == ex_intents and ex.falsified_count >= 3)
        regression_cases.append(conflict)
    return transfer_cases, falsification_cases, regression_cases


def _step_dedupe_key(st: Dict[str, Any]) -> Tuple[int, str, str]:
    idx = int(st.get("step_idx") if st.get("step_idx") is not None else st.get("step_index", 0))
    return (idx, str(st.get("intent_key") or ""), str(st.get("action") or ""))


def _trace_fingerprint(steps: Sequence[Dict[str, Any]]) -> str:
    parts = [
        f"{st.get('package','')}|{st.get('activity','')}|{st.get('intent_key','')}|{st.get('action','')}|{st.get('prompt','')}"
        for st in steps
    ]
    return hashlib.blake2b("\n".join(parts).encode("utf-8"), digest_size=8).hexdigest()


def run_offline_distillation(
    utg: Any,
    trace_jsonl_path: Optional[str] = None,
    n_min: int = 2,
    max_nodes_per_bucket: int = 500,
) -> Dict[str, Any]:
    """Run offline distillation from trace_staging + optional trace.jsonl into SkillCardStore."""
    traces_by_session: Dict[str, List[Dict[str, Any]]] = {}
    seen_steps: Dict[str, set[Tuple[int, str, str]]] = {}
    deduped_sessions = 0

    def _add_step(sid: str, row: Dict[str, Any]) -> None:
        key = _step_dedupe_key(row)
        bucket = seen_steps.setdefault(sid, set())
        if key in bucket:
            return
        bucket.add(key)
        traces_by_session.setdefault(sid, []).append(row)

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
            _add_step(sid, row)

    existing_fps = {_trace_fingerprint(sorted(v, key=lambda r: (int(r.get("step_idx", 0)), int(r.get("id", 0))))) for v in traces_by_session.values()}

    if trace_jsonl_path and os.path.isfile(trace_jsonl_path):
        anon_records: List[Dict[str, Any]] = []
        with open(trace_jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if "step_idx" not in rec and "step_index" in rec:
                    try:
                        rec = {**rec, "step_idx": max(0, int(rec["step_index"]) - 1)}
                    except Exception:
                        pass
                raw_sid = rec.get("session_uuid") or rec.get("session_id")
                if raw_sid:
                    sid = str(raw_sid)
                    existed = sid in traces_by_session
                    _add_step(sid, rec)
                    if existed:
                        deduped_sessions += 1
                else:
                    anon_records.append(rec)
        if anon_records:
            fp = _trace_fingerprint(anon_records)
            if fp in existing_fps:
                deduped_sessions += 1
            else:
                existing_fps.add(fp)
                anon_sid = f"anon:{fp}"
                for rec in anon_records:
                    _add_step(anon_sid, rec)

    for rows in traces_by_session.values():
        rows.sort(key=lambda r: (int(r.get("step_idx", 0)), int(r.get("id", 0))))

    store = SkillCardStore(utg.conn)
    all_existing = {c.skill_id: c for c in store.list_skill_cards(only_certified=False)}
    existing_certified = [c for c in all_existing.values() if c.fgse_passed]
    candidates = induce_skill_cards(traces_by_session, n_min=n_min)
    passed_cards: List[SkillCard] = []
    revalidated_ids: set[str] = set()
    fgse_rejected = 0
    revoked_preserved = 0
    min_req = max(1, int(n_min))

    for c in candidates:
        prev = all_existing.get(c.skill_id)
        is_revoked = prev is not None and (prev.falsified_count >= 3 or prev.revoked_at > 0.0)
        if is_revoked:
            # The stable ID alone does not identify every action in a long route.
            if _route_signature(c) != _route_signature(prev):
                revoked_preserved += 1
                fgse_rejected += 1
                continue
            cutoff = float(prev.revoked_at or prev.updated_at or 0.0)
            t_cases, f_cases, r_cases = _build_fgse_suites(
                c, traces_by_session, existing_certified, after_ts=cutoff,
            )
            if sum(t_cases) < min_req:
                revoked_preserved += 1
                fgse_rejected += 1
                continue
            res = fgse_evaluate_candidate(c, transfer_cases=t_cases, falsification_cases=f_cases, regression_cases=r_cases)
            if res["passed"]:
                c.falsified_count = 0
                c.revoked_at = 0.0
                revalidated_ids.add(c.skill_id)
                passed_cards.append(c)
            else:
                revoked_preserved += 1
                fgse_rejected += 1
        else:
            t_cases, f_cases, r_cases = _build_fgse_suites(c, traces_by_session, existing_certified)
            if len(t_cases) < min_req:
                fgse_rejected += 1
                continue
            res = fgse_evaluate_candidate(c, transfer_cases=t_cases, falsification_cases=f_cases, regression_cases=r_cases)
            if res["passed"]:
                passed_cards.append(c)
            else:
                fgse_rejected += 1

    compressed = mdl_compress_skills(passed_cards)
    for c in compressed:
        store.upsert_skill_card(c, allow_clear_revocation=(c.skill_id in revalidated_ids))

    states_pruned = 0
    if hasattr(utg, "prune_inactive_states"):
        states_pruned = int(utg.prune_inactive_states(max_nodes_per_bucket=max_nodes_per_bucket))

    return {
        "sessions_seen": len(traces_by_session),
        "candidates_induced": len(candidates),
        "fgse_rejected": fgse_rejected,
        "revoked_preserved": revoked_preserved,
        "deduped_sessions": deduped_sessions,
        "skills_stored": len(compressed),
        "states_pruned": states_pruned,
        "skill_ids": [c.skill_id for c in compressed],
    }
