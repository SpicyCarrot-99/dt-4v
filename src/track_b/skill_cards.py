"""Skill Cards, Soft Priors (Hypothesis-Condition-Fallback), and TAM Progress for DT-4V v3.0."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import sqlite3
import time
from typing import Any, Dict, List, Optional


@dataclass
class SkillStep:
    step_index: int
    intent_key: str
    action: str
    prompt_template: str
    pre_phash_hex: str = ""
    post_phash_hex: str = ""
    tip: str = ""
    is_mse: bool = False
    edge_class: str = "STATIC_NAV"
    slot_schema: Optional[str] = None


@dataclass
class SkillCard:
    skill_id: str
    package: str
    activity: str = ""
    title: str = ""
    description: str = ""
    steps: List[SkillStep] = field(default_factory=list)
    support_sessions: int = 1
    fgse_passed: bool = False
    falsified_count: int = 0
    mdl_gain: float = 0.0
    created_at: float = 0.0
    updated_at: float = 0.0
    revoked_at: float = 0.0


@dataclass(frozen=True)
class SoftPriorHint:
    skill_id: str
    title: str
    step_index: int
    hypothesis: str
    condition: str
    fallback: str
    tip: str = ""

    def format_text(self) -> str:
        parts = [
            f"[SoftPrior:{self.skill_id}#{self.step_index}]",
            f"Hypothesis: {self.hypothesis}",
            f"Condition: {self.condition}",
            f"Fallback: {self.fallback}",
        ]
        if self.tip:
            parts.append(f"Tip: {self.tip}")
        return " | ".join(parts)


@dataclass
class TAMProgress:
    goal: str
    completed_steps: List[str] = field(default_factory=list)
    failed_actions: List[str] = field(default_factory=list)
    current_step: int = 0

    def format_summary(self) -> str:
        done = ", ".join(self.completed_steps[-4:]) if self.completed_steps else "none"
        failed = ", ".join(self.failed_actions[-4:]) if self.failed_actions else "none"
        return f"Goal={self.goal}; Step={self.current_step}; Completed=[{done}]; Failed=[{failed}]"


class SkillCardStore:
    """SQLite-backed store for certified SkillCards and SoftPriors."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def upsert_skill_card(
        self,
        card: SkillCard,
        commit: bool = True,
        allow_clear_revocation: bool = False,
    ) -> None:
        now = time.time()
        updated = card.updated_at or now
        tips = [s.tip for s in card.steps if s.tip]
        preconds = {"description": card.description, "mdl_gain": card.mdl_gain}
        cur = self.conn.cursor()
        if allow_clear_revocation:
            conflict_clause = """
            ON CONFLICT(skill_id) DO UPDATE SET
                package=excluded.package,
                activity=excluded.activity,
                intent_pattern=excluded.intent_pattern,
                preconditions_json=excluded.preconditions_json,
                tips_json=excluded.tips_json,
                fgse_passed=excluded.fgse_passed,
                falsified_count=excluded.falsified_count,
                support_sessions=MAX(skill_cards.support_sessions, excluded.support_sessions),
                updated_at=excluded.updated_at,
                revoked_at=excluded.revoked_at
            """
        else:
            conflict_clause = """
            ON CONFLICT(skill_id) DO UPDATE SET
                package=excluded.package,
                activity=excluded.activity,
                intent_pattern=excluded.intent_pattern,
                preconditions_json=excluded.preconditions_json,
                tips_json=excluded.tips_json,
                fgse_passed=CASE
                    WHEN skill_cards.falsified_count >= 3 OR COALESCE(skill_cards.revoked_at, 0.0) > 0.0 THEN 0
                    ELSE excluded.fgse_passed
                END,
                falsified_count=MAX(skill_cards.falsified_count, excluded.falsified_count),
                support_sessions=MAX(skill_cards.support_sessions, excluded.support_sessions),
                updated_at=excluded.updated_at,
                revoked_at=MAX(COALESCE(skill_cards.revoked_at, 0.0), excluded.revoked_at)
            """
        cur.execute(
            f"""
            INSERT INTO skill_cards
            (skill_id, package, activity, intent_pattern, preconditions_json, tips_json,
             fgse_passed, falsified_count, support_sessions, updated_at, revoked_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            {conflict_clause}
            """,
            (
                card.skill_id,
                card.package,
                card.activity,
                card.title or card.skill_id,
                json.dumps(preconds, ensure_ascii=False),
                json.dumps(tips, ensure_ascii=False),
                1 if card.fgse_passed else 0,
                int(card.falsified_count),
                int(card.support_sessions),
                float(updated),
                float(card.revoked_at or 0.0),
            ),
        )
        cur.execute("DELETE FROM skill_steps WHERE skill_id=?", (card.skill_id,))
        for st in card.steps:
            cur.execute(
                """
                INSERT INTO skill_steps
                (skill_id, step_idx, action, slot_schema, param_type, is_mse, fallback_hint)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    card.skill_id,
                    int(st.step_index),
                    st.action,
                    st.slot_schema,
                    st.edge_class,
                    1 if st.is_mse else 0,
                    json.dumps({"intent_key": st.intent_key, "prompt": st.prompt_template, "tip": st.tip}, ensure_ascii=False),
                ),
            )
        if commit:
            self.conn.commit()

    def list_skill_cards(
        self,
        package: Optional[str] = None,
        only_certified: bool = False,
    ) -> List[SkillCard]:
        clauses: List[str] = []
        args: List[Any] = []
        if package is not None:
            clauses.append("package=?")
            args.append(package)
        if only_certified:
            clauses.append("fgse_passed=1")
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self.conn.execute(
            f"""
            SELECT skill_id, package, activity, intent_pattern, preconditions_json, tips_json,
                   fgse_passed, falsified_count, support_sessions, updated_at,
                   COALESCE(revoked_at, 0.0)
            FROM skill_cards{where}
            ORDER BY support_sessions DESC, updated_at DESC
            """,
            tuple(args),
        ).fetchall()
        cards: List[SkillCard] = []
        for r in rows:
            sid = str(r[0])
            try:
                preconds = json.loads(r[4] or "{}")
            except Exception:
                preconds = {}
            step_rows = self.conn.execute(
                """
                SELECT step_idx, action, slot_schema, param_type, is_mse, fallback_hint
                FROM skill_steps WHERE skill_id=? ORDER BY step_idx ASC
                """,
                (sid,),
            ).fetchall()
            steps = []
            for sr in step_rows:
                try:
                    fh = json.loads(sr[5] or "{}")
                except Exception:
                    fh = {}
                steps.append(
                    SkillStep(
                        step_index=int(sr[0]),
                        intent_key=str(fh.get("intent_key", f"step_{sr[0]}")),
                        action=str(sr[1]),
                        prompt_template=str(fh.get("prompt", "")),
                        tip=str(fh.get("tip", "")),
                        is_mse=bool(sr[4]),
                        edge_class=str(sr[3] or "STATIC_NAV"),
                        slot_schema=sr[2],
                    )
                )
            cards.append(
                SkillCard(
                    skill_id=sid,
                    package=str(r[1]),
                    activity=str(r[2] or ""),
                    title=str(r[3] or ""),
                    description=str(preconds.get("description", "")),
                    steps=steps,
                    support_sessions=int(r[8]),
                    fgse_passed=bool(r[6]),
                    falsified_count=int(r[7]),
                    mdl_gain=float(preconds.get("mdl_gain", 0.0)),
                    updated_at=float(r[9]),
                    revoked_at=float(r[10] or 0.0),
                )
            )
        return cards

    def retrieve_step_hints(
        self,
        package: str,
        activity: str,
        intent_query: str,
        max_hints: int = 2,
        only_certified: bool = True,
    ) -> List[SoftPriorHint]:
        cards = self.list_skill_cards(package=package, only_certified=only_certified)
        q_tokens = {tok for tok in intent_query.lower().split() if len(tok) >= 2}
        scored: List[Tuple[int, SoftPriorHint]] = []
        for card in cards:
            act_bonus = 2 if (card.activity and card.activity == activity) else 0
            for st in card.steps:
                text = f"{card.title} {st.intent_key} {st.prompt_template}".lower()
                overlap = sum(1 for tok in q_tokens if tok in text)
                score = act_bonus + overlap
                if score <= 0 and q_tokens:
                    continue
                hint = SoftPriorHint(
                    skill_id=card.skill_id,
                    title=card.title or card.skill_id,
                    step_index=st.step_index,
                    hypothesis=f"Try '{st.action}' on '{st.prompt_template}'",
                    condition=f"package={card.package}" + (f", activity={card.activity}" if card.activity else ""),
                    fallback="If element is absent or screen unchanged, re-ground from current screenshot",
                    tip=st.tip,
                )
                scored.append((score, hint))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [h for _, h in scored[: max(0, int(max_hints))]]

    def record_falsification(self, skill_id: str, observation_id: Optional[str] = None) -> int:
        now = time.time()
        if observation_id:
            cur = self.conn.execute(
                """
                INSERT OR IGNORE INTO skill_falsifications (skill_id, observation_id, created_at)
                VALUES (?, ?, ?)
                """,
                (skill_id, str(observation_id), now),
            )
            if cur.rowcount == 0:
                self.conn.commit()
                row = self.conn.execute(
                    "SELECT falsified_count FROM skill_cards WHERE skill_id=?",
                    (skill_id,),
                ).fetchone()
                return int(row[0]) if row is not None else 0

        self.conn.execute(
            """
            UPDATE skill_cards
            SET falsified_count = falsified_count + 1,
                fgse_passed = CASE WHEN falsified_count + 1 >= 3 THEN 0 ELSE fgse_passed END,
                revoked_at = CASE
                    WHEN falsified_count + 1 >= 3 AND COALESCE(revoked_at, 0.0) <= 0.0 THEN ?
                    ELSE COALESCE(revoked_at, 0.0)
                END,
                updated_at = ?
            WHERE skill_id = ?
            """,
            (now, now, skill_id),
        )
        self.conn.commit()
        row = self.conn.execute(
            "SELECT falsified_count FROM skill_cards WHERE skill_id=?",
            (skill_id,),
        ).fetchone()
        return int(row[0]) if row is not None else 0
