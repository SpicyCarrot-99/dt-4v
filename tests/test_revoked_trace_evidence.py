"""A revoked route needs new observations of the route itself, not an updated session."""
import json
import subprocess
import sys

import pytest

from src.track_b.l1_utg import SQLiteUTG
from src.track_b.skill_cards import SkillCardStore


def _distill(db, trace):
    result = subprocess.run(
        [sys.executable, "-m", "src.cli", "tree", "distill", "--db", str(db),
         "--trace-jsonl", str(trace), "--n-min", "2"],
        capture_output=True, text=True, check=True,
    )
    return json.loads(result.stdout)


def _row(sid, idx, intent, ts, success=True, action="tap"):
    return {"session_uuid": sid, "step_idx": idx, "package": "example.notes",
            "activity": ".Main", "intent_key": intent, "action": action,
            "success": success, "timestamp": ts}


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.mark.parametrize("new_case", ["unrelated", "partial", "boundary", "full", "wrong_action"])
def test_revoked_card_uses_fresh_route_evidence(tmp_path, new_case):
    db, trace = tmp_path / "demo.db", tmp_path / "trace.jsonl"
    utg = SQLiteUTG(str(db))
    sessions = ("first", "second")
    # Both complete this route before the card is revoked.
    rows = [_row(s, i, intent, i + 1) for s in sessions
            for i, intent in enumerate(("open_notes", "select_page"))]
    try:
        _write(trace, rows)
        (card_id,) = _distill(db, trace)["skill_ids"]
        store = SkillCardStore(utg.conn)
        for n in range(3):
            store.record_falsification(card_id, observation_id=f"negative-{n}")
        card = store.list_skill_cards(only_certified=False)[0]
        cutoff = card.revoked_at
        assert cutoff > 0 and not card.fgse_passed

        if new_case == "unrelated":
            # Adding an unrelated failed step must not freshen either old success.
            rows.extend(_row(s, 2, "other", cutoff + 1, False) for s in sessions)
        else:
            # Separate evidence sessions avoid changing the original induced route.
            # Only one of two required steps is fresh in the partial case.
            for s in ("third", "fourth"):
                start = {"partial": cutoff - 1, "boundary": cutoff}.get(new_case, cutoff + 1)
                rows += [_row(s, 0, "open_notes", start),
                         _row(s, 1, "select_page", cutoff + 2,
                              action="swipe" if new_case == "wrong_action" else "tap")]
        _write(trace, rows)
        result = _distill(db, trace)
        recorded = next(c for c in store.list_skill_cards(only_certified=False)
                        if c.skill_id == card_id)
        if new_case == "full":
            assert card_id in result["skill_ids"]
            assert recorded.fgse_passed and recorded.falsified_count == 0
            assert recorded.revoked_at == 0
        else:
            assert card_id not in result["skill_ids"]
            assert not recorded.fgse_passed and recorded.falsified_count == 3
            assert recorded.revoked_at == cutoff
    finally:
        utg.close()


def test_colliding_candidate_cannot_redefine_revoked_fourth_action(tmp_path):
    db, trace = tmp_path / "collision.db", tmp_path / "trace.jsonl"
    utg = SQLiteUTG(str(db))
    try:
        intents = ("one", "two", "three", "four")
        old = [_row(s, i, intent, i + 1) for s in ("a", "b")
               for i, intent in enumerate(intents)]
        _write(trace, old)
        (card_id,) = _distill(db, trace)["skill_ids"]
        store = SkillCardStore(utg.conn)
        for n in range(3):
            store.record_falsification(card_id, observation_id=f"negative-{n}")
        cutoff = store.list_skill_cards(only_certified=False)[0].revoked_at
        # The current card ID includes action names in the first three steps
        # only. Put the conflicting fresh variant first to make it representative.
        fresh = [_row(s, i, intent, cutoff + i + 1, action="swipe" if i == 3 else "tap")
                 for s in ("c", "d") for i, intent in enumerate(intents)]
        _write(trace, fresh + old)
        assert card_id not in _distill(db, trace)["skill_ids"]
        (card,) = store.list_skill_cards(only_certified=False)
        assert not card.fgse_passed and card.falsified_count == 3
        assert card.revoked_at == cutoff and card.steps[-1].action == "tap"
    finally:
        utg.close()
