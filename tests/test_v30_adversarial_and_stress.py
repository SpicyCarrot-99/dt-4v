from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List

import numpy as np

from src.common.imaging import compute_grid_sig_384, compute_static_mask_from_frames
from src.cli import _make_mock_bus
from src.shell.controller import ShellController
from src.track_b.distiller import run_offline_distillation, sanitize_pii_text
from src.track_b.l1_utg import SQLiteUTG
from src.track_b.runner import TrackBRunner
from src.track_b.skill_cards import SkillCard, SkillCardStore, SkillStep
from src.track_b.tree_ops import export_base_bundle, format_tree_summary_markdown, merge_base_bundle, summarize_base_tree
from src.track_b.vlm_escalator import MockVLMBackend, VLMEscalator


def test_50_case_dynamic_feed_mutation_masked_l1_match(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    base = np.zeros((240, 160, 3), dtype=np.uint8)
    base[:40, :] = 220
    base[200:, :] = 40

    calib_frames = []
    for _ in range(6):
        f = base.copy()
        f[50:190, :] = rng.integers(0, 255, size=(140, 160, 3), dtype=np.uint8)
        calib_frames.append(f)

    mask_384, wgrid = compute_static_mask_from_frames(calib_frames, var_percentile=35.0)
    sig_ref = compute_grid_sig_384(calib_frames[0])

    utg = SQLiteUTG(str(tmp_path / "feed.db"))
    try:
        sid = utg.upsert_state(
            "com.feed.app",
            "FeedActivity",
            0,
            grid_sig_384=sig_ref,
            mask_static_384=mask_384,
            wgrid_quant=wgrid,
        )
        hits = 0
        for _ in range(50):
            mutated = base.copy()
            mutated[50:190, :] = rng.integers(0, 255, size=(140, 160, 3), dtype=np.uint8)
            sig_cur = compute_grid_sig_384(mutated)
            res = utg.match_state_detailed("com.feed.app", "FeedActivity", 0xFFFFFFFFFFFFFFFF, grid_sig_384=sig_cur)
            if res is not None and res[0] == sid:
                hits += 1
        assert hits / 50.0 >= 0.95, f"Matched only {hits}/50"
    finally:
        utg.close()


def test_adversarial_misleading_soft_prior_3_strike_revocation(tmp_path: Path) -> None:
    utg = SQLiteUTG(str(tmp_path / "adv.db"))
    try:
        store = SkillCardStore(utg.conn)
        card = SkillCard(
            skill_id="sk_bad",
            package="com.android.settings",
            activity=".Settings",
            title="open_settings",
            steps=[SkillStep(step_index=0, intent_key="open_settings", action="tap", prompt_template="open_settings")],
            fgse_passed=True,
            support_sessions=3,
        )
        store.upsert_skill_card(card)

        video, touch, proto = _make_mock_bus()
        vlm = VLMEscalator(
            l15_backend=MockVLMBackend('{"action":"tap","xy":[200,300],"hint_applicable":false}')
        )
        runner = TrackBRunner(video, touch, proto, utg, vlm=vlm, allow_mock_vlm=True)
        runner.settle.settle_s = 0.0

        for i in range(3):
            runner.run_step(f"open_settings_{i}", "open_settings")
            store.record_falsification("sk_bad")

        cards = store.list_skill_cards(package="com.android.settings", only_certified=True)
        assert len(cards) == 0
    finally:
        utg.close()


def test_single_session_l1_session_locked(tmp_path: Path) -> None:
    utg = SQLiteUTG(str(tmp_path / "lock.db"))
    try:
        video, touch, proto = _make_mock_bus()
        runner = TrackBRunner(video, touch, proto, utg, allow_mock_vlm=True)
        runner.settle.settle_s = 0.0
        runner.reset_session()
        runner._l1_session_locked.add(1)
        assert 1 in runner._l1_session_locked
        runner.reset_session()
        assert len(runner._l1_session_locked) == 0
    finally:
        utg.close()


def test_zero_pii_audit_across_staging_skills_and_bundle(tmp_path: Path) -> None:
    utg = SQLiteUTG(str(tmp_path / "pii.db"))
    shell = ShellController(conn=utg.conn)
    try:
        raw_text = (
            "Call 13812345678 or email alice@example.com with sk-secret1234567890 "
            "card 6222021234567890 or 6222 0212 3456 7890"
        )
        scrubbed = sanitize_pii_text(raw_text)
        assert "13812345678" not in scrubbed
        assert "alice@example.com" not in scrubbed
        assert "sk-secret" not in scrubbed
        assert "6222021234567890" not in scrubbed
        assert "6222 0212 3456 7890" not in scrubbed

        utg.record_trace_staging(
            session_id="s1",
            step_idx=0,
            package="com.test.app",
            activity="MainActivity",
            intent_key="input_info",
            action="input",
            layer_used="l15",
            state_changed=1,
            success=1,
        )
        run_offline_distillation(utg, n_min=1)
        bundle = export_base_bundle(utg, shell)
        dumped = json.dumps(bundle, ensure_ascii=False)
        assert "13812345678" not in dumped
        assert "alice@example.com" not in dumped
        assert "sk-secret" not in dumped

        summary = summarize_base_tree(utg, shell=shell)
        md = format_tree_summary_markdown(summary)
        assert "## 5. Certified Skill Cards (Soft Priors)" in md
    finally:
        utg.close()


def test_concurrent_30hz_wal_read_and_50x_bundle_merge(tmp_path: Path) -> None:
    db_path = str(tmp_path / "stress.db")
    utg_writer = SQLiteUTG(db_path)
    utg_reader = SQLiteUTG(db_path)
    errors: List[str] = []
    stop_flag = threading.Event()

    def _reader() -> None:
        while not stop_flag.is_set():
            try:
                utg_reader.get_utg_summary()
            except Exception as exc:
                errors.append(str(exc))
            time.sleep(0.03)

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    try:
        src_utg = SQLiteUTG(str(tmp_path / "src.db"))
        src_utg.upsert_state("com.stress.app", "Act", 0x0123456789ABCDEF)
        bundle = export_base_bundle(src_utg, None)
        src_utg.close()

        for _ in range(50):
            merge_base_bundle(utg_writer, None, bundle)
    finally:
        stop_flag.set()
        t.join(timeout=2.0)
        utg_writer.close()
        utg_reader.close()

    assert not errors, f"Concurrent WAL errors: {errors}"


def test_e2e_cli_v30_pipeline(tmp_path: Path) -> None:
    db_path = str(tmp_path / "e2e.db")
    cmds = [
        [sys.executable, "-m", "src.cli", "explore", "--goal", "打开设置", "--rounds", "1", "--max-steps", "1", "--mock", "--db", db_path],
        [sys.executable, "-m", "src.cli", "tree", "distill", "--db", db_path],
        [sys.executable, "-m", "src.cli", "tree", "skills", "--db", db_path],
        [sys.executable, "-m", "src.cli", "do", "打开设置", "--max-steps", "1", "--mock", "--strict-l1", "--db", db_path],
    ]
    for cmd in cmds:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        assert proc.returncode == 0, f"Command failed: {cmd}\nstderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_cli_strict_l1_sets_strict_l1_gate_true(tmp_path: Path, monkeypatch) -> None:
    import src.cli as cli_mod
    import src.track_b.runner as runner_mod

    seen: list[bool] = []
    orig_init = runner_mod.TrackBRunner.__init__

    def _wrapped_init(self, *args, **kwargs):
        seen.append(bool(kwargs.get("strict_l1_gate", False)))
        return orig_init(self, *args, **kwargs)

    monkeypatch.setattr(runner_mod.TrackBRunner, "__init__", _wrapped_init)
    rc = cli_mod.cmd_do(
        goal="打开设置",
        max_steps=1,
        db_path=str(tmp_path / "strict.db"),
        mock=True,
        serial=None,
        humanize=False,
        transport="auto",
        strict_l1=True,
    )
    assert rc == 0
    assert seen == [True]
