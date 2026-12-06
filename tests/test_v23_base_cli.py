"""Tests for v2.3 Base exploration (`explore`) and Main-Tree (`tree status|export|merge|summarize`) CLI."""
from __future__ import annotations

import json
from pathlib import Path

from src.cli import main


def test_cli_explore_mock_builds_base_bundle_trace_and_summary(tmp_path: Path, capsys) -> None:
    db = tmp_path / "base.db"
    trace_dir = tmp_path / "trace"
    bundle = tmp_path / "base_snapshot.json"
    md = tmp_path / "base_summary.md"

    rc = main(
        [
            "explore",
            "--goal",
            "Open Wi-Fi settings",
            "--rounds",
            "2",
            "--max-steps",
            "2",
            "--mock",
            "--db",
            str(db),
            "--trace-dir",
            str(trace_dir),
            "--out-bundle",
            str(bundle),
            "--out-md",
            str(md),
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["rounds"] == 2
    assert out["steps_executed"] >= 2
    assert db.is_file()
    assert (trace_dir / "trace.jsonl").is_file()
    assert bundle.is_file()
    assert md.is_file()
    assert "Overview" in md.read_text(encoding="utf-8")


def test_cli_tree_status_export_merge_and_summarize(tmp_path: Path, capsys) -> None:
    missing_db = tmp_path / "missing.db"
    assert main(["tree", "status", "--db", str(missing_db)]) == 0
    assert not missing_db.exists()
    st_missing = json.loads(capsys.readouterr().out)
    assert st_missing["db_exists"] is False

    db1 = tmp_path / "c1.db"
    db2 = tmp_path / "c2.db"
    main_db = tmp_path / "main.db"
    b1 = tmp_path / "b1.json"
    b2 = tmp_path / "b2.json"

    assert main(["explore", "--goal", "Open Wi-Fi", "--rounds", "1", "--max-steps", "1", "--mock", "--db", str(db1)]) == 0
    assert main(["explore", "--goal", "Open Display", "--rounds", "1", "--max-steps", "1", "--mock", "--db", str(db2)]) == 0
    capsys.readouterr()

    assert main(["tree", "export", "--out", str(b1), "--db", str(db1)]) == 0
    assert main(["tree", "export", "--out", str(b2), "--db", str(db2)]) == 0
    capsys.readouterr()

    assert main(["tree", "merge", "--in", str(b1), "--db", str(main_db)]) == 0
    assert main(["tree", "merge", "--in", str(b2), "--db", str(main_db)]) == 0
    capsys.readouterr()

    assert main(["tree", "status", "--db", str(main_db)]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["db_exists"] is True
    assert st["state_count"] >= 1

    out_md = tmp_path / "summary.md"
    assert main(["tree", "summarize", "--db", str(main_db), "--out-md", str(out_md)]) == 0
    summ = json.loads(capsys.readouterr().out)
    assert "overview" in summ
    assert out_md.is_file()
