"""Exercise output-path preflight through the public CLI, using disposable databases."""
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def run_cli(cwd, *args):
    return subprocess.run(
        [sys.executable, "-m", "src.cli", *map(str, args)], cwd=cwd,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True, text=True, timeout=30, check=False,
    )


def database(folder):
    path = folder / "input.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE marker(value TEXT)")
        db.execute("INSERT INTO marker VALUES ('keep')")
    return path


@pytest.mark.parametrize("args", [
    ("shell", "export", "--out"),
    ("tree", "export", "--out"),
    ("tree", "export-delta", "--out"),
    ("tree", "summarize", "--out-md"),
    ("explore", "--mock", "--out-bundle"),
    ("explore", "--mock", "--out-md"),
])
def test_same_output_refused_before_db_is_opened(tmp_path, args):
    db = database(tmp_path)
    before = db.read_bytes()
    result = run_cli(tmp_path, *args, db.name, "--db", db)
    assert result.returncode == 2, result.stderr
    assert "output" in result.stderr.lower()
    assert db.read_bytes() == before
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT value FROM marker").fetchone() == ("keep",)


@pytest.mark.parametrize("alias", ["symlink", "hardlink"])
def test_existing_filesystem_alias_refused(tmp_path, alias):
    db = database(tmp_path)
    before = db.read_bytes()
    out = tmp_path / "report.json"
    try:
        if alias == "symlink":
            out.symlink_to(db)
        else:
            os.link(db, out)
    except OSError as exc:
        pytest.skip(f"{alias} unavailable: {exc}")
    result = run_cli(tmp_path, "tree", "export", "--db", db, "--out", out)
    assert result.returncode == 2, result.stderr
    assert out.samefile(db)
    assert db.read_bytes() == before


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
def test_reserved_db_sidecar_path_refused_even_if_absent(tmp_path, suffix):
    db = database(tmp_path)
    before = db.read_bytes()
    out = tmp_path / (db.name + suffix)
    result = run_cli(tmp_path, "shell", "export", "--db", db, "--out", out)
    assert result.returncode == 2, result.stderr
    assert db.read_bytes() == before
    assert not out.exists()


def test_two_optional_outputs_must_not_collide(tmp_path):
    db = tmp_path / "new.db"
    out = tmp_path / "report"
    result = run_cli(tmp_path, "explore", "--mock", "--db", db, "--out-md", out, "--out-bundle", out)
    assert result.returncode == 2, result.stderr
    assert not db.exists() and not out.exists()


def test_distinct_export_still_works(tmp_path):
    db = database(tmp_path)
    out = tmp_path / "report.json"
    result = run_cli(tmp_path, "tree", "export", "--db", db, "--out", out)
    assert result.returncode == 0, result.stderr
    assert json.loads(out.read_text(encoding="utf-8"))["schema_version"] == 1
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT value FROM marker").fetchone() == ("keep",)
