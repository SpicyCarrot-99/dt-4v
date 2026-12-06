from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_JS = ROOT / "dsh-go-plugin" / "lib" / "index.js"


def test_plugin_js_syntax() -> None:
    node = shutil.which("node")
    if not node:
        return
    proc = subprocess.run([node, "--check", str(PLUGIN_JS)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_no_hardcoded_local_paths() -> None:
    for rel in (
        "dsh-go-plugin/lib/index.js",
        "dsh-go-plugin/README.md",
        "README.md",
        "dsh-skill/dt4v/SKILL.md",
    ):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "工作与学习" not in text, f"Found hardcoded local path in {rel}"
        assert "E:\\" not in text, f"Found hardcoded drive path in {rel}"


def test_actions_groups_max_4_items() -> None:
    text = PLUGIN_JS.read_text(encoding="utf-8")
    # Match each `type: 'actions', items: [ ... ]` block
    blocks = re.findall(r"type:\s*['\"]actions['\"]\s*,\s*items:\s*\[(.*?)\]", text, flags=re.S)
    assert len(blocks) >= 3
    for block in blocks:
        count = len(re.findall(r"\baction\s*:", block))
        assert 1 <= count <= 4, f"actions group has {count} items (must be <= 4): {block}"


def test_list_flows_and_policies_filtering(tmp_path: Path) -> None:
    node = shutil.which("node")
    if not node:
        return

    flows_dir = tmp_path / "flows"
    flows_dir.mkdir(parents=True, exist_ok=True)
    (flows_dir / "demo_flow.yaml").write_text("name: demo\nsteps:\n  - tap: [100, 100]\n", encoding="utf-8")
    (flows_dir / "my_track_a.yaml").write_text("name: policy\nrules:\n  - when: true\n", encoding="utf-8")

    # Extract isTrackAPolicyYaml, listFlows, listPolicies and run them against tmp_path
    js_src = PLUGIN_JS.read_text(encoding="utf-8")
    fn_is_policy = re.search(r"function isTrackAPolicyYaml.*?\n\}", js_src, re.S).group(0)
    fn_list_flows = re.search(r"function listFlows.*?\n\}", js_src, re.S).group(0)
    fn_list_policies = re.search(r"function listPolicies.*?\n\}", js_src, re.S).group(0)
    home_json = json.dumps(str(tmp_path))
    script = f"""
import {{ readdirSync, readFileSync }} from 'node:fs';
import {{ join }} from 'node:path';
const DEFAULT_FLOW = 'flows/demo_settings.yaml';
const DEFAULT_POLICY = 'flows/track_a_policy.example.yaml';
{fn_is_policy}
{fn_list_flows}
{fn_list_policies}
const home = {home_json};
console.log(JSON.stringify({{ flows: listFlows(home), policies: listPolicies(home) }}));
"""
    proc = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    data = json.loads(proc.stdout.strip())
    assert [f["value"] for f in data["flows"]] == ["flows/demo_flow.yaml"]
    assert [p["value"] for p in data["policies"]] == ["flows/my_track_a.yaml"]


def test_shell_status_parses_three_pillars_and_save_trace_flag() -> None:
    text = PLUGIN_JS.read_text(encoding="utf-8")
    assert "info.geo_count" in text
    assert "info.grid_count" in text
    assert "info.route_count" in text
    assert "M_geo: ${info.geo_count" in text
    assert "W_grid: ${info.grid_count" in text
    assert "P_route: ${info.route_count" in text
    assert "saveTrace" in text
    assert "if (shared.saveTrace) args.push('--trace-dir', 'traces/latest')" in text

