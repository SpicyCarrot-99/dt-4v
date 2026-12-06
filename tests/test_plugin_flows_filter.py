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
    (flows_dir / "base_seeds.example.yaml").write_text("seeds:\n  - 打开设置\n", encoding="utf-8")

    # Extract isTrackAPolicyYaml, isSeedManifestYaml, listFlows, listPolicies and run them against tmp_path
    js_src = PLUGIN_JS.read_text(encoding="utf-8")
    fn_is_policy = re.search(r"function isTrackAPolicyYaml.*?\n\}", js_src, re.S).group(0)
    fn_is_seed = re.search(r"function isSeedManifestYaml.*?\n\}", js_src, re.S).group(0)
    fn_list_flows = re.search(r"function listFlows.*?\n\}", js_src, re.S).group(0)
    fn_list_policies = re.search(r"function listPolicies.*?\n\}", js_src, re.S).group(0)
    home_json = json.dumps(str(tmp_path))
    script = f"""
import {{ readdirSync, readFileSync }} from 'node:fs';
import {{ join }} from 'node:path';
const DEFAULT_FLOW = 'flows/demo_settings.yaml';
const DEFAULT_POLICY = 'flows/track_a_policy.example.yaml';
{fn_is_policy}
{fn_is_seed}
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
    assert "strictL1" in text
    assert "if (shared.strictL1) args.push('--strict-l1')" in text
    assert "runExplore" in text
    assert "runDistill" in text
    assert "chatHandoff" in text


def test_plugin_version_matches_pyproject() -> None:
    pkg_json = json.loads((ROOT / "dsh-go-plugin" / "package.json").read_text(encoding="utf-8"))
    pyproj = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproj, re.M)
    assert m is not None
    assert pkg_json["version"] == m.group(1)


def test_n9_deferred_actions_never_return_refresh_and_chat_handoff_uses_insert(tmp_path: Path) -> None:
    node = shutil.which("node")
    if not node:
        return
    plugin_url = PLUGIN_JS.resolve().as_uri()
    script = f"""
import {{ apply }} from {json.dumps(plugin_url)};

let registered = null;
const mockCtx = {{
  inject(_deps, fn) {{
    fn({{
      dshGo: {{
        on() {{}},
        panel(_id, def) {{ registered = def; }},
      }},
    }});
  }},
}};
apply(mockCtx);
if (!registered || !registered.actions) {{
  throw new Error('panel actions not registered');
}}

const ALLOWED_DEFERRED = new Set(['insert', 'copy', 'toast', 'patch']);
const ctrl = new AbortController();

// Exercise probe() and shellStatus() deferred results against invalid DT4V_HOME so they return fast
const fakeScope = {{ sessionId: 'test-s1' }};
registered.actions.editHome(fakeScope, {{ value: {json.dumps(str(tmp_path / 'missing_dt4v'))} }});

const probePending = registered.actions.probe(fakeScope);
const probeRes = await probePending.result(ctrl.signal);
for (const k of Object.keys(probeRes || {{}})) {{
  if (!ALLOWED_DEFERRED.has(k)) {{
    throw new Error('Disallowed deferred key in probe(): ' + k);
  }}
}}

const shellPending = registered.actions.shellStatus(fakeScope);
const shellRes = await shellPending.result(ctrl.signal);
for (const k of Object.keys(shellRes || {{}})) {{
  if (!ALLOWED_DEFERRED.has(k)) {{
    throw new Error('Disallowed deferred key in shellStatus(): ' + k);
  }}
}}

const handoff = registered.actions.chatHandoff(fakeScope);
if (typeof handoff.insert !== 'string' || !handoff.insert.includes('tools.agent_step')) {{
  throw new Error('chatHandoff must return insert with tools.agent_step');
}}
if ('refresh' in handoff) {{
  throw new Error('chatHandoff must not return refresh');
}}
console.log(JSON.stringify({{ probeKeys: Object.keys(probeRes), shellKeys: Object.keys(shellRes), handoffKeys: Object.keys(handoff) }}));
"""
    proc = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    out = json.loads(proc.stdout.strip())
    assert "refresh" not in out["probeKeys"]
    assert "refresh" not in out["shellKeys"]
    assert "insert" in out["handoffKeys"]

