import os
import shutil
import tempfile
import av
import numpy as np
import pytest

from src.common.env import load_dotenv_file
from src.l0_bus.scrcpy_pipe import H264StreamDecoder, detect_scrcpy_server_version
from src.track_b.l1_utg import SQLiteUTG
from src.track_b.runner import TrackBRunner
from tests.test_utg_and_runner import _MockProto, _StatefulMockTouch, _StatefulMockVideo


def test_load_dotenv_file_respects_existing_env(monkeypatch) -> None:
    tmp_env = os.path.join(tempfile.gettempdir(), "dt4v_test.env")
    with open(tmp_env, "w", encoding="utf-8") as f:
        f.write('# comment\nDT4V_TEST_A="val_a"\nDT4V_TEST_B=val_b\n')
    monkeypatch.setenv("DT4V_TEST_A", "keep_existing")
    monkeypatch.delenv("DT4V_TEST_B", raising=False)

    loaded = load_dotenv_file(tmp_env)
    assert os.environ["DT4V_TEST_A"] == "keep_existing"
    assert os.environ["DT4V_TEST_B"] == "val_b"
    assert "DT4V_TEST_B" in loaded
    os.remove(tmp_env)


def test_detect_scrcpy_server_version(monkeypatch) -> None:
    monkeypatch.delenv("DT4V_SCRCPY_VERSION", raising=False)
    assert detect_scrcpy_server_version(r"C:\tools\scrcpy-win64-v5.0.1\scrcpy-server") == "5.0.1"
    monkeypatch.setenv("DT4V_SCRCPY_VERSION", "3.2")
    assert detect_scrcpy_server_version(r"C:\tools\scrcpy-win64-v5.0.1\scrcpy-server") == "3.2"


def test_h264_ffmpeg_fallback_decoder() -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg binary not in PATH")
    enc = av.CodecContext.create("libx264", "w")
    enc.width, enc.height = 160, 320
    enc.pix_fmt = "yuv420p"
    enc.options = {"preset": "ultrafast", "tune": "zerolatency"}
    img = np.full((320, 160, 3), 110, dtype=np.uint8)
    av_frm = av.VideoFrame.from_ndarray(img, format="bgr24")
    annexb = b"".join([bytes(p) for p in enc.encode(av_frm)] + [bytes(p) for p in enc.encode(None)])

    dec = H264StreamDecoder(preferred_backend="ffmpeg")
    try:
        dec.set_dimensions(160, 320)
        bgr = None
        for _ in range(10):
            bgr = dec.decode(annexb, is_config=False)
            if bgr is not None:
                break
        assert dec.backend == "ffmpeg"
        assert bgr is not None
        assert bgr.shape == (320, 160, 3)
    finally:
        dec.close()


def test_h264_ffmpeg_missing_raises_runtime_error(monkeypatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        H264StreamDecoder(preferred_backend="ffmpeg")


def test_runner_blocks_mock_vlm_on_live_when_unconfigured_and_runs_goal() -> None:
    db_path = os.path.join(tempfile.gettempdir(), "dt4v_test_no_mock_live.db")
    if os.path.exists(db_path):
        os.remove(db_path)

    utg = SQLiteUTG(db_path)
    try:
        video = _StatefulMockVideo()
        touch = _StatefulMockTouch(video)
        proto = _MockProto()
        runner = TrackBRunner(video, touch, proto, utg, humanize=False, allow_mock_vlm=False)
        runner.settle.settle_s = 0.0
        res = runner.run_step("open_x", "Tap X")
        assert res.success is False
        assert "VLM not configured" in res.blocked_reason

        runner_mock = TrackBRunner(video, touch, proto, utg, humanize=False, allow_mock_vlm=True)
        runner_mock.settle.settle_s = 0.0
        goal_res = runner_mock.run_goal("Open display", max_steps=2)
        assert len(goal_res) == 2
        assert goal_res[0].success is True
    finally:
        utg.close()
        if os.path.exists(db_path):
            os.remove(db_path)


def test_dsh_go_plugin_has_no_hardcoded_local_paths() -> None:
    with open("dsh-go-plugin/lib/index.js", "r", encoding="utf-8") as f:
        js = f.read()
    assert "工作与学习" not in js
    assert "E:\\\\" not in js
    with open("dsh-skill/dt4v/SKILL.md", "r", encoding="utf-8") as f:
        sk = f.read()
    assert "工作与学习" not in sk


def test_runner_handles_vlm_exception_gracefully_and_input_action(tmp_path) -> None:
    from src.track_b.vlm_escalator import MockVLMBackend, VLMEscalator

    db_path = str(tmp_path / "utg_err.db")
    utg = SQLiteUTG(db_path)
    try:
        video = _StatefulMockVideo()
        touch = _StatefulMockTouch(video)
        proto = _MockProto()
        bad_vlm = VLMEscalator(
            l15_backend=MockVLMBackend(handler=lambda *a: "not-json"),
            l2_backend=MockVLMBackend(handler=lambda *a: "still-not-json"),
        )
        runner = TrackBRunner(video, touch, proto, utg, vlm=bad_vlm, humanize=False, allow_mock_vlm=True)
        runner.settle.settle_s = 0.0
        res = runner.run_step("bad_step", "Tap X")
        assert res.success is False
        assert "L2 VLM error" in res.blocked_reason

        res_in = runner.run_step("type_zh", "Type", explicit_action="input", explicit_text="你好", max_recovery_attempts=0)
        assert res_in.layer_used == "l1_rule"
        assert res_in.action_spec is not None and res_in.action_spec.text == "你好"
    finally:
        utg.close()


def test_detect_scrcpy_server_version_from_dex_and_pipe_without_cli(tmp_path, monkeypatch) -> None:
    import zipfile
    from src.l0_bus import scrcpy_pipe

    jar = tmp_path / "scrcpy-server"
    with zipfile.ZipFile(jar, "w") as zf:
        zf.writestr("classes.dex", b"prefix The server version (4.2.1) does not match the client ( suffix")

    monkeypatch.delenv("DT4V_SCRCPY_VERSION", raising=False)
    monkeypatch.setattr(scrcpy_pipe, "find_scrcpy_executable", lambda: "")
    assert detect_scrcpy_server_version(str(jar)) == "4.2.1"

    pipe = scrcpy_pipe.ScrcpyVideoPipe(server_path=str(jar))
    assert pipe.server_version == "4.2.1"
    assert pipe._proto_major == 4


def test_vlm_placeholder_api_key_rejected(monkeypatch) -> None:
    from src.common.env import is_vlm_env_configured

    monkeypatch.setenv("DT4V_L2_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("DT4V_L2_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("DT4V_L2_API_KEY", "sk-your-api-key")
    assert is_vlm_env_configured("DT4V_L2") is False

    monkeypatch.setenv("DT4V_L2_API_KEY", "sk-real-key-123456")
    assert is_vlm_env_configured("DT4V_L2") is True

    monkeypatch.setenv("DT4V_L15_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("DT4V_L15_MODEL", "qwen2.5-vl:7b")
    monkeypatch.setenv("DT4V_L15_API_KEY", "EMPTY")
    assert is_vlm_env_configured("DT4V_L15") is True


def test_cmd_probe_requires_decoder_and_guides_proot_loopback(monkeypatch, capsys) -> None:
    import json
    from src import cli
    from src.common.types import EnvProbeReport

    fake_rep = EnvProbeReport(
        python_version="3.10.12",
        adb_path="/usr/bin/adb",
        adb_version="Android Debug Bridge version 1.0.41",
        devices=["127.0.0.1:41234"],
        scrcpy_path="",
        scrcpy_version="5.0.1",
        scrcpy_server_path="/root/workspace/dt-4v/scrcpy-server",
        scrcpy_protocol_major=5,
        onnx_providers=["CPUExecutionProvider"],
        cuda_available=False,
    )
    fake_shizuku = {
        "on_android": True,
        "app_process_accessible": False,
        "rish_path": "",
        "rish_ready": False,
        "uid_info": "",
        "scrcpy_server_path": "/root/workspace/dt-4v/scrcpy-server",
        "pyav_available": False,
        "ffmpeg_path": "",
    }
    monkeypatch.setattr("src.l0_bus.scrcpy_pipe.probe_l0_environment", lambda: fake_rep)
    monkeypatch.setattr("src.l0_bus.shizuku_bus.probe_shizuku_environment", lambda: fake_shizuku)
    monkeypatch.setattr("src.l0_bus.factory.resolve_transport", lambda _m="auto": "adb")
    monkeypatch.setattr("src.l0_bus.protocol_bridge.AdbProtocolBridge.get_foreground_app", lambda self: type("FG", (), {"package": "com.android.settings", "activity": ".Settings"})())

    assert cli.cmd_probe() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["decoder_ready"] is False
    assert out["transport_ready"] is False

    fake_rep.devices = []
    assert cli.cmd_probe() == 0
    out2 = json.loads(capsys.readouterr().out)
    assert "setup_android_dsh.sh" in out2["setup_hint"]
    assert "127.0.0.1" in out2["setup_hint"]


def test_create_l0_bus_auto_selects_first_online_serial(monkeypatch) -> None:
    from src.l0_bus import factory

    monkeypatch.setattr(factory, "list_online_adb_devices", lambda: ["127.0.0.1:41234"])
    video, _touch, proto, mode = factory.create_l0_bus(transport="adb", serial=None)
    assert mode == "adb"
    assert video.serial == "127.0.0.1:41234"
    assert proto.serial == "127.0.0.1:41234"
