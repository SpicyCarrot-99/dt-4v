"""One-shot L0 bridge for the current chat agent; no VLM/provider is used.

Run with ``.venv/bin/python -m tools.agent_step --help``. Observe creates a
PNG and <PNG>.json single-use observation. Act accepts only tap/back/home.
The MODEL must classify visible content as sensitive before requesting an
act: SafetyGuard's package/keyword checks alone are incomplete (no OCR or
semantic analysis). Never use this bridge for sensitive or uncertain steps;
hand them to the human instead. There is deliberately no confirmation bypass.

A consumed marker is durable before injection, even if injection/verification
fails. Do NOT remove it or retry an unknown action. Verification 'observed'
means only a genuinely new frame was saved, NOT semantic action success.
Artifacts are local trusted files, not signed authorization credentials.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time
import uuid

import cv2
import numpy as np

from src.common.coords import NormPoint
from src.common.imaging import compute_phash64, hamming_distance
from src.common.types import ForegroundApp
from src.guardrails.safety import SafetyGuard
from src.l0_bus.factory import create_l0_bus
from src.l0_bus.protocol_bridge import is_valid_android_package

MAX_AGE_S = 90.0
MAX_PHASH_DISTANCE = 4
DISCLAIMER = (
    "Model must classify visible content as sensitive; SafetyGuard alone is "
    "incomplete. Hand sensitive/uncertain steps to a human. Observed is not success."
)


class StepError(Exception):
    """A non-secret, machine-readable rejection reason."""


def require(condition, code):
    if not condition:
        raise StepError(code)


def validate_frame(frame, guard):
    require(isinstance(frame, np.ndarray) and frame.dtype == np.uint8
            and frame.ndim == 3 and frame.shape[2] == 3
            and min(frame.shape[:2]) > 1, "invalid_frame")
    require(guard.check_frame(frame) is None, "black_frame")


def foreground(proto):
    fg = proto.get_foreground_app()
    require(is_valid_android_package(fg.package) and bool(fg.activity.strip())
            and fg.activity.lower() != "unknown", "unknown_foreground")
    return fg


def check_age(token):
    created = token.get("created_at")
    require(type(created) in (int, float) and math.isfinite(created), "invalid_observation")
    require(0 <= time.time() - created <= MAX_AGE_S, "stale_observation")


def read_observation(path, args, guard):
    require(not Path(str(path) + ".consumed").exists(), "observation_consumed")
    token = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(token, dict) and token.get("version") == 1, "invalid_observation")
    require(token.get("observation") == str(path), "observation_path_mismatch")
    require(token.get("transport") == args.transport
            and token.get("serial") == args.serial, "device_mismatch")
    check_age(token)
    image = Path(token["image"])
    require(image != path and image.is_absolute(), "invalid_observation")
    raw = image.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == token.get("image_sha256"), "image_hash_mismatch")
    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    validate_frame(frame, guard)
    require(list(frame.shape) == token.get("shape"), "shape_mismatch")
    fg = ForegroundApp(**token["foreground"])
    require(is_valid_android_package(fg.package) and bool(fg.activity.strip())
            and fg.activity.lower() != "unknown", "unknown_foreground")
    require(isinstance(token.get("token"), str) and bool(token["token"]), "invalid_observation")
    return token, frame, fg


def save_png(path, frame):
    require(path.suffix.lower() == ".png", "out_must_be_png")
    ok, encoded = cv2.imencode(".png", frame)
    require(ok, "image_save_failed")
    # Exclusive creation prevents accidentally replacing source evidence or outputs.
    with path.open("xb") as stream:
        stream.write(encoded.tobytes())
    raw = path.read_bytes()
    saved = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    require(saved is not None and np.array_equal(saved, frame), "image_save_failed")
    return hashlib.sha256(raw).hexdigest()


def consume(path, token):
    # O_EXCL via 'x' serializes competing actors. Keep the marker on ALL failures.
    with Path(str(path) + ".consumed").open("x", encoding="utf-8") as stream:
        json.dump({"token": token["token"], "consumed_at": time.time()}, stream)
        stream.flush()
        import os
        os.fsync(stream.fileno())


def fresh_frame(video, after_seq, after_time, timeout):
    """Reject cached frames, including frames decoded during injection."""
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        pkt = video.wait_for_frame(after_seq=after_seq,
                                   timeout=max(0.0, deadline - time.perf_counter()))
        if pkt is None:
            return None
        # A broken source returning the same packet must not spin or be trusted.
        if pkt.seq <= after_seq:
            return None
        after_seq = pkt.seq
        if math.isfinite(pkt.timestamp) and pkt.timestamp > after_time:
            return pkt
    return None


def execute(args):
    """Return JSON-ready evidence; at most one touch method is ever invoked."""
    result = {"command": args.command, "injected": False, "verification": "unknown",
              "foreground_before": None, "foreground_after": None,
              "image": None, "disclaimer": DISCLAIMER}
    video = None
    try:
        require(args.transport in ("adb", "shizuku"), "explicit_transport_required")
        require(args.transport != "adb" or bool(args.serial and args.serial.strip()),
                "explicit_adb_serial_required")
        require(math.isfinite(args.timeout) and 0 < args.timeout <= 10, "invalid_timeout")
        out = Path(args.out).resolve()
        require(out.suffix.lower() == ".png", "out_must_be_png")
        require(out.parent.is_dir() and not out.exists(), "output_unavailable")
        guard = SafetyGuard()
        observation = Path(str(out) + ".json")
        if args.command == "act":
            require(bool(args.description.strip()), "description_required")
            require(args.action in ("tap", "back", "home"), "unsupported_action")
            observation = Path(args.observation).resolve()
            token, source, expected_fg = read_observation(observation, args, guard)
            require(out != Path(token["image"]), "output_is_source")
            if args.action == "tap":
                h, w = source.shape[:2]
                require(type(args.x) is int and type(args.y) is int
                        and 0 <= args.x < w and 0 <= args.y < h, "coordinate_out_of_bounds")
                point = NormPoint.from_pixel(args.x, args.y, w, h)
            else:
                require(args.x is None and args.y is None, "coordinates_only_for_tap")
        else:
            require(not observation.exists()
                    and not Path(str(observation) + ".consumed").exists(), "output_unavailable")

        video, touch, proto, resolved = create_l0_bus(
            transport=args.transport, serial=args.serial, max_size=1280, max_fps=30)
        require(resolved == args.transport, "transport_mismatch")
        proto.cache_ttl_s = 0
        started = time.perf_counter()
        video.start()  # inside try/finally: stop is called even when start raises
        fg = foreground(proto)
        pkt = fresh_frame(video, 0, started, args.timeout)
        require(pkt is not None, "no_fresh_frame")
        validate_frame(pkt.frame, guard)
        require(foreground(proto) == fg, "foreground_changed")
        result["foreground_before"] = asdict(fg)
        if args.command == "observe":
            digest = save_png(out, pkt.frame)
            token = {"version": 1, "token": uuid.uuid4().hex,
                     "transport": resolved, "serial": args.serial,
                     "foreground": asdict(fg), "shape": list(pkt.frame.shape),
                     "created_at": time.time(), "image": str(out),
                     "image_sha256": digest, "observation": str(observation)}
            with observation.open("x", encoding="utf-8") as stream:
                json.dump(token, stream, indent=2)
            result.update(image=str(out), observation=str(observation),
                          verification="observed", foreground_after=asdict(fg))
        else:
            require(fg == expected_fg, "foreground_mismatch")
            require(pkt.frame.shape == source.shape, "shape_mismatch")
            require(video.get_resolution() == (source.shape[1], source.shape[0]),
                    "resolution_mismatch")
            # Home targets a fixed system key, not an element in the picture.
            # Streaming chat text may change while foreground stays unchanged.
            # Keep strict visual matching for coordinate taps and contextual Back.
            if args.action != "home":
                require(hamming_distance(compute_phash64(source), compute_phash64(pkt.frame))
                        <= MAX_PHASH_DISTANCE, "visual_mismatch")
            allowed, _ = guard.check_action(fg, args.description, confirm_callback=lambda _: False)
            require(allowed, "action_blocked")
            # Recheck age after connection/foreground queries before consuming/injecting.
            check_age(token)
            consume(observation, token)
            result["injected"] = None  # exception may follow a partial socket write
            if args.action == "tap":
                touch.tap(point, humanize=False)
            elif args.action == "back":
                touch.press_back()
            else:
                touch.press_home()
            result["injected"] = True
            completed = time.perf_counter()
            after = fresh_frame(video, pkt.seq, completed, args.timeout)
            result["foreground_after"] = asdict(foreground(proto))
            require(after is not None, "no_fresh_post_action_frame")
            validate_frame(after.frame, guard)
            save_png(out, after.frame)
            result.update(image=str(out), verification="observed")
    except StepError as exc:
        result["error"] = str(exc)
    except Exception:
        # Do not leak provider/device command output, file contents or exception text.
        result["error"] = "local_or_transport_error"
    finally:
        if video is not None:
            try:
                video.stop()
            except Exception:
                result["cleanup"] = "unknown"
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest="command", required=True)
    for name in ("observe", "act"):
        sub = commands.add_parser(name)
        sub.add_argument("--transport", choices=("adb", "shizuku"), required=True)
        sub.add_argument("--serial", help="Required explicit ADB serial; optional binding for Shizuku")
        sub.add_argument("--out", required=True, help="New PNG path (parent must exist)")
        sub.add_argument("--timeout", type=float, default=3.0, help="Frame wait seconds, >0 and <=10")
        if name == "act":
            sub.add_argument("action", choices=("tap", "back", "home"))
            sub.add_argument("--observation", required=True, help="Single-use observe JSON sidecar")
            sub.add_argument("--description", required=True, help="Truthful visible target/action description")
            sub.add_argument("--x", type=int, help="Tap X in observed PNG pixels")
            sub.add_argument("--y", type=int, help="Tap Y in observed PNG pixels")
    return p


def main(argv=None):
    result = execute(parser().parse_args(argv))
    print(json.dumps(result, ensure_ascii=False))
    return 2 if "error" in result else 0


if __name__ == "__main__":
    raise SystemExit(main())
