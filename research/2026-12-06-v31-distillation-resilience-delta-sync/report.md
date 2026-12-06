# DT-4V v3.1 Research & Architecture Spec

- **Date**: 2026-12-06
- **Baseline**: `1f4d7c0` (DT-4V v3.0, 126 passed, 500-Node Hot Path P95 = 2.199ms)
- **Research Mode**: Codebase Audit + Web Research (`search_web` without pulling up `Gemini.exe`)

## 1. Identified v3.0 Gaps
1. **Placeholder FGSE in `src/track_b/distiller.py`**: `run_offline_distillation()` passed hardcoded `[True], [False], [False]` to `fgse_evaluate_candidate()`.
2. **Same-Activity Multi-Intent Collision**: `induce_skill_cards()` bucketed strictly by `(package, activity)`, causing distinct workflows on `com.android.settings/.Settings` (e.g., Bluetooth vs Display) to collide.
3. **Unenforced 500-Node Bucket Cap**: `max_nodes_per_bucket=500` only limited trace reads, without deactivating excess `states` rows in SQLite (`is_active=0`).
4. **L0 Transport Fragility**: `ScrcpyVideoPipe._read_loop()` exited permanently on transient socket EOF; `AdbProtocolBridge` lacked `is_screen_on()` and `get_safe_area_insets()`.
5. **Full-Tree Sync & Lack of Closed-Loop Replay Benchmark**: `tree_ops.py` lacked incremental `since_ts` delta bundles with SHA-256 verification and SQLite `SAVEPOINT` atomic rollback; no `bench/eval_replay.py` existed to measure VLM call reduction.
6. **DSH Plugin Parity**: `dsh-go-plugin/lib/index.js` lacked `--strict-l1` toggle, `Base Explore` / `Distill Skills` actions, and seed manifest exclusion from Preset Flows.

## 2. v3.1 Design Pillars
1. **Real FGSE + Intent-Clustered Distillation + `<= 500` Bucket Pruning**:
   - Cluster traces by `(package, activity, intent_cluster)` using normalized step action/intent tokens.
   - Evaluate `transfer_cases`, `falsification_cases`, and `regression_cases` directly from held-out/failed traces and existing certified SkillCards.
   - Enforce `prune_inactive_states(max_nodes_per_bucket=500)` and filter `COALESCE(is_active, 1) = 1` in `match_state_detailed()`.
2. **L0 Transport Resilience**:
   - Opt-in `auto_reconnect=False` with exponential backoff (`max_reconnect_attempts=3`, `reconnect_backoff_s=0.5`, `reconnect_count` telemetry) in `ScrcpyVideoPipe`.
   - `parse_screen_on_from_dumpsys` / `is_screen_on()` and `parse_safe_insets_from_dumpsys` / `get_safe_area_insets()` in `AdbProtocolBridge`.
3. **Atomic Incremental Delta Bundles & Replay Evaluation**:
   - `export_delta_bundle` (`since_ts`, canonical SHA-256 `checksum`) and `apply_delta_bundle` (`hmac.compare_digest` + SQLite `SAVEPOINT` atomic rollback).
   - `bench/eval_replay.py` measuring `vlm_reduction_pct >= 40.0` and `v31_success_rate >= baseline_success_rate`.
4. **CLI & DSH Plugin v3.1 Parity**:
   - `dt4v tree export-delta` & `dt4v tree apply-delta` in `src/cli.py`.
   - `strictL1`, `runExplore`, `runDistill`, `isSeedManifestYaml` in `dsh-go-plugin/lib/index.js` (respecting `<= 4` items per `actions` group), `pyproject.toml` `3.1.0`, and dual-OS CI smoke coverage.
