---
name: dt4v
description: 通过 DT-4V（双轨四层超低延迟 Android 视觉操控引擎）操控已连接的 Android 手机：探测设备与 scrcpy/Shizuku 状态、抓取实时手机画面、运行自然语言指令或 YAML 自动化流程、启动 Track A 实时像素闭环或性能压测。触发词：控手机、DT-4V、Android 操控、抓手机屏、手机设置流程、scrcpy、shizuku、track-a、run-flow。
---

# DT-4V 手机视觉操控技能

- **项目目录**：优先在当前仓库根目录（如 Windows 下项目目录、DSH 容器 `/root/workspace/dt-4v` 或 Termux `~/dt-4v`）执行。
- **Python 解释器**：若存在 `.venv`，优先使用 `.venv/Scripts/python.exe`（Windows）或 `.venv/bin/python`（Linux/Android）；否则使用 `python3` / `python`。

## 1. 常用命令
- **探测设备 / scrcpy / Shizuku / 缺失依赖诊断**：
  ```bash
  python3 -m src.cli probe
  ```
- **执行自然语言指令**：
  ```bash
  python3 -m src.cli do "打开显示与亮度"
  ```
- **运行 YAML 流程（先 `--mock` 演练，再连真机）**：
  ```bash
  python3 -m src.cli run-flow flows/demo_settings.yaml --mock
  python3 -m src.cli run-flow flows/demo_settings.yaml
  ```
- **抓取一帧实时手机画面（零 screencap）**：
  ```bash
  python3 -m src.cli snapshot --out snapshot.png
  ```
- **启动 Track A 实时像素闭环 / 通用策略 / 双轨自动切轨 / Shell 状态与重置 / 压测 / 单测**：
  ```bash
  python3 -m src.cli track-a --policy flows/track_a_policy.example.yaml --hz 25
  python3 -m src.cli track-a --template roi_template.png --hz 25
  python3 -m src.cli auto --flow flows/demo_settings.yaml
  python3 -m src.cli auto --goal "打开显示与亮度" --trace-dir traces/latest
  python3 -m src.cli shell status
  python3 -m src.cli shell reset --all
  python3 -m src.cli shell export --out shell_memory.json
  python3 -m src.cli shell import --in shell_memory.json
  python3 -m src.cli explore --seeds flows/base_seeds.example.yaml --rounds 3 --out-bundle base_snapshot.json --out-md base_summary.md
  python3 -m src.cli tree status
  python3 -m src.cli tree merge --in base_snapshot.json
  python3 -m src.cli tree summarize --out-md main_summary.md
  python3 -m src.cli tree distill --db dt4v_utg.db
  python3 -m src.cli tree skills --db dt4v_utg.db
  python3 -m src.cli do "打开显示与亮度" --strict-l1
  python3 tools/crop_roi.py --live --detect-hsv --export-policy flows/my_policy.yaml
  python3 bench/bench_latency.py
  pytest tests/ -v
  ```

## 2. 手机端脱机模式（免电脑：DSH proot Ubuntu / Termux）
- **DSH proot Ubuntu（无 `/system/bin/app_process`）**：运行 `bash scripts/setup_android_dsh.sh`，手机连 Wi-Fi 并开启「无线调试」（小米/HyperOS 同步开启「USB 调试（安全设置）」），分屏执行 `adb pair 127.0.0.1:<配对端口> <6位码>` 与 `adb connect 127.0.0.1:<连接端口>`（注意配对端口与连接端口不同）。
- **Termux（可访问 `app_process`）**：在 Shizuku App 导出 `rish` 与 `rish_shizuku.dex` 到 `$PREFIX/bin/` 并设置 `DT4V_SCRCPY_SERVER`，使用 `--transport shizuku` 直连 `AF_UNIX`。

## 3. 安全与使用规矩
1. **红区与隐私保护**：严禁在微信聊天页、银行/支付 App 中未经用户确认注入点击；操作前先通过 `Intent` 切到目标页面或向用户确认。
2. **VLM 配置**：实机未配置 `.env` 中的 `DT4V_L15_*` 或 `DT4V_L2_*` 时，引擎会安全拦截而非盲点 `(500, 500)`。
3. **小米 / HyperOS 设备**：无论 ADB 还是 Shizuku，均需在开发者选项开启「USB 调试（安全设置）」。
4. **Shell-Main 在线校准（`src/shell/`）**：Track B 自动启用 `M_geo` 仿射校准与 `16×24 W_grid` 网格避坑（随 `dt4v_utg.db` 持久化，自动识别 `app_version` 与 `device_id` 实现版本/设备隔离与 14 天半衰期衰减；可通过 `python3 -m src.cli shell status` / `shell reset --all` 查看或重置）。
5. **v2.1 在线路由**：Shell-Main 的 P_route 会按 package/activity 学习 L1.5 成功率并自动跳过长期失败层（每 8 次探测一次）；L1 UTG 边连续失败 3 次自动降级，成功后恢复。
