---
name: dt4v
description: 通过 DT-4V（双轨四层超低延迟 Android 视觉操控引擎）操控已连接的 Android 手机：探测设备与 scrcpy/Shizuku 状态、抓取实时手机画面、运行自然语言指令或 YAML 自动化流程、启动 Track A 实时像素闭环或性能压测。触发词：控手机、DT-4V、Android 操控、抓手机屏、手机设置流程、scrcpy、shizuku、track-a、run-flow。
---

# DT-4V 手机视觉操控技能

本机项目目录：`E:\gemini\工作与学习\dt-4v`  
Python 解释器：`E:\gemini\工作与学习\dt-4v\.venv\Scripts\python.exe`

## 1. 常用命令（在 `E:\gemini\工作与学习\dt-4v` 下执行）
- **探测设备 / scrcpy / Shizuku / VLM 状态**：
  ```powershell
  .\.venv\Scripts\python.exe -m src.cli probe
  ```
- **执行自然语言指令**：
  ```powershell
  .\.venv\Scripts\python.exe -m src.cli do "打开显示与亮度"
  ```
- **运行 YAML 流程（先 `--mock` 演练，再连真机）**：
  ```powershell
  .\.venv\Scripts\python.exe -m src.cli run-flow flows\demo_settings.yaml --mock
  .\.venv\Scripts\python.exe -m src.cli run-flow flows\demo_settings.yaml
  ```
- **抓取一帧实时手机画面（零 screencap）**：
  ```powershell
  .\.venv\Scripts\python.exe -m src.cli snapshot --out snapshot.png
  ```
- **启动 Track A 实时像素闭环 / 双轨自动切轨 / 压测 / 单测**：
  ```powershell
  .\.venv\Scripts\python.exe -m src.cli track-a --template roi_template.png --hz 25
  .\.venv\Scripts\python.exe -m src.cli auto --flow flows\demo_settings.yaml
  .\.venv\Scripts\python.exe bench\bench_latency.py
  .\.venv\Scripts\pytest.exe tests\ -v
  ```

## 2. 手机端脱机模式（Shizuku，无需电脑）
- 在 Shizuku App 导出 `rish` 与 `rish_shizuku.dex` 到手机 `$PREFIX/bin/` 或 `~/.dsh/bin/`，并设置 `DT4V_SCRCPY_SERVER`。
- 使用 `--transport shizuku`（或 `--transport auto` 自动识别）即可本机直连 `AF_UNIX` 抽象套接字控制本机：
  ```bash
  python -m src.cli probe
  python -m src.cli run-flow flows/demo_settings.yaml --transport shizuku
  ```

## 3. 安全与使用规矩
1. **红区与隐私保护**：严禁在微信聊天页、银行/支付 App 中未经用户确认注入点击；操作前先通过 `Intent` 切到目标页面或向用户确认。
2. **VLM 配置**：实机未配置 `.env` 中的 `DT4V_L15_*` 或 `DT4V_L2_*` 时，引擎会安全拦截而非盲点 `(500, 500)`。
3. **小米 / HyperOS 设备**：无论 ADB 还是 Shizuku，均需在开发者选项开启「USB 调试（安全设置）」。
