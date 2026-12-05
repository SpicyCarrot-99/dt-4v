---
name: dt4v
description: 通过 DT-4V（双轨四层超低延迟 Android 视觉操控引擎）操控已连接的 Android 手机：探测设备与 scrcpy 状态、抓取实时手机画面、运行 YAML 自动化流程、启动 Track A 实时像素闭环或性能压测。触发词：控手机、DT-4V、Android 操控、抓手机屏、手机设置流程、scrcpy、track-a、run-flow。
---

# DT-4V 手机视觉操控技能

本机项目目录：`E:\gemini\工作与学习\dt-4v`  
Python 解释器：`E:\gemini\工作与学习\dt-4v\.venv\Scripts\python.exe`

## 常用命令（在 `E:\gemini\工作与学习\dt-4v` 下执行）

- **探测手机 / scrcpy / VLM 状态**：
  ```powershell
  .\.venv\Scripts\python.exe -m src.cli probe
  ```
- **抓取一帧实时手机画面（零 screencap）**：
  ```powershell
  .\.venv\Scripts\python.exe -m src.cli snapshot --out snapshot.png
  ```
- **运行 YAML 流程（先离线 `--mock` 演练，再连真机）**：
  ```powershell
  .\.venv\Scripts\python.exe -m src.cli run-flow flows\demo_settings.yaml --mock
  .\.venv\Scripts\python.exe -m src.cli run-flow flows\demo_settings.yaml
  ```
- **启动 Track A 实时像素闭环 / 双轨自动切轨**：
  ```powershell
  .\.venv\Scripts\python.exe -m src.cli track-a --template roi_template.png --hz 25
  .\.venv\Scripts\python.exe -m src.cli auto --flow flows\demo_settings.yaml
  ```
- **运行单元测试与延迟压测**：
  ```powershell
  .\.venv\Scripts\pytest.exe tests\ -v
  .\.venv\Scripts\python.exe bench\bench_latency.py
  ```

## 安全与使用规矩
1. **红区与隐私保护**：严禁在微信聊天页、银行/支付 App 中未经用户确认注入点击；操作前先通过 `Intent` 切到目标页面或向用户确认。
2. **无线 ADB 提示**：若需拔线在手机端 `dsh-go` 遥控，先插线执行 `adb tcpip 5555` 与 `adb connect <手机IP>:5555`。
3. **小米 / HyperOS 设备**：需在开发者选项开启「USB 调试（安全设置）」以允许模拟点击。
