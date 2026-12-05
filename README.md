# DT-4V: Dual-Track 4-Layer Android Vision Control Engine

Windows PC 宿主机驱动 Android 的超低延迟视觉操控引擎（Python CLI + `run.bat`）。

## 架构概览
- **L0 总线 (`src/l0_bus/`)**：无头 `scrcpy-server`（兼容 v2/v3/v4/v5）+ `PyAV` 解码 H.264 到 `LatestFrameRingBuffer`（Latest-Frame-Wins）；控制 Socket 32B 触控注入（支持 `humanize`）；ADB Intent 短路与前台包名探测。
- **切轨仲裁 (`src/arbitrator.py`)**：基于前台包名 + 8×12 区块差异熵，零模型开销在 Track A / Track B 间切轨。
- **Track A (`src/track_a/`)**：20–30Hz 实时像素闭环（静态 ROI + OpenCV 模板匹配 / YOLOv11n ONNX）。
- **Track B (`src/track_b/`)**：8×12 区块静默检测（自动屏蔽动画/轮播）→ `Intent -> L1 SQLite UTG / 局部 ROI OCR -> L1.5 本地 VLM -> L2 云端 VLM`（支持 1/2 放大二次精定位、纠偏自动回写 UTG）。
- **护栏 (`src/guardrails/`)**：`FLAG_SECURE` 黑屏方差硬熔断、银行/支付红区与敏感动作人工确认、长度 8 环形日志 `A->B->A` 震荡与无响应拉黑。

## 手机端准备（真机联调）
1. 手机开启 **USB 调试**。
2. **小米 / HyperOS / OPPO / vivo** 设备若需注入触控点击，必须在开发者选项中同时开启 **“USB 调试（安全设置）”**（允许通过 USB 模拟点击）。
3. 电脑安装 `scrcpy`：`winget install Genymobile.scrcpy`。

## 常用命令
```powershell
# 环境与设备探测
.venv\Scripts\python.exe -m src.cli probe

# 运行 5 步系统设置浏览流程（离线 / 真机）
.venv\Scripts\python.exe -m src.cli run-flow flows\demo_settings.yaml --mock
.venv\Scripts\python.exe -m src.cli run-flow flows\demo_settings.yaml

# 实时 ROI 截图工具 / 压测 / 单元测试
.venv\Scripts\python.exe tools\crop_roi.py --live --out roi_template.png
.venv\Scripts\python.exe bench\bench_latency.py
.venv\Scripts\pytest.exe tests\ -v
```
