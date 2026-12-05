# DT-4V: Dual-Track 4-Layer Android Vision Control Engine

超低延迟双轨四层 Android 视觉操控引擎，支持 **Windows PC (ADB)** 与 **手机端脱机 (Shizuku `rish` + `AF_UNIX`)** 双通道，并提供 **DSH Skill** 与 **`dsh-go` 原生插件**。

## 架构概览
- **L0 总线 (`src/l0_bus/`)**：
  - `ScrcpyVideoPipe` / `ShizukuScrcpyPipe`：无头 `scrcpy-server`（自动探测版本，兼容 v2/v3/v4/v5）+ `PyAV` / `ffmpeg` 解码 H.264 到 `LatestFrameRingBuffer`（Latest-Frame-Wins）。
  - `ScrcpyTouchInjector`：控制 Socket 32B 触控封包注入（支持 `humanize` ±3px + 30~60ms）。
  - `AdbProtocolBridge` / `ShizukuProtocolBridge`：Intent 短路与轻量前台包名探测（兼容 Android 17）。
- **切轨仲裁 (`src/arbitrator.py`)**：基于前台包名 + 8×12 区块差异熵，零模型开销在 Track A / Track B 间切轨。
- **Track A (`src/track_a/`)**：20–30Hz 实时像素闭环（静态 ROI + OpenCV 模板匹配 / YOLOv11n ONNX 优先 CUDA）。
- **Track B (`src/track_b/`)**：8×12 区块静默检测（自动屏蔽动画/轮播）→ `Intent -> L1 SQLite UTG / 局部 ROI OCR -> L1.5 本地 VLM -> L2 云端 VLM`（支持 1/2 放大二次精定位、纠偏自动回写 UTG）。
- **护栏 (`src/guardrails/`)**：`FLAG_SECURE` 黑屏方差硬熔断、银行/支付红区与敏感动作人工确认、长度 8 环形日志 `A->B->A` 震荡与无响应拉黑。

## 快速开始（Windows PowerShell）
```powershell
# 1. 创建虚拟环境并安装依赖（或直接双击 .\run.bat）
uv venv .venv --python 3.10
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# 2. 配置视觉模型（复制 .env.example 为 .env 并填入 API Key；引擎会自动加载 .env）
Copy-Item .env.example .env

# 3. 探测设备、scrcpy 与 VLM 状态
.\.venv\Scripts\python.exe -m src.cli probe

# 4. 运行自然语言指令或 YAML 流程
.\.venv\Scripts\python.exe -m src.cli do "打开显示与亮度" --mock
.\.venv\Scripts\python.exe -m src.cli run-flow flows\demo_settings.yaml
```

## 手机端脱机模式（Shizuku，无需电脑）
1. 在手机 Shizuku App 通过无线调试启动服务，点「在终端应用中使用 → 导出文件」，将 `rish` 与 `rish_shizuku.dex` 放到 `$PREFIX/bin/` 或 `~/.dsh/bin/` 并 `chmod +x rish`。
2. 在 Termux 安装基础依赖并运行自检：
   ```bash
   pkg install python python-numpy opencv-python ffmpeg -y
   pip install -r requirements-android.txt
   sh scripts/setup_shizuku_android.sh
   ```
3. 脱机运行：
   ```bash
   python -m src.cli run-flow flows/demo_settings.yaml --transport shizuku
   ```

## `dsh-go` 集成与常用命令
- **DSH Skill**：`dsh-skill/dt4v/SKILL.md`
- **`dsh-go` 原生插件**：`dsh-go-plugin/`（详见 `dsh-go-plugin/README.md`）
- **常用工具与测试**：
  ```powershell
  .\.venv\Scripts\python.exe tools\crop_roi.py --live --out roi_template.png
  .\.venv\Scripts\python.exe bench\bench_latency.py
  .\.venv\Scripts\pytest.exe tests\ -v
  ```

> **小米 / HyperOS / OPPO / vivo 注意事项**：无论使用 ADB 还是 Shizuku，均需在开发者选项开启 **“USB 调试（安全设置）”**，否则系统会拦截模拟点击。
