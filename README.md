# DT-4V: Dual-Track 4-Layer Android Vision Control Engine

超低延迟双轨四层 Android 视觉操控引擎，支持 **Windows PC (ADB)** 与 **手机端脱机 (Shizuku `rish` + `AF_UNIX`)** 双通道，并提供 **DSH Skill** 与 **`dsh-go` 原生插件**。

## 架构概览
- **L0 总线 (`src/l0_bus/`)**：
  - `ScrcpyVideoPipe` / `ShizukuScrcpyPipe`：无头 `scrcpy-server`（自动探测版本，兼容 v2/v3/v4/v5）+ `PyAV` / `ffmpeg` 解码 H.264 到 `LatestFrameRingBuffer`（Latest-Frame-Wins）。
  - `ScrcpyTouchInjector`：控制 Socket 32B 触控封包注入（支持 `humanize` ±3px + 30~60ms）。
  - `AdbProtocolBridge` / `ShizukuProtocolBridge`：Intent 短路与轻量前台包名探测（兼容 Android 17）。
- **切轨仲裁 (`src/arbitrator.py`)**：基于前台包名 + 8×12 区块差异熵，零模型开销在 Track A / Track B 间切轨。
- **Track A (`src/track_a/`)**：20–30Hz 实时像素闭环（静态 ROI + OpenCV 模板匹配 / YOLOv11n ONNX 优先 CUDA），支持声明式多规则策略（`--policy flows/track_a_policy.example.yaml`：优先级、前置存在/缺失条件、HSV 状态、边沿触发防死点、`tap`/`swipe`/`back`/`stop`）。
- **Track B (`src/track_b/`) + Shell-Main (`src/shell/`)**：8×12 区块静默检测（自动屏蔽动画/轮播）→ `Intent -> L1 SQLite UTG / 局部 ROI OCR -> L1.5 本地 VLM -> L2 云端 VLM`，外挂纯 NumPy + SQLite 壳主在线校准层（`M_geo` 2×3 仿射校准 + `16×24 W_grid` 状态网格奖惩，`< 5ms` 附加延迟、自动识别 `app_version` / `device_id` 实现版本与设备隔离、14 天半衰期衰减、零梯度重训）。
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

### 明确校验导航终点（可选）

只有在预期终点是**某个独立 Android Activity** 时，才给 YAML 步骤加 `expected_foreground`。
例如以下仅为形状示例；请使用目标设备实际可观察的组件名，不要假定不同厂商设置页相同：

```yaml
steps:
  - id: return_to_home
    action: back
    expected_foreground: {package: com.example.demo, activity: .Home}
```

两个字段都是区分大小写的精确匹配。校验只承诺“校验时指定窗口获得焦点”，不承诺动作造成了跳转，也不证明同一 Activity 内的选项、对话框或业务操作已经完成。显式校验会重新读取系统焦点，不接受缓存、仅有后台 resumed Activity、歧义焦点或仅画面变化。证据缺失、未命中或安全拦截会停止流程，不重试这个动作；`run-flow` 对未验证的必需目标返回非零。不把这类观测写成动作有效性的训练数据。旧流程保持原有行为；`foreground_goal=unspecified` 的 `success` 是进度信号，**不是目标已验证**。模拟输出不是设备证据。

## 手机端脱机模式（免电脑：DSH proot Ubuntu / Termux）

### 方式 A：DSH proot Ubuntu（推荐：一键装机 + 无线调试回环 ADB）
DSH proot 容器内无法直接访问 `/system/bin/app_process`，请使用本机无线调试回环 ADB：
1. 在 DSH 终端运行一键装机（自动安装 `adb`/`ffmpeg`、下载 `scrcpy-server`、生成 `.env` 模板）：
   ```bash
   bash scripts/setup_android_dsh.sh
   ```
2. 手机连接 **Wi-Fi**，开启「开发者选项 → 无线调试」（小米/HyperOS 同步开启 **「USB 调试（安全设置）」**），与 DSH 分屏：
   - 首次配对（仅一次，用「使用配对码配对设备」弹窗内的配对端口）：`adb pair 127.0.0.1:<配对端口> <6位配对码>`
   - 建立连接（用「无线调试」主界面的连接端口，与配对端口不同）：`adb connect 127.0.0.1:<连接端口>`
3. 编辑 `.env` 取消注释并填入 `DT4V_L2_*` API Key，运行 `.venv/bin/python -m src.cli probe` 确认 `transport_ready: true`。

### 方式 B：Termux（Shizuku `rish`）
1. 在手机 Shizuku App 通过无线调试启动服务，点「在终端应用中使用 → 导出文件」，将 `rish` 与 `rish_shizuku.dex` 放到 `$PREFIX/bin/` 并 `chmod +x rish`。
2. 在 Termux 安装基础依赖并运行自检：
   ```bash
   pkg install python python-numpy opencv-python ffmpeg android-tools -y
   pip install -r requirements-android.txt
   sh scripts/setup_shizuku_android.sh
   ```
3. 脱机运行：
   ```bash
   python -m src.cli run-flow flows/demo_settings.yaml --transport shizuku
   ```

## `dsh-go` 集成与常用命令
- **DSH Skill**：`dsh-skill/dt4v/SKILL.md`
- **`dsh-go` 原生插件**：`dsh-go-plugin/`（详见 `dsh-go-plugin/README.md`），支持预设流程与 Track A 策略分离选择、`运行 Track A 策略`、`Shell 状态` 查询及二次确认 `重置 Shell`。
- **v3.1 韧性自愈与增量同步**：`scrcpy` 断流指数退避重连、屏幕唤醒/安全区解析、不活跃状态裁剪（`prune_inactive_states`）、带 SHA-256 校验与 `SAVEPOINT` 原子回滚的增量包（`tree export-delta` / `tree apply-delta`），以及离线闭环回放评估（`bench/eval_replay.py`）。
- **v3.0 掩码 UTG、Skill Cards 与严格门禁**：384-bit 静态掩码抗动态信息流、`wilson95_lcb`/`beta_lcb90` 保守路由、`tree distill` / `tree skills` 离线蒸馏与 FGSE 认证 Soft Priors、以及 `--strict-l1` 严格反射门禁。
- **v2.3 Base 探索与主树归并**：支持 `explore` 多轮自动构建 Base UTG + Shell bundle，以及 `tree status|export|merge|summarize` 跨设备/多轮贡献合并与 Markdown 经验总结。
- **v2.2 手势扩展与留痕**：支持 `long_press` / `home` / `enter` / `keyevent` / `wait` 动作，修复 `ActionType.DONE` 提前结束与跨目标 UTG 隔离；`do` / `run-flow` / `auto --goal` 支持 `--trace-dir` 输出每步 JSONL 与标注缩略图。复用同一目录时，新步骤追加到 `trace.jsonl`，不会覆盖旧缩略图；请按记录中的 `before_image` / `after_image` 文件名回看。
- **v2.1 在线路由与自愈**：Shell-Main 新增 `P_route` 分层在线路由（按 package/activity/tier 统计 Beta 成功率，14 天衰减、`app_version` 变更重置，L1.5 长期失败时直接跳过并每 8 次探测一次）；L1 UTG 边连续失败 3 次自动降级；记忆可通过 `shell export` / `shell import` 迁移；`tools/crop_roi.py --detect-hsv --export-policy` 可从截图 ROI 自动生成 Track A 策略 YAML。
- **v2.0 Shell CLI 与常用工具**：
  ```powershell
  .\.venv\Scripts\python.exe -m src.cli shell export --out shell_memory.json
  .\.venv\Scripts\python.exe -m src.cli shell import --in shell_memory.json
  .\.venv\Scripts\python.exe -m src.cli explore --seeds flows\base_seeds.example.yaml --rounds 3 --out-bundle base_snapshot.json --out-md base_summary.md
  .\.venv\Scripts\python.exe -m src.cli tree merge --in base_snapshot.json
  .\.venv\Scripts\python.exe -m src.cli tree summarize --out-md main_summary.md
  .\.venv\Scripts\python.exe -m src.cli tree distill --db dt4v_utg.db
  .\.venv\Scripts\python.exe -m src.cli tree skills --db dt4v_utg.db
  .\.venv\Scripts\python.exe -m src.cli do "打开设置" --strict-l1
  .\.venv\Scripts\python.exe -m src.cli tree export-delta --out delta.json --since-ts 0
  .\.venv\Scripts\python.exe -m src.cli tree apply-delta --in delta.json
  .\.venv\Scripts\python.exe bench\eval_replay.py
  .\.venv\Scripts\python.exe tools\crop_roi.py --live --detect-hsv --export-policy flows\my_policy.yaml
  .\.venv\Scripts\python.exe -m src.cli shell status
  .\.venv\Scripts\python.exe -m src.cli shell reset --all
  .\.venv\Scripts\python.exe tools\crop_roi.py --live --out roi_template.png
  .\.venv\Scripts\python.exe bench\bench_latency.py
  .\.venv\Scripts\pytest.exe tests\ -v
  ```

> **小米 / HyperOS / OPPO / vivo 注意事项**：无论使用 ADB 还是 Shizuku，均需在开发者选项开启 **“USB 调试（安全设置）”**，否则系统会拦截模拟点击。

## 共同作者 (Co-Authors)
- [SpicyCarrot-99](https://github.com/SpicyCarrot-99)
- [LLLunar (@IIIunar)](https://github.com/IIIunar)
