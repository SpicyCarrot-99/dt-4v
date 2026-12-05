# dsh-go-plugin-local-dt4v (`local-dt4v`)

在 **dsh-go** 手机 App 内通过原生面板与胶囊直接驱动 **DT-4V**（探测设备、运行 YAML 流程、Track A 策略、Shell 校准状态/重置、抓帧自检、延迟压测）。

## 面板功能
- **主面板**：设备探测（`probe`）、自然语言指令（`do`）、预设流程选择（自动过滤 Track A 策略 YAML）与执行（`run-flow`）、任务停止。
- **高级设置与工具**：
  - 传输通道（`auto` / `adb` / `shizuku`）、ADB 序列号、DT-4V 目录、离线 Mock、拟人偏移（`humanize`）。
  - **Track A 策略 (YAML)** 下拉选择与 **运行 Track A 策略**（`track-a --policy`）。
  - **Shell 状态**（`shell status`）查看 v2.0 Shell-Main 校准记忆条数与状态。
  - **重置 Shell**（`shell reset --all`）需点击上方「确认放行敏感操作」二次确认后执行。
  - 抓帧自检（`snapshot`）、延迟压测（`bench/bench_latency.py`）、复制日志、放输入框。

## 安装步骤
1. 将本目录复制到 `${DSH_HOME:-~/.dsh}/dsh-go/plugins/local-dt4v`。
2. 自查插件清单与视图：
   ```powershell
   node "$env:USERPROFILE\.dsh\skills\dsh-go-plugin\kit\bin\check.mjs" "$env:USERPROFILE\.dsh\dsh-go\plugins\local-dt4v" --load
   ```
3. 注册到 DSH `web` profile 并重启 DSH 引擎：
   ```powershell
   dsh plugin --profile web add "$env:USERPROFILE\.dsh\dsh-go\plugins\local-dt4v"
   ```
