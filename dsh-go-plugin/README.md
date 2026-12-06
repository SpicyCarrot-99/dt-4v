# dsh-go-plugin-local-dt4v (`local-dt4v`)

在 **dsh-go** 手机 App 内通过原生面板与胶囊直接驱动 **DT-4V**（探测设备、运行 YAML 流程、Track A 策略、Shell 校准状态/重置、抓帧自检、延迟压测）。

## v2.1 引擎能力（面板背后）
- **`P_route` 在线分层路由**：Shell-Main 按 package/activity/tier 学习 L1.5 成功率，长期失败则跳过 L1.5 直达 L2（每 8 次探测一次），14 天衰减、`app_version` 变更重置；`Shell 状态` 会显示 `route_count`。
- **UTG 连续失败自动降级**：L1 边连续失败 3 次后不再命中，成功或重新写入后恢复。
- **记忆迁移**：CLI `shell export --out FILE` / `shell import --in FILE`。
- **策略生成**：`tools/crop_roi.py --detect-hsv --export-policy out.yaml` 生成可在「Track A 策略」下拉中选用的 YAML。

## 面板功能
- **主面板**：设备探测（`probe`）、自然语言指令（`do`）、预设流程选择（自动过滤 Track A 策略 YAML）与执行（`run-flow`）、任务停止。
- **高级设置与工具**：
  - 传输通道（`auto` / `adb` / `shizuku`）、ADB 序列号、DT-4V 目录、离线 Mock、拟人偏移（`humanize`）、**步骤留痕（输出到 `traces/latest`）**、**严格 L1 保守门控 (`--strict-l1`)**。
  - **Base 探索**（`explore`）、**离线蒸馏**（`tree distill`）与 **对话接管**（通过协议允许的 `insert` 将受保护的 `tools.agent_step` 单步桥指令放入输入框，不自动发送、不索要额外模型 Key）。
  - **Track A 策略 (YAML)** 下拉选择与 **运行 Track A 策略**（`track-a --policy`）。
  - **Shell 状态**（`shell status`）与 **探测设备**（`probe`）均采用桥协议允许的 `patch` 异步更新视图（无违规 `refresh`）。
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
