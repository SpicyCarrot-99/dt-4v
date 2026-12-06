# Android GUI Agent 轨迹蒸馏、软先验仲裁与众包 UTG 演化架构报告

> 来源：桌面端 Gemini Deep Research（`Hydrogen High` / `Deep research`，2026-12-06）

截至 2026 年底，针对无 Root Android 平台上“L1 SQLite UTG + 轻量外挂校准矩阵（`M_geo` / `16×24 W_grid` / `P_route`）+ 分层 VLM”双轨控制引擎，从众包及离线执行日志中蒸馏可泛化技能并实现“软引导不锁死”的最优技术路线，是构建 **步级条件激活 + 参数化技能卡（Skill Cards）+ 证伪门控（Falsification-Gated）演化** 的三轨协同系统。

- **L1 精确掩码反射**：仅承接经 16×24 空间静默掩码过滤且满足保守置信度下界（`P_route >= 0.70`, `n_eff >= 10`）的静态导航（`STATIC_NAV`）与确定性槽位反射（`SLOT_TYPE`），禁止 `PARAM_DYNAMIC` 与可变状态元素（`is_mse = 1`）。
- **L2 可证伪软先验引导**：将离线多实例归纳（`n_min >= 2`）的推进状态摘要（TAM）、可观测前提与避坑提示编译为 **Hypothesis–Condition–Fallback** 三元组注入分层 VLM，强制模型在动作前先输出布尔自检字段 `hint_applicable`。
- **L3 自由探索与稀疏重置**：任何 L1 误触发后立即施加会话级 `L1_SESSION_LOCKED` 锁出；连续 2 步停滞或检测到 `A-B-A` 死循环时触发 `RECOVERY_RESET`（稀疏上下文重置），剥离陈旧历史截图，仅保留 TAM 进度卡 + 最新截图 + 近两步失败黑名单（上限 3 次重置）。
- **五重抗污染回写机制**：端侧只追加脱敏 `trace_staging`（剥离 PII，替换为 `{phone_slot}` / `{email_slot}` / `{query_slot}` / `{secret_slot}`）→ 步级 DAG 截断与环路剪枝 → 14 天半衰期 + `min(Wilson95_LCB, Beta(1,2)_LCB90)` 双保守下界 → 多实例共识（`n_min >= 2`）→ FGSE 三集证伪门控 + MDL 压缩（`ρ = 0.9`，单桶上限 500 节点）。
