# dsh-go-plugin-local-dt4v (`local-dt4v`)

在 **dsh-go** 手机 App 内通过原生面板与胶囊直接驱动 **DT-4V**（探测设备、运行 YAML 流程、抓帧自检、延迟压测）。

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
