// local-dt4v: dsh-go native plugin for DT-4V Android Vision Control Engine.
import { execFile, spawn } from 'node:child_process'
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const HERE = dirname(fileURLToPath(import.meta.url))
const STATE_DIR = join(HERE, '..', 'state')
const STATE_PATH = join(STATE_DIR, 'settings.json')

const DEFAULT_FLOW = 'flows/demo_settings.yaml'
const DEFAULT_POLICY = 'flows/track_a_policy.example.yaml'
const TIMEOUT_MS = (() => {
  const n = Number(process.env.DT4V_TIMEOUT_MS)
  return Number.isFinite(n) && n > 0 ? n : 180_000
})()

const FLUSH_MS = 250
const MAX_LOG = 100
const MAX_COPY = 8000
const MAX_INSERT = 2000

function loadSettings() {
  try {
    const raw = JSON.parse(readFileSync(STATE_PATH, 'utf8'))
    if (raw && typeof raw === 'object') return raw
  } catch {}
  return {}
}

function saveSettings(patch) {
  const next = { ...loadSettings(), ...patch }
  try {
    mkdirSync(STATE_DIR, { recursive: true })
    writeFileSync(STATE_PATH, JSON.stringify(next, null, 2))
  } catch {}
  return next
}

function resolveDt4vHome() {
  const saved = String(loadSettings().dt4vHome ?? '').trim()
  const home = process.env.HOME || process.env.USERPROFILE || ''
  const dshHome = process.env.DSH_HOME || (home ? join(home, '.dsh') : '')
  const candidates = [
    process.env.DT4V_HOME,
    saved,
    resolve(HERE, '..', '..'),
    home ? join(home, 'workspace', 'dt-4v') : '',
    dshHome ? join(dshHome, 'workspace', 'dt-4v') : '',
    home ? join(home, 'dt-4v') : '',
    dshHome ? join(dshHome, 'dt-4v') : '',
    process.cwd(),
  ]
  for (const cand of candidates) {
    if (cand && existsSync(join(cand, 'src', 'cli.py'))) return cand
  }
  return saved || process.env.DT4V_HOME || process.cwd()
}

function resolvePython(home) {
  if (process.env.DT4V_PYTHON) return process.env.DT4V_PYTHON
  const winVenv = join(home, '.venv', 'Scripts', 'python.exe')
  if (existsSync(winVenv)) return winVenv
  const nixVenv = join(home, '.venv', 'bin', 'python')
  if (existsSync(nixVenv)) return nixVenv
  return process.platform === 'win32' ? 'python' : 'python3'
}

function isTrackAPolicyYaml(filePath, filename) {
  try {
    const content = readFileSync(filePath, 'utf8')
    return /^rules\s*:/m.test(content) && !/^steps\s*:/m.test(content)
  } catch {
    return /policy/i.test(filename)
  }
}

function isSeedManifestYaml(filePath, filename) {
  try {
    const content = readFileSync(filePath, 'utf8')
    return /^seeds\s*:/m.test(content) && !/^steps\s*:/m.test(content)
  } catch {
    return /seed/i.test(filename)
  }
}

function listFlows(home) {
  const flowsDir = join(home, 'flows')
  try {
    const files = readdirSync(flowsDir)
      .filter((f) => {
        if (!(f.endsWith('.yaml') || f.endsWith('.yml'))) return false
        const fp = join(flowsDir, f)
        return !isTrackAPolicyYaml(fp, f) && !isSeedManifestYaml(fp, f)
      })
      .slice(0, 24)
    if (files.length > 0) {
      return files.map((f) => ({ label: f, value: `flows/${f}` }))
    }
  } catch {}
  return [{ label: 'demo_settings.yaml', value: DEFAULT_FLOW }]
}

function listPolicies(home) {
  const flowsDir = join(home, 'flows')
  try {
    const files = readdirSync(flowsDir)
      .filter((f) => (f.endsWith('.yaml') || f.endsWith('.yml')) && isTrackAPolicyYaml(join(flowsDir, f), f))
      .slice(0, 24)
    if (files.length > 0) {
      return files.map((f) => ({ label: f, value: `flows/${f}` }))
    }
  } catch {}
  return [{ label: 'track_a_policy.example.yaml', value: DEFAULT_POLICY }]
}

// Shared runtime state across features & session.tab; drafts stay per-session
const drafts = new Map()
const keyOf = (scope) => scope?.sessionId ?? 'default'

const shared = (() => {
  const saved = loadSettings()
  return {
    status: 'idle',
    goal: '',
    flow: saved.flow || DEFAULT_FLOW,
    policy: saved.policy || DEFAULT_POLICY,
    serial: saved.serial || '',
    transport: saved.transport || 'auto',
    dt4vHome: saved.dt4vHome || '',
    mock: Boolean(saved.mock ?? false),
    humanize: Boolean(saved.humanize ?? true),
    saveTrace: Boolean(saved.saveTrace ?? false),
    strictL1: Boolean(saved.strictL1 ?? false),
    deviceSummary: '未探测（点「探测设备」刷新）',
    fgSummary: '—',
    previewImage: '',
    pendingSensitive: null,
    log: [],
    output: '',
    error: '',
    startedAt: 0,
    endedAt: 0,
    child: null,
  }
})()

function pushLog(line) {
  const text = String(line ?? '').trim()
  if (!text) return
  shared.log.push(text)
  if (shared.log.length > MAX_LOG) shared.log.splice(0, shared.log.length - MAX_LOG)
}

function readEventValue(event) {
  if (typeof event?.value === 'string') return event.value
  if (typeof event?.value?.value === 'string') return event.value.value
  if (typeof event?.value?.checked === 'boolean') return event.value.checked
  return event?.value?.value
}

function killChildTree(child) {
  if (!child) return
  try {
    if (process.platform === 'win32' && child.pid) {
      execFile('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true }, () => {})
    } else {
      child.kill('SIGTERM')
    }
  } catch {}
}

function probeAsync(signal) {
  const home = resolveDt4vHome()
  const py = resolvePython(home)
  return new Promise((resolvePromise) => {
    const child = execFile(
      py,
      ['-u', '-m', 'src.cli', 'probe'],
      { cwd: home, timeout: 18_000, windowsHide: true },
      (err, stdout, stderr) => {
        if (err) {
          shared.error = `探测失败：${(stderr || err.message).slice(0, 240)}`
          return resolvePromise({ ok: false })
        }
        try {
          const info = JSON.parse(stdout)
          const devs = Array.isArray(info.devices) && info.devices.length > 0
            ? info.devices.join(', ')
            : '无 ADB 设备'
          const shizukuReady = Boolean(info.shizuku?.rish_ready)
          const transLabel = shizukuReady
            ? `Shizuku 就绪 (${info.shizuku?.uid_info || 'shell'})`
            : `ADB: ${devs} · scrcpy ${info.scrcpy_version || '未安装'}`
          const decLabel = info.decoder_ready === false ? ' · 解码器缺失' : ''
          const stepCap = info.capabilities?.agent_step
          const stepLabel = stepCap === 'ready' ? '单步桥就绪' : (stepCap === 'available_after_connect' ? '连机后可用单步桥' : '单步桥未就绪')
          const vlmLabel = (info.vlm_l15_configured || info.vlm_l2_configured) ? '独立VLM已配置' : '独立VLM未配置'
          shared.deviceSummary = `${transLabel}${decLabel} · ${stepLabel} · ${vlmLabel}`
          shared.fgSummary = info.foreground_app || (info.setup_hint && info.setup_hint !== 'ready' ? info.setup_hint : '—')
          shared.error = ''
          resolvePromise({
            ok: true,
            patch: { deviceSummary: shared.deviceSummary, fgSummary: shared.fgSummary },
          })
        } catch {
          shared.error = '探测输出解析失败'
          resolvePromise({ ok: false })
        }
      },
    )
    if (signal) {
      signal.addEventListener('abort', () => killChildTree(child), { once: true })
    }
  })
}

function shellStatusAsync(signal) {
  const home = resolveDt4vHome()
  const py = resolvePython(home)
  return new Promise((resolvePromise) => {
    const child = execFile(
      py,
      ['-u', '-m', 'src.cli', 'shell', 'status'],
      { cwd: home, timeout: 18_000, windowsHide: true },
      (err, stdout, stderr) => {
        if (err) {
          const msg = `Shell 状态查询失败：${(stderr || err.message).slice(0, 200)}`
          pushLog(msg)
          return resolvePromise({ ok: false, summary: msg })
        }
        const out = String(stdout ?? '').trim()
        let summary = out
        try {
          const info = JSON.parse(out)
          if (info && (info.geo_count !== undefined || info.grid_count !== undefined || info.route_count !== undefined)) {
            summary = `M_geo: ${info.geo_count ?? 0} · W_grid: ${info.grid_count ?? 0} · P_route: ${info.route_count ?? 0}`
          } else {
            const entries = Array.isArray(info.entries) ? info.entries.length : (info.count ?? info.total ?? '')
            summary = entries !== '' ? `Shell 记忆条目: ${entries}` : out.slice(0, 160)
          }
        } catch {
          summary = out.split(/\r?\n/)[0]?.slice(0, 160) || 'Shell 状态已获取'
        }
        pushLog(`[shell status] ${summary}`)
        resolvePromise({ ok: true, summary })
      },
    )
    if (signal) {
      signal.addEventListener('abort', () => killChildTree(child), { once: true })
    }
  })
}

function startCliTask(args, label, onJsonLine) {
  if (shared.status === 'running') {
    killChildTree(shared.child)
  }
  const home = resolveDt4vHome()
  const py = resolvePython(home)
  shared.status = 'running'
  shared.error = ''
  shared.output = ''
  shared.pendingSensitive = null
  shared.log = []
  shared.startedAt = Date.now()
  shared.endedAt = 0
  pushLog(`开始：${label}`)

  let child
  try {
    child = spawn(py, ['-u', ...args], {
      cwd: home,
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
    })
  } catch (err) {
    shared.status = 'error'
    shared.error = `启动失败：${err?.message ?? err}`
    shared.endedAt = Date.now()
    return
  }
  shared.child = child

  let buf = ''
  child.stdout.on('data', (chunk) => {
    const txt = chunk.toString()
    shared.output += txt
    buf += txt
    let idx
    while ((idx = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, idx).trim()
      buf = buf.slice(idx + 1)
      if (!line) continue
      if (onJsonLine && line.startsWith('{')) {
        try {
          onJsonLine(JSON.parse(line))
        } catch {}
      }
      if (/RED_ZONE_CONFIRM_REQUIRED|Safety pause:/i.test(line)) {
        shared.pendingSensitive = { args, label }
      }
      pushLog(line)
    }
  })

  child.stderr.on('data', (chunk) => {
    const txt = chunk.toString().trim()
    if (txt) {
      shared.error = txt.slice(-300)
      pushLog(`[stderr] ${txt.slice(-160)}`)
    }
  })

  child.on('error', (err) => {
    shared.status = 'error'
    shared.error = `进程异常：${err?.message ?? err}`
    shared.endedAt = Date.now()
  })

  child.on('close', (code) => {
    shared.child = null
    shared.endedAt = Date.now()
    if (buf.trim()) pushLog(buf.trim())
    if (code === 0) {
      shared.status = 'done'
      pushLog('执行完成')
    } else if (shared.status !== 'error') {
      shared.status = 'error'
      shared.error = shared.error || `退出码 ${code}`
      pushLog(`执行失败（退出码 ${code}）`)
    }
  })

  const timer = setTimeout(() => {
    killChildTree(child)
    if (shared.status === 'running') {
      shared.status = 'error'
      shared.error = '执行超时，已自动停止'
      shared.endedAt = Date.now()
    }
  }, TIMEOUT_MS)
  timer.unref?.()
}

function buildView(caps) {
  const zh = !String(caps?.locale).startsWith('en')
  const home = resolveDt4vHome()
  const flows = listFlows(home)
  if (!flows.some((f) => f.value === shared.flow)) {
    shared.flow = flows[0].value
  }
  const policies = listPolicies(home)
  if (!policies.some((p) => p.value === shared.policy)) {
    shared.policy = policies[0].value
  }
  const children = [
    {
      type: 'list',
      items: [
        { title: { $: 'data.deviceSummary' }, subtitle: { $: 'data.fgSummary' }, icon: 'phone' },
      ],
    },
    {
      type: 'textField',
      label: zh ? '自然语言指令（或选下方 YAML 流程）' : 'Natural Language Goal',
      placeholder: zh ? '如：打开手机设置里的显示与亮度' : 'e.g. Open Display settings',
      value: { $: 'data.goal' },
      onChange: 'editGoal',
    },
    {
      type: 'select',
      label: zh ? '预设流程 (YAML)' : 'Preset Flow (YAML)',
      value: { $: 'data.flow' },
      options: flows,
      onChange: 'pickFlow',
    },
    {
      type: 'actions',
      items: [
        { label: zh ? '执行指令' : 'Run Goal', action: 'runGoal', icon: 'play' },
        { label: zh ? '运行流程' : 'Run Flow', action: 'runFlow', icon: 'workflow' },
        { label: zh ? '停止' : 'Stop', action: 'stopTask', icon: 'stop' },
        { label: zh ? '探测设备' : 'Probe', action: 'probe', icon: 'refresh' },
      ],
    },
    {
      type: 'progress',
      value: { $: 'data.pct' },
      max: 100,
      label: { $: 'data.statusLabel' },
      caption: { $: 'data.caption' },
    },
    { type: 'list', items: { $: 'data.recentLog' } },
  ]

  if (shared.previewImage) {
    children.push({
      type: 'image',
      src: { $: 'data.previewImage' },
      alt: zh ? '最新抓帧预览' : 'Latest snapshot',
    })
  }

  if (shared.pendingSensitive) {
    children.push({
      type: 'actions',
      items: [
        { label: zh ? '确认放行敏感操作' : 'Confirm Sensitive', action: 'confirmSensitive', icon: 'warning' },
      ],
    })
  }

  children.push({
    type: 'collapsible',
    label: zh ? '高级设置与工具' : 'Advanced & Tools',
    expanded: false,
    children: [
      {
        type: 'select',
        label: zh ? '传输通道' : 'Transport',
        value: { $: 'data.transport' },
        options: [
          { label: zh ? '自动 (PC走ADB / 手机走Shizuku)' : 'Auto', value: 'auto' },
          { label: zh ? 'ADB (USB / 无线调试)' : 'ADB', value: 'adb' },
          { label: zh ? 'Shizuku (手机脱机直连)' : 'Shizuku (On-device)', value: 'shizuku' },
        ],
        onChange: 'pickTransport',
      },
      {
        type: 'textField',
        label: zh ? '设备序列号（留空自动）' : 'ADB Serial (optional)',
        placeholder: 'e.g. e02ee5c6',
        value: { $: 'data.serial' },
        onChange: 'editSerial',
      },
      {
        type: 'textField',
        label: zh ? 'DT-4V 项目目录（可选）' : 'DT-4V Home Path (optional)',
        placeholder: 'DT4V_HOME',
        value: { $: 'data.dt4vHome' },
        onChange: 'editHome',
      },
      {
        type: 'toggle',
        label: zh ? '离线 Mock 演练模式' : 'Offline Mock Mode',
        value: { $: 'data.mock' },
        onChange: 'toggleMock',
      },
      {
        type: 'toggle',
        label: zh ? '触控拟人偏移 (humanize)' : 'Humanize Touch',
        value: { $: 'data.humanize' },
        onChange: 'toggleHumanize',
      },
      {
        type: 'toggle',
        label: zh ? '步骤留痕（输出到 traces/latest）' : 'Save Step Trace (traces/latest)',
        value: { $: 'data.saveTrace' },
        onChange: 'toggleSaveTrace',
      },
      {
        type: 'toggle',
        label: zh ? '严格 L1 保守门控 (--strict-l1)' : 'Strict L1 Gate (--strict-l1)',
        value: { $: 'data.strictL1' },
        onChange: 'toggleStrictL1',
      },
      {
        type: 'select',
        label: zh ? 'Track A 策略 (YAML)' : 'Track A Policy (YAML)',
        value: { $: 'data.policy' },
        options: policies,
        onChange: 'pickPolicy',
      },
      {
        type: 'actions',
        items: [
          { label: zh ? '抓帧自检' : 'Snapshot', action: 'runSnap', icon: 'camera' },
          { label: zh ? '延迟压测' : 'Bench', action: 'runBench', icon: 'chart' },
          { label: zh ? '复制日志' : 'Copy', action: 'copyOut', icon: 'copy' },
          { label: zh ? '放输入框' : 'To Box', action: 'insertOut', icon: 'paste' },
        ],
      },
      {
        type: 'actions',
        items: [
          { label: zh ? '运行 Track A 策略' : 'Run Track A', action: 'runPolicy', icon: 'play' },
          { label: zh ? 'Shell 状态' : 'Shell Status', action: 'shellStatus', icon: 'info' },
          { label: zh ? '重置 Shell' : 'Reset Shell', action: 'requestShellReset', icon: 'warning' },
        ],
      },
      {
        type: 'actions',
        items: [
          { label: zh ? 'Base 探索' : 'Explore Base', action: 'runExplore', icon: 'workflow' },
          { label: zh ? '离线蒸馏' : 'Distill Skills', action: 'runDistill', icon: 'refresh' },
          { label: zh ? '对话接管' : 'Chat Handoff', action: 'chatHandoff', icon: 'paste' },
        ],
      },
    ],
  })

  return { v: 2, type: 'stack', children }
}

export const name = 'local-dt4v'

export function apply(ctx) {
  ctx.inject(['dshGo'], (ctx) => {
    ctx.dshGo.on('dt4v-open', (scope) => {
      const key = keyOf(scope)
      const draft = String(scope?.draft ?? '').trim()
      if (draft) {
        drafts.set(key, draft)
        shared.goal = draft
      }
      return { open: 'panel:dt4v-panel' }
    })

    ctx.dshGo.panel('dt4v-panel', {
      view: (scope, caps) => buildView(caps),
      data: (scope, emit, caps) => {
        const key = keyOf(scope)
        const zh = !String(caps?.locale).startsWith('en')
        let last = ''
        const push = () => {
          const secs = shared.startedAt
            ? Math.max(0, Math.round(((shared.endedAt || Date.now()) - shared.startedAt) / 1000))
            : 0
          const pct = shared.status === 'running'
            ? Math.min(92, 10 + shared.log.length * 10)
            : shared.status === 'done' || shared.status === 'error' ? 100 : 0
          const statusLabel = shared.status === 'running'
            ? (zh ? '正在执行…' : 'Running…')
            : shared.status === 'done'
              ? (zh ? '执行完成' : 'Done')
              : shared.status === 'error'
                ? (zh ? '执行出错' : 'Failed')
                : (zh ? '就绪' : 'Ready')
          const payload = {
            deviceSummary: shared.deviceSummary,
            fgSummary: shared.fgSummary,
            goal: drafts.get(key) ?? shared.goal ?? '',
            flow: shared.flow,
            policy: shared.policy,
            serial: shared.serial,
            transport: shared.transport,
            dt4vHome: shared.dt4vHome,
            mock: shared.mock,
            humanize: shared.humanize,
            saveTrace: shared.saveTrace,
            strictL1: shared.strictL1,
            previewImage: shared.previewImage,
            pct,
            statusLabel,
            caption: shared.error ? `${secs}s · ${shared.error}` : `${secs}s · ${shared.transport}`,
            recentLog: shared.log.slice(-8),
          }
          const sig = JSON.stringify(payload)
          if (sig !== last) {
            last = sig
            emit(payload)
          }
        }
        push()
        const timer = setInterval(push, FLUSH_MS)
        timer.unref?.()
        return () => clearInterval(timer)
      },
      actions: {
        editGoal: (scope, event) => {
          const val = readEventValue(event)
          if (typeof val === 'string') {
            drafts.set(keyOf(scope), val)
            shared.goal = val
          }
          return {}
        },
        pickFlow: (scope, event) => {
          const val = String(readEventValue(event) ?? '')
          if (val) {
            shared.flow = val
            saveSettings({ flow: val })
          }
          return { toast: val || '已更新流程' }
        },
        pickPolicy: (scope, event) => {
          const val = String(readEventValue(event) ?? '')
          if (val) {
            shared.policy = val
            saveSettings({ policy: val })
          }
          return { toast: val || '已更新 Track A 策略' }
        },
        editSerial: (scope, event) => {
          const val = readEventValue(event)
          if (typeof val === 'string') {
            const cleanVal = val.trim()
            shared.serial = cleanVal
            saveSettings({ serial: cleanVal })
          }
          return {}
        },
        editHome: (scope, event) => {
          const val = readEventValue(event)
          if (typeof val === 'string') {
            const cleanVal = val.trim()
            shared.dt4vHome = cleanVal
            saveSettings({ dt4vHome: cleanVal })
          }
          return { refresh: true, toast: '项目目录已更新' }
        },
        pickTransport: (scope, event) => {
          const val = String(readEventValue(event) ?? 'auto')
          if (['auto', 'adb', 'shizuku'].includes(val)) {
            shared.transport = val
            saveSettings({ transport: val })
          }
          return { toast: `传输通道：${val}` }
        },
        toggleMock: (scope, event) => {
          const raw = readEventValue(event)
          shared.mock = typeof raw === 'boolean' ? raw : !shared.mock
          saveSettings({ mock: shared.mock })
          return { toast: shared.mock ? '已开启离线 Mock' : '已切换为真机模式' }
        },
        toggleHumanize: (scope, event) => {
          const raw = readEventValue(event)
          shared.humanize = typeof raw === 'boolean' ? raw : !shared.humanize
          saveSettings({ humanize: shared.humanize })
          return { toast: shared.humanize ? '已开启拟人偏移' : '已关闭拟人偏移' }
        },
        toggleSaveTrace: (scope, event) => {
          const raw = readEventValue(event)
          shared.saveTrace = typeof raw === 'boolean' ? raw : !shared.saveTrace
          saveSettings({ saveTrace: shared.saveTrace })
          return { toast: shared.saveTrace ? '已开启步骤留痕 (traces/latest)' : '已关闭步骤留痕' }
        },
        toggleStrictL1: (scope, event) => {
          const raw = readEventValue(event)
          shared.strictL1 = typeof raw === 'boolean' ? raw : !shared.strictL1
          saveSettings({ strictL1: shared.strictL1 })
          return { toast: shared.strictL1 ? '已开启严格 L1 门控' : '已关闭严格 L1 门控' }
        },
        probe: () => ({
          pending: { label: '正在探测设备…', timeoutMs: 20_000 },
          result: async (signal) => {
            const res = await probeAsync(signal)
            return {
              toast: res.ok ? '设备探测完成' : (shared.error || '探测失败'),
              patch: {
                deviceSummary: shared.deviceSummary,
                fgSummary: shared.fgSummary,
              },
            }
          },
        }),
        runGoal: (scope) => {
          const key = keyOf(scope)
          const goal = String(drafts.get(key) ?? shared.goal ?? '').trim()
          if (!goal) return { toast: '请先输入自然语言指令' }
          const args = ['-m', 'src.cli', 'do', goal, '--transport', shared.transport || 'auto']
          if (shared.mock) args.push('--mock')
          if (shared.serial) args.push('--serial', shared.serial)
          if (!shared.humanize) args.push('--no-humanize')
          if (shared.saveTrace) args.push('--trace-dir', 'traces/latest')
          if (shared.strictL1) args.push('--strict-l1')
          startCliTask(args, `执行指令：${goal.slice(0, 24)}`)
          return { toast: '已启动指令执行', refresh: true }
        },
        runFlow: () => {
          const args = ['-m', 'src.cli', 'run-flow', shared.flow, '--transport', shared.transport || 'auto']
          if (shared.mock) args.push('--mock')
          if (shared.serial) args.push('--serial', shared.serial)
          if (!shared.humanize) args.push('--no-humanize')
          if (shared.saveTrace) args.push('--trace-dir', 'traces/latest')
          if (shared.strictL1) args.push('--strict-l1')
          startCliTask(args, `运行流程 ${shared.flow}`)
          return { toast: '已启动 DT-4V 流程', refresh: true }
        },
        confirmSensitive: () => {
          const pending = shared.pendingSensitive
          if (!pending) return { toast: '没有待确认的敏感操作' }
          shared.pendingSensitive = null
          const nextArgs = pending.appendConfirmFlag === false
            ? [...pending.args]
            : [...pending.args, '--confirm-sensitive']
          startCliTask(nextArgs, `${pending.label}（已人工放行）`)
          return { toast: '已人工确认并重试', refresh: true }
        },
        runPolicy: () => {
          const args = ['-m', 'src.cli', 'track-a', '--policy', shared.policy, '--transport', shared.transport || 'auto']
          if (shared.mock) args.push('--mock')
          if (shared.serial) args.push('--serial', shared.serial)
          startCliTask(args, `运行 Track A 策略 ${shared.policy}`)
          return { toast: '已启动 Track A 策略', refresh: true }
        },
        shellStatus: () => ({
          pending: { label: '正在查询 Shell 状态…', timeoutMs: 20_000 },
          result: async (signal) => {
            const res = await shellStatusAsync(signal)
            return {
              toast: res.summary,
              patch: { recentLog: shared.log.slice(-8) },
            }
          },
        }),
        requestShellReset: () => {
          shared.pendingSensitive = {
            args: ['-m', 'src.cli', 'shell', 'reset', '--all'],
            label: '重置全部 Shell 校准记忆',
            appendConfirmFlag: false,
          }
          return { toast: '请点击上方「确认放行敏感操作」完成重置', refresh: true }
        },
        runExplore: () => {
          const args = ['-m', 'src.cli', 'explore', '--seeds', 'flows/base_seeds.example.yaml', '--rounds', '1', '--transport', shared.transport || 'auto']
          if (shared.mock) args.push('--mock')
          if (shared.serial) args.push('--serial', shared.serial)
          if (shared.strictL1) args.push('--strict-l1')
          startCliTask(args, 'Base 自动探索')
          return { toast: '已启动 Base 探索', refresh: true }
        },
        runDistill: () => {
          startCliTask(['-m', 'src.cli', 'tree', 'distill'], '离线蒸馏 Skill Cards')
          return { toast: '已启动离线蒸馏', refresh: true }
        },
        chatHandoff: (scope) => {
          const key = keyOf(scope)
          const goal = String(drafts.get(key) ?? shared.goal ?? '').trim() || '请查看当前手机画面并执行下一步'
          const serialFlag = shared.serial ? ` --serial ${shared.serial}` : ''
          const transportFlag = shared.transport && shared.transport !== 'auto' ? shared.transport : 'adb'
          const promptText = [
            `请使用当前对话模型与 dt4v 受保护单步桥 (tools.agent_step) 完成手机任务：${goal}`,
            `先执行 observe：.venv/bin/python -m tools.agent_step observe --transport ${transportFlag}${serialFlag} --out artifacts/step_before.png`,
            '读图核对前台与安全边界后，再提交单次 tap/back/home；不要索要额外 VLM API Key。',
          ].join('\n')
          return {
            insert: promptText.slice(0, MAX_INSERT),
            toast: '已将对话接管指令放入输入框（请核对后手动发送）',
          }
        },
        runSnap: () => {
          const args = ['-m', 'src.cli', 'snapshot', '--out', 'snapshot.png', '--preview-b64', '--transport', shared.transport || 'auto']
          if (shared.serial) args.push('--serial', shared.serial)
          startCliTask(args, '抓取实时帧 snapshot.png', (obj) => {
            if (typeof obj?.preview_data_uri === 'string' && obj.preview_data_uri.length < 60_000) {
              shared.previewImage = obj.preview_data_uri
            }
          })
          return { toast: '正在抓帧…', refresh: true }
        },
        runBench: () => {
          startCliTask(['bench/bench_latency.py'], '延迟压测')
          return { toast: '正在运行压测…', refresh: true }
        },
        stopTask: () => {
          if (shared.status !== 'running') return { toast: '当前没有运行中的任务' }
          killChildTree(shared.child)
          shared.status = 'error'
          shared.error = '已手动停止'
          shared.endedAt = Date.now()
          return { toast: '已停止', refresh: true }
        },
        copyOut: () => {
          const txt = (shared.output || shared.log.join('\n')).trim()
          if (!txt) return { toast: '暂无日志可复制' }
          return { copy: txt.slice(0, MAX_COPY), toast: '已复制日志' }
        },
        insertOut: () => {
          const txt = (shared.output || shared.log.join('\n')).trim()
          if (!txt) return { toast: '暂无日志可插入' }
          return { insert: txt.slice(0, MAX_INSERT), toast: '已放入输入框' }
        },
      },
    })
  })
}
