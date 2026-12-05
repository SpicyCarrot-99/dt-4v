// local-dt4v: dsh-go native plugin for DT-4V Android Vision Control Engine.
import { execFile, spawn } from 'node:child_process'
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const HERE = dirname(fileURLToPath(import.meta.url))
const STATE_DIR = join(HERE, '..', 'state')
const STATE_PATH = join(STATE_DIR, 'settings.json')

const DEFAULT_DT4V_HOME = (() => {
  if (process.env.DT4V_HOME) return process.env.DT4V_HOME
  if (process.platform === 'win32') return 'E:\\gemini\\工作与学习\\dt-4v'
  const home = process.env.HOME || ''
  for (const cand of [join(home, 'dt-4v'), join(home, '.dsh', 'dt-4v')]) {
    if (existsSync(cand)) return cand
  }
  return join(home || '.', 'dt-4v')
})()
const DEFAULT_FLOW = 'flows/demo_settings.yaml'
const TIMEOUT_MS = (() => {
  const n = Number(process.env.DT4V_TIMEOUT_MS)
  return Number.isFinite(n) && n > 0 ? n : 180_000
})()

const FLUSH_MS = 250
const MAX_LOG = 100
const MAX_COPY = 8000
const MAX_INSERT = 2000

function resolvePython(home) {
  if (process.env.DT4V_PYTHON) return process.env.DT4V_PYTHON
  const winVenv = join(home, '.venv', 'Scripts', 'python.exe')
  if (existsSync(winVenv)) return winVenv
  const nixVenv = join(home, '.venv', 'bin', 'python')
  if (existsSync(nixVenv)) return nixVenv
  return 'python'
}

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

function listFlows(home) {
  const flowsDir = join(home, 'flows')
  try {
    const files = readdirSync(flowsDir)
      .filter((f) => f.endsWith('.yaml') || f.endsWith('.yml'))
      .slice(0, 24)
    if (files.length > 0) {
      return files.map((f) => ({ label: f, value: `flows/${f}` }))
    }
  } catch {}
  return [{ label: 'demo_settings.yaml', value: DEFAULT_FLOW }]
}

const runs = new Map()
const keyOf = (scope) => scope?.sessionId ?? 'default'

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

function blankState() {
  const saved = loadSettings()
  return {
    status: 'idle',
    flow: saved.flow || DEFAULT_FLOW,
    serial: saved.serial || '',
    transport: saved.transport || 'auto',
    mock: Boolean(saved.mock ?? false),
    humanize: Boolean(saved.humanize ?? true),
    deviceSummary: '未探测（点「探测设备」刷新）',
    fgSummary: '—',
    log: [],
    output: '',
    error: '',
    startedAt: 0,
    endedAt: 0,
    child: null,
  }
}

function stateOf(key) {
  if (!runs.has(key)) runs.set(key, blankState())
  return runs.get(key)
}

function pushLog(state, line) {
  const text = String(line ?? '').trim()
  if (!text) return
  state.log.push(text)
  if (state.log.length > MAX_LOG) state.log.splice(0, state.log.length - MAX_LOG)
}

function readEventValue(event) {
  if (typeof event?.value === 'string') return event.value
  if (typeof event?.value?.value === 'string') return event.value.value
  if (typeof event?.value?.checked === 'boolean') return event.value.checked
  return event?.value?.value
}

function probeAsync(state) {
  const home = DEFAULT_DT4V_HOME
  const py = resolvePython(home)
  return new Promise((resolve) => {
    execFile(
      py,
      ['-m', 'src.cli', 'probe'],
      { cwd: home, timeout: 15_000, windowsHide: true },
      (err, stdout, stderr) => {
        if (err) {
          state.error = `探测失败：${stderr || err.message}`
          return resolve({ ok: false })
        }
        try {
          const info = JSON.parse(stdout)
          const devs = Array.isArray(info.devices) && info.devices.length > 0
            ? info.devices.join(', ')
            : '无连机设备'
          const scrcpyVer = info.scrcpy_version || '未安装'
          state.deviceSummary = `设备：${devs} · scrcpy ${scrcpyVer}`
          state.fgSummary = info.foreground_app || '—'
          state.error = ''
          resolve({ ok: true })
        } catch {
          state.error = '探测输出解析失败'
          resolve({ ok: false })
        }
      },
    )
  })
}

function startCliTask(state, args, label) {
  if (state.status === 'running') {
    killChildTree(state.child)
  }
  const home = DEFAULT_DT4V_HOME
  const py = resolvePython(home)
  state.status = 'running'
  state.error = ''
  state.output = ''
  state.log = []
  state.startedAt = Date.now()
  state.endedAt = 0
  pushLog(state, `开始：${label}`)

  let child
  try {
    child = spawn(py, args, {
      cwd: home,
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
    })
  } catch (err) {
    state.status = 'error'
    state.error = `启动失败：${err?.message ?? err}`
    state.endedAt = Date.now()
    return
  }
  state.child = child

  let buf = ''
  child.stdout.on('data', (chunk) => {
    const txt = chunk.toString()
    state.output += txt
    buf += txt
    let idx
    while ((idx = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, idx).trim()
      buf = buf.slice(idx + 1)
      if (line) pushLog(state, line)
    }
  })

  child.stderr.on('data', (chunk) => {
    const txt = chunk.toString().trim()
    if (txt) {
      state.error = txt.slice(-300)
      pushLog(state, `[stderr] ${txt.slice(-160)}`)
    }
  })

  child.on('error', (err) => {
    state.status = 'error'
    state.error = `进程异常：${err?.message ?? err}`
    state.endedAt = Date.now()
  })

  child.on('close', (code) => {
    state.child = null
    state.endedAt = Date.now()
    if (buf.trim()) pushLog(state, buf.trim())
    if (code === 0) {
      state.status = 'done'
      pushLog(state, '执行完成')
    } else if (state.status !== 'error') {
      state.status = 'error'
      state.error = state.error || `退出码 ${code}`
      pushLog(state, `执行失败（退出码 ${code}）`)
    }
  })

  const timer = setTimeout(() => {
    killChildTree(child)
    if (state.status === 'running') {
      state.status = 'error'
      state.error = '执行超时，已自动停止'
      state.endedAt = Date.now()
    }
  }, TIMEOUT_MS)
  timer.unref?.()
}

function buildView(caps) {
  const zh = !String(caps?.locale).startsWith('en')
  const flows = listFlows(DEFAULT_DT4V_HOME)
  return {
    v: 2,
    type: 'stack',
    children: [
      {
        type: 'list',
        items: [
          { title: { $: 'data.deviceSummary' }, subtitle: { $: 'data.fgSummary' }, icon: 'phone' },
        ],
      },
      {
        type: 'select',
        label: zh ? '选择流程 (YAML)' : 'Flow (YAML)',
        value: { $: 'data.flow' },
        options: flows,
        onChange: 'pickFlow',
      },
      {
        type: 'textField',
        label: zh ? '设备序列号（留空自动选择）' : 'ADB Serial (optional)',
        placeholder: 'e.g. e02ee5c6',
        value: { $: 'data.serial' },
        onChange: 'editSerial',
      },
      {
        type: 'actions',
        items: [
          { label: zh ? '运行流程' : 'Run Flow', action: 'runFlow', icon: 'play', style: 'primary' },
          { label: zh ? '停止' : 'Stop', action: 'stopTask', icon: 'stop' },
          { label: zh ? '探测设备' : 'Probe', action: 'probe', icon: 'refresh' },
          { label: zh ? '复制日志' : 'Copy', action: 'copyOut', icon: 'copy' },
        ],
      },
      {
        type: 'progress',
        value: { $: 'data.pct' },
        max: 100,
        label: { $: 'data.statusLabel' },
        caption: { $: 'data.caption' },
        tone: 'info',
      },
      { type: 'list', items: { $: 'data.recentLog' } },
      {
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
            type: 'actions',
            items: [
              { label: zh ? '抓帧自检' : 'Snapshot', action: 'runSnap', icon: 'camera' },
              { label: zh ? '延迟压测' : 'Bench', action: 'runBench', icon: 'chart' },
              { label: zh ? '放输入框' : 'To Box', action: 'insertOut', icon: 'paste' },
              { label: zh ? '清空日志' : 'Clear', action: 'clearOut', icon: 'clear' },
            ],
          },
        ],
      },
    ],
  }
}

export const name = 'local-dt4v'

export function apply(ctx) {
  ctx.inject(['dshGo'], (ctx) => {
    ctx.dshGo.on('dt4v-open', () => ({ open: 'panel:dt4v-panel' }))

    ctx.dshGo.panel('dt4v-panel', {
      view: (scope, caps) => buildView(caps),
      data: (scope, emit, caps) => {
        const key = keyOf(scope)
        const s = stateOf(key)
        const zh = !String(caps?.locale).startsWith('en')
        let last = ''
        const push = () => {
          const secs = s.startedAt
            ? Math.max(0, Math.round(((s.endedAt || Date.now()) - s.startedAt) / 1000))
            : 0
          const pct = s.status === 'running'
            ? Math.min(92, 10 + s.log.length * 10)
            : s.status === 'done' || s.status === 'error' ? 100 : 0
          const statusLabel = s.status === 'running'
            ? (zh ? '正在执行…' : 'Running…')
            : s.status === 'done'
              ? (zh ? '执行完成' : 'Done')
              : s.status === 'error'
                ? (zh ? '执行出错' : 'Failed')
                : (zh ? '就绪' : 'Ready')
          const payload = {
            deviceSummary: s.deviceSummary,
            fgSummary: s.fgSummary,
            flow: s.flow,
            serial: s.serial,
            transport: s.transport,
            mock: s.mock,
            humanize: s.humanize,
            pct,
            statusLabel,
            caption: s.error ? `${secs}s · ${s.error}` : `${secs}s · ${s.flow}`,
            recentLog: s.log.slice(-8),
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
        pickFlow: (scope, event) => {
          const val = String(readEventValue(event) ?? '')
          if (val) {
            stateOf(keyOf(scope)).flow = val
            saveSettings({ flow: val })
          }
          return { toast: val || '已更新流程' }
        },
        editSerial: (scope, event) => {
          const val = readEventValue(event)
          if (typeof val === 'string') {
            const cleanVal = val.trim()
            stateOf(keyOf(scope)).serial = cleanVal
            saveSettings({ serial: cleanVal })
          }
          return {}
        },
        pickTransport: (scope, event) => {
          const val = String(readEventValue(event) ?? 'auto')
          if (['auto', 'adb', 'shizuku'].includes(val)) {
            stateOf(keyOf(scope)).transport = val
            saveSettings({ transport: val })
          }
          return { toast: `传输通道：${val}` }
        },
        toggleMock: (scope, event) => {
          const s = stateOf(keyOf(scope))
          const raw = readEventValue(event)
          s.mock = typeof raw === 'boolean' ? raw : !s.mock
          saveSettings({ mock: s.mock })
          return { toast: s.mock ? '已开启离线 Mock' : '已切换为真机模式' }
        },
        toggleHumanize: (scope, event) => {
          const s = stateOf(keyOf(scope))
          const raw = readEventValue(event)
          s.humanize = typeof raw === 'boolean' ? raw : !s.humanize
          saveSettings({ humanize: s.humanize })
          return { toast: s.humanize ? '已开启拟人偏移' : '已关闭拟人偏移' }
        },
        probe: async (scope) => {
          const s = stateOf(keyOf(scope))
          const res = await probeAsync(s)
          return { toast: res.ok ? '设备探测完成' : (s.error || '探测失败'), refresh: true }
        },
        runFlow: (scope) => {
          const s = stateOf(keyOf(scope))
          const args = ['-m', 'src.cli', 'run-flow', s.flow, '--transport', s.transport || 'auto']
          if (s.mock) args.push('--mock')
          if (s.serial) args.push('--serial', s.serial)
          if (!s.humanize) args.push('--no-humanize')
          startCliTask(s, args, `运行流程 ${s.flow}`)
          return { toast: '已启动 DT-4V 流程', refresh: true }
        },
        runSnap: (scope) => {
          const s = stateOf(keyOf(scope))
          const args = ['-m', 'src.cli', 'snapshot', '--out', 'snapshot.png', '--transport', s.transport || 'auto']
          if (s.serial) args.push('--serial', s.serial)
          startCliTask(s, args, '抓取实时帧 snapshot.png')
          return { toast: '正在抓帧…', refresh: true }
        },
        runBench: (scope) => {
          const s = stateOf(keyOf(scope))
          startCliTask(s, ['bench/bench_latency.py'], '延迟压测')
          return { toast: '正在运行压测…', refresh: true }
        },
        stopTask: (scope) => {
          const s = stateOf(keyOf(scope))
          if (s.status !== 'running') return { toast: '当前没有运行中的任务' }
          killChildTree(s.child)
          s.status = 'error'
          s.error = '已手动停止'
          s.endedAt = Date.now()
          return { toast: '已停止', refresh: true }
        },
        copyOut: (scope) => {
          const s = stateOf(keyOf(scope))
          const txt = (s.output || s.log.join('\n')).trim()
          if (!txt) return { toast: '暂无日志可复制' }
          return { copy: txt.slice(0, MAX_COPY), toast: '已复制日志' }
        },
        insertOut: (scope) => {
          const s = stateOf(keyOf(scope))
          const txt = (s.output || s.log.join('\n')).trim()
          if (!txt) return { toast: '暂无日志可插入' }
          return { insert: txt.slice(0, MAX_INSERT), toast: '已放入输入框' }
        },
        clearOut: (scope) => {
          const s = stateOf(keyOf(scope))
          if (s.status === 'running') return { toast: '任务运行中，请先停止' }
          s.log = []
          s.output = ''
          s.error = ''
          s.status = 'idle'
          return { toast: '已清空' }
        },
      },
    })
  })
}
