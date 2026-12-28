/**
 * persona-body-memory — Host runtime (stage 2).
 *
 * - spawns the Python worker on demand (line-delimited JSON over stdio), restarts
 *   it with bounded backoff after crashes, lets it exit gracefully once idle for
 *   workerIdleMs, kills it on dispose;
 * - agent/pre-step: on step 1 of a turn, recalls from the vector index for the
 *   real human text and injects a tagged <memory-recall> message only when
 *   something passes min_score / the char budget;
 * - session/event: folds human/assistant text per turn, persists completed turns
 *   to <pendingDir>/<id>.json and distills them in the background when the
 *   session has been idle for idleSeconds or batchTurns turns accumulated;
 * - tools: memory_search, memory_save, memory_forget (via ctx.inject(['tools'])).
 *
 * Runtime audit lines (JSONL) go to cfg.auditPath, never into the session log.
 */

import { spawn } from 'node:child_process'
import { createHash, randomUUID } from 'node:crypto'
import {
  appendFileSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  renameSync,
  statSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs'
import { dirname, join } from 'node:path'
import { homedir } from 'node:os'
import { fileURLToPath } from 'node:url'

export const name = 'dsh-memory'

const PLUGIN_ROOT = dirname(fileURLToPath(import.meta.url))
// 数据目录默认在 ~/.dsh/memory；环境变量只用于覆盖默认位置，不写入任何日志。
const DATA_HOME = process.env.DSH_MEMORY_HOME || join(homedir(), '.dsh', 'memory')
const HF_HOME_DEFAULT =
  process.env.DSH_MEMORY_HF_HOME || process.env.HF_HOME || join(homedir(), '.cache', 'huggingface')
const PYTHON_DEFAULT =
  process.env.DSH_MEMORY_PYTHON || (process.platform === 'win32' ? 'python' : 'python3')

/**
 * Deterministic idempotency key for a distill batch.
 * Same set of pending turn ids (in any order) -> same batch_id, across restarts.
 * Canonical form: JSON array of UTF-8 ids sorted lexicographically, no spaces.
 */
export function batchIdForIds(ids) {
  const sorted = [...ids].map(String).sort()
  return 'bat_' + createHash('sha256').update(JSON.stringify(sorted), 'utf8').digest('hex').slice(0, 32)
}

export const DEFAULTS = {
  // ---- worker -------------------------------------------------------------
  dbPath: join(DATA_HOME, 'memory.db'),
  pythonPath: PYTHON_DEFAULT,
  pythonArgs: ['-X', 'utf8'],
  workerScript: join(PLUGIN_ROOT, 'worker.py'),
  cwd: PLUGIN_ROOT,
  workerEnv: {},
  hfHome: HF_HOME_DEFAULT,
  model: 'microsoft/harrier-oss-v1-0.6b',
  device: 'cuda',
  // pending queue + audit
  pendingDir: join(DATA_HOME, 'pending'),
  auditPath: join(DATA_HOME, 'logs', 'runtime-audit.jsonl'),
  auditMaxBytes: 8 * 1024 * 1024,
  // ---- lifecycle / timeouts ----------------------------------------------
  maxRestarts: 5,
  restartDelaysMs: [1000, 2000, 5000, 10000, 30000],
  // Consecutive-failure counter resets only after the worker has stayed ready this long.
  restartResetMs: 60000,
  statusTimeoutMs: 1500,
  searchTimeoutMs: 1500,
  forgetTimeoutMs: 1500,
  saveTimeoutMs: 8000,
  toolTimeoutMs: 5000,
  // Idle-exit: a worker with no in-flight RPC and no due work is closed gracefully
  // after this long (0 = as soon as idle). The next demand spawns a fresh one.
  workerIdleMs: 60000,
  // ---- recall injection ---------------------------------------------------
  inject: true,
  lazyWorker: true,
  topK: 5,
  minScore: 0.55,
  budgetChars: 2000,
  maxQueryChars: 2000,
  recallTimeoutMs: 1500,
  dedupePerSession: true,
  // ---- capture / auto write ----------------------------------------------
  capture: true,
  autoWrite: true,
  idleSeconds: 180,
  batchTurns: 6,
  maxUserChars: 8000,
  maxAssistantChars: 12000,
  // ---- distillation -------------------------------------------------------
  llmModel: 'deepseek-chat',
  llmBaseUrl: 'https://api.deepseek.com/chat/completions',
  llmTimeoutSec: 60,
  distillTimeoutMs: 90000,
  maxDistillItems: 12,
  retryFailedMs: 300000,
  deferMs: 10000,
  // A distill answered `status: 'busy'` (another process holds this batch's
  // cross-process lease) is retried by the host after a short delay without
  // marking the batch failed or burning attempts. The server's retry_after_ms
  // is clamped into [busyRetryMinMs, busyRetryMaxMs].
  busyRetryMs: 15000,
  busyRetryMinMs: 1000,
  busyRetryMaxMs: 30000,
}

// Removed keys that a user's patch may still carry are ignored by spread.
const RECALL_HEAD = '<memory-recall>\n以下是过往记忆里可能相关的条目，仅供参考，不确定是否与当前话题有关。\n'
const RECALL_TAIL = '</memory-recall>'

function nowIso() {
  return new Date().toISOString()
}

function makeError(code, message, extra = {}) {
  const err = new Error(message || code)
  err.code = code
  return Object.assign(err, extra)
}

function errInfo(err) {
  return {
    code: err && typeof err.code === 'string' ? err.code : 'error',
    message: String((err && err.message) || err || '').slice(0, 400),
    retryable: err && typeof err.retryable === 'boolean' ? err.retryable : undefined,
  }
}

function truncateText(text, max) {
  if (!Number.isFinite(max) || max <= 0 || text.length <= max) return text
  return text.slice(0, max)
}

function safeNamePart(text) {
  return String(text).replace(/[^A-Za-z0-9._-]/g, '_').slice(0, 48) || 'session'
}

/** Extract only `type === 'text'` content blocks, joined in order. */
function extractText(message) {
  const blocks = message && Array.isArray(message.content) ? message.content : []
  const parts = []
  for (const block of blocks) {
    if (block && block.type === 'text' && typeof block.text === 'string') parts.push(block.text)
  }
  return parts.join('\n')
}

/** A real human prompt: source.kind === 'user' AND a non-empty rpcId. */
function isHumanMessage(message) {
  if (!message || message.role !== 'user') return false
  const source = message.source
  return !!source && source.kind === 'user' && typeof source.rpcId === 'string' && source.rpcId.length > 0
}

function sanitizeRecallContent(text) {
  return String(text).replace(/<(\/?)\s*memory-recall\s*>/gi, '‹$1memory-recall›')
}

// ═══════════════════════════════════════════════════════════════════════════
// Worker client
// ═══════════════════════════════════════════════════════════════════════════

export class WorkerClient {
  constructor(cfg, hooks = {}) {
    this.cfg = cfg
    this.hooks = hooks
    this.child = null
    this.state = 'stopped' // stopped | loading | ready | error | restarting | dead
    this.pending = new Map()
    this.nextId = 1
    this.restartAttempt = 0
    this.restartTimer = null
    this.healthyTimer = null
    this.disposed = false
    this.stderrTail = []
    // Set while a graceful idle exit is closing stdin and a new demand arrives.
    this.relaunchRequested = false
    this.queued = [] // requests that arrived during 'stopping', sent to the respawned child
  }

  start() {
    if (this.disposed || this.child) return
    const cfg = this.cfg
    const prefix = Array.isArray(cfg.pythonArgs) ? cfg.pythonArgs : ['-X', 'utf8']
    const args = [
      ...prefix,
      cfg.workerScript,
      '--db', cfg.dbPath,
      '--model', cfg.model,
      '--device', cfg.device,
      '--llm-model', cfg.llmModel,
      '--llm-base-url', cfg.llmBaseUrl,
      '--llm-timeout', String(cfg.llmTimeoutSec),
      '--llm-max-items', String(cfg.maxDistillItems),
    ]
    const env = {
      ...process.env,
      ...(cfg.workerEnv && typeof cfg.workerEnv === 'object' ? cfg.workerEnv : {}),
      PYTHONIOENCODING: 'utf-8',
      PYTHONUTF8: '1',
      HF_HOME: cfg.hfHome,
      HF_HUB_OFFLINE: '1',
      TRANSFORMERS_OFFLINE: '1',
      HF_HUB_DISABLE_TELEMETRY: '1',
      TOKENIZERS_PARALLELISM: 'false',
    }
    this.state = 'loading'
    let proc
    try {
      proc = spawn(cfg.pythonPath, args, {
        cwd: cfg.cwd || PLUGIN_ROOT,
        windowsHide: true,
        stdio: ['pipe', 'pipe', 'pipe'],
        env,
      })
    } catch (err) {
      this.state = 'stopped'
      this.hooks.onExit?.({ code: 'spawn_failed', message: errInfo(err).message })
      this._scheduleRestart()
      return
    }
    this.child = proc
    this.stderrTail = []
    let outBuf = ''
    proc.stdout.setEncoding('utf8')
    proc.stdout.on('data', (chunk) => {
      outBuf += chunk
      let idx
      while ((idx = outBuf.indexOf('\n')) >= 0) {
        const line = outBuf.slice(0, idx).replace(/\r$/, '')
        outBuf = outBuf.slice(idx + 1)
        if (line.trim()) this._onLine(line)
      }
      if (outBuf.length > 4_000_000) outBuf = '' // hostile/broken stream guard
    })
    let errBuf = ''
    proc.stderr.setEncoding('utf8')
    proc.stderr.on('data', (chunk) => {
      if (env.DSH_MEMORY_DEBUG === '1') {
        try { process.stderr.write(chunk) } catch { /* ignore */ }
      }
      errBuf += chunk
      let idx
      while ((idx = errBuf.indexOf('\n')) >= 0) {
        const line = errBuf.slice(0, idx).trim()
        errBuf = errBuf.slice(idx + 1)
        if (line) {
          this.stderrTail.push(line.slice(0, 300))
          if (this.stderrTail.length > 30) this.stderrTail.shift()
        }
      }
      if (errBuf.length > 200_000) errBuf = ''
    })
    proc.stdin.on('error', () => { /* EPIPE after exit is handled by the exit path */ })
    proc.on('error', (err) => {
      this._handleGone(proc, { code: err && err.code ? String(err.code) : 'spawn_error', signal: null, message: errInfo(err).message })
    })
    proc.on('exit', (code, signal) => {
      this._handleGone(proc, { code: code === null ? 'exited' : String(code), signal: signal || null, message: null })
    })
    // Requests that arrived during a graceful idle exit ride on this fresh child.
    if (this.queued.length) this._flushQueued()
  }

  _onLine(line) {
    let frame
    try {
      frame = JSON.parse(line)
    } catch {
      this.hooks.onBadFrame?.(line.slice(0, 120))
      return
    }
    if (!frame || typeof frame !== 'object') return
    if (frame.id === null || frame.id === undefined) {
      if (frame.event === 'model_ready') {
        this.state = 'ready'
        if (this.healthyTimer) clearTimeout(this.healthyTimer)
        this.healthyTimer = setTimeout(() => {
          this.healthyTimer = null
          if (this.state === 'ready') this.restartAttempt = 0
        }, Math.max(1000, Number(this.cfg.restartResetMs) || 60000))
        if (this.healthyTimer.unref) this.healthyTimer.unref()
        this.hooks.onReady?.(frame.result)
      } else if (frame.event === 'model_error') {
        this.state = 'error'
        this.hooks.onModelError?.(frame)
      }
      return
    }
    const entry = this.pending.get(frame.id)
    if (!entry) return // late response after timeout or unknown id: drop
    this.pending.delete(frame.id)
    clearTimeout(entry.timer)
    if (entry.signal && entry.onAbort) entry.signal.removeEventListener('abort', entry.onAbort)
    if (frame.ok === true) {
      entry.resolve(frame.result)
    } else {
      const e = frame.error && typeof frame.error === 'object' ? frame.error : {}
      if (frame.status === 'loading') this.state = 'loading'
      else if (frame.status === 'error') this.state = 'error'
      entry.reject(makeError(e.code || 'worker_error', e.message || e.code || 'worker request failed', {
        retryable: e.retryable !== undefined ? !!e.retryable : undefined,
        status: frame.status,
      }))
    }
    this._maybeQuiescent()
  }

  request(method, params = {}, { timeoutMs = 5000, signal } = {}) {
    if (this.disposed) return Promise.reject(makeError('disposed', 'memory worker is disposed'))
    // Any new RPC is activity: the host cancels its idle-exit countdown.
    try { this.hooks.onActive?.() } catch { /* idle bookkeeping must never break RPC */ }
    if (this.state === 'stopping') {
      // Graceful idle exit already ended stdin; never write into the dying child.
      // Remember the demand, let the exit path respawn exactly once, then send.
      this.relaunchRequested = true
      return new Promise((resolve, reject) => {
        if (signal && signal.aborted) { reject(makeError('aborted', 'request aborted')); return }
        const item = { method, params, opts: { timeoutMs, signal }, resolve, reject, signal: signal || null, onAbort: null, timer: null }
        // The RPC timeout counts from arrival, including the wait for the respawn.
        item.timer = setTimeout(() => {
          const i = this.queued.indexOf(item)
          if (i < 0) return
          this.queued.splice(i, 1)
          if (item.onAbort && item.signal) item.signal.removeEventListener('abort', item.onAbort)
          reject(makeError('timeout', `memory worker ${method} timed out after ${timeoutMs} ms`, { retryable: true }))
        }, Math.max(1, timeoutMs))
        if (signal) {
          item.onAbort = () => {
            const i = this.queued.indexOf(item)
            if (i >= 0) this.queued.splice(i, 1)
            clearTimeout(item.timer)
            reject(makeError('aborted', 'request aborted'))
          }
          signal.addEventListener('abort', item.onAbort, { once: true })
        }
        this.queued.push(item)
      })
    }
    return this._send(method, params, { timeoutMs, signal })
  }

  _send(method, params = {}, { timeoutMs = 5000, signal } = {}) {
    return new Promise((resolve, reject) => {
      if (this.disposed) { reject(makeError('disposed', 'memory worker is disposed')); return }
      const proc = this.child
      if (!proc || !proc.stdin || proc.stdin.destroyed || !proc.stdin.writable) {
        reject(makeError('worker_unavailable', 'memory worker is not running'))
        return
      }
      const id = 'r' + (this.nextId++)
      if (signal && signal.aborted) { reject(makeError('aborted', 'request aborted')); return }
      const entry = { resolve, reject, timer: null, signal: signal || null, onAbort: null, method }
      entry.timer = setTimeout(() => {
        if (!this.pending.has(id)) return
        this.pending.delete(id)
        if (entry.signal && entry.onAbort) entry.signal.removeEventListener('abort', entry.onAbort)
        reject(makeError('timeout', `memory worker ${method} timed out after ${timeoutMs} ms`, { retryable: true }))
        this._maybeQuiescent()
      }, Math.max(1, timeoutMs))
      if (signal) {
        entry.onAbort = () => {
          if (!this.pending.has(id)) return
          this.pending.delete(id)
          clearTimeout(entry.timer)
          reject(makeError('aborted', 'request aborted'))
          this._maybeQuiescent()
        }
        signal.addEventListener('abort', entry.onAbort, { once: true })
      }
      this.pending.set(id, entry)
      try {
        proc.stdin.write(JSON.stringify({ id, method, params }) + '\n')
      } catch (err) {
        this.pending.delete(id)
        clearTimeout(entry.timer)
        if (entry.signal && entry.onAbort) entry.signal.removeEventListener('abort', entry.onAbort)
        reject(makeError('worker_io', errInfo(err).message))
        this._maybeQuiescent()
      }
    })
  }

  _maybeQuiescent() {
    if (this.pending.size !== 0) return
    try { this.hooks.onQuiescent?.() } catch { /* idle bookkeeping must never break RPC */ }
  }

  _flushQueued() {
    if (!this.queued.length || this.disposed) return
    const items = this.queued.splice(0)
    for (const item of items) {
      clearTimeout(item.timer)
      if (item.onAbort && item.signal) item.signal.removeEventListener('abort', item.onAbort)
      this._send(item.method, item.params, item.opts).then(item.resolve, item.reject)
    }
  }

  /** Ask for a running child: used when a demand lands while stdin is already closing. */
  requestRelaunch() {
    if (this.disposed) return
    if (this.state === 'stopping') { this.relaunchRequested = true; return }
    if (!this.child && this.state !== 'restarting' && this.state !== 'dead') this.start()
  }

  _rejectAll(err) {
    for (const [, entry] of this.pending) {
      clearTimeout(entry.timer)
      if (entry.signal && entry.onAbort) entry.signal.removeEventListener('abort', entry.onAbort)
      entry.reject(err)
    }
    this.pending.clear()
    this._maybeQuiescent()
  }

  _handleGone(proc, info) {
    if (this.child !== proc) return
    const wasIdleStopping = this.state === 'stopping'
    this.child = null
    if (this.healthyTimer) { clearTimeout(this.healthyTimer); this.healthyTimer = null }
    this._rejectAll(makeError('worker_exited', `memory worker exited (code=${info.code}, signal=${info.signal})`, { retryable: true }))
    if (this.state !== 'error') this.state = 'stopped'
    this.hooks.onExit?.({ ...info, stderrTail: this.stderrTail.slice(-3), ...(wasIdleStopping ? { reason: 'idle' } : {}) })
    if (this.disposed) return
    if (wasIdleStopping) {
      // Our own graceful idle exit: never counts as a crash, consumes no restart budget.
      this.restartAttempt = 0
      if (this.relaunchRequested) {
        this.relaunchRequested = false
        this.hooks.onRelaunch?.({ reason: 'demand_during_idle_exit' })
        this.start()
      }
      return
    }
    this._scheduleRestart()
  }

  _scheduleRestart() {
    if (this.disposed || this.restartTimer) return
    const max = Math.max(0, Number(this.cfg.maxRestarts) || 0)
    if (this.restartAttempt >= max) {
      this.state = 'dead'
      this.hooks.onGiveUp?.({ attempts: this.restartAttempt })
      return
    }
    const delays = Array.isArray(this.cfg.restartDelaysMs) && this.cfg.restartDelaysMs.length
      ? this.cfg.restartDelaysMs
      : [1000, 2000, 5000, 10000, 30000]
    const delay = delays[Math.min(this.restartAttempt, delays.length - 1)]
    this.restartAttempt += 1
    this.state = 'restarting'
    this.hooks.onRestart?.(this.restartAttempt, delay)
    this.restartTimer = setTimeout(() => {
      this.restartTimer = null
      if (this.disposed) return
      this.start()
    }, delay)
  }

  /**
   * Graceful close shared by dispose() and idle exit:
   * stdin.end() -> wait for 'exit' -> terminate after 2s -> SIGKILL after another 1.5s.
   */
  _closeProc(proc, onClosed) {
    let done = false
    let killTimer = null
    let forceTimer = null
    const finish = () => {
      if (done) return
      done = true
      clearTimeout(killTimer)
      clearTimeout(forceTimer)
      try { onClosed?.() } catch { /* ignore */ }
    }
    proc.once('exit', finish)
    try { proc.stdin.end() } catch { /* ignore */ }
    killTimer = setTimeout(() => {
      try { proc.kill() } catch { /* ignore */ }
      forceTimer = setTimeout(() => {
        try { proc.kill('SIGKILL') } catch { /* ignore */ }
        finish()
      }, 1500)
    }, 2000)
  }

  /** Host asks for a graceful idle exit; returns false when not eligible. */
  startIdleExit() {
    if (this.disposed || !this.child || this.state === 'stopping') return false
    if (this.pending.size > 0) return false
    const proc = this.child
    this.state = 'stopping'
    this.relaunchRequested = false
    this.hooks.onIdleExit?.({ pid: proc.pid })
    this._closeProc(proc, () => {
      if (this.state === 'stopping') this.state = 'stopped'
    })
    return true
  }

  dispose() {
    this.disposed = true
    if (this.restartTimer) { clearTimeout(this.restartTimer); this.restartTimer = null }
    if (this.healthyTimer) { clearTimeout(this.healthyTimer); this.healthyTimer = null }
    const queued = this.queued.splice(0)
    for (const item of queued) {
      clearTimeout(item.timer)
      if (item.onAbort && item.signal) item.signal.removeEventListener('abort', item.onAbort)
      item.reject(makeError('disposed', 'memory worker disposed'))
    }
    const proc = this.child
    this._rejectAll(makeError('disposed', 'memory worker disposed'))
    if (!proc) { this.state = 'stopped'; return Promise.resolve() }
    return new Promise((resolve) => {
      this._closeProc(proc, () => {
        this.state = 'stopped'
        resolve()
      })
    })
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// Plugin
// ═══════════════════════════════════════════════════════════════════════════

export function apply(ctx, config = {}) {
  const cfg = { ...DEFAULTS }
  if (config && typeof config === 'object') {
    for (const [key, value] of Object.entries(config)) {
      if (value !== undefined) cfg[key] = value
    }
  }
  cfg.pendingDir = cfg.pendingDir || DEFAULTS.pendingDir
  cfg.auditPath = cfg.auditPath || DEFAULTS.auditPath
  cfg.cwd = cfg.cwd || PLUGIN_ROOT
  cfg.idleMs = Math.max(0, Number(cfg.idleSeconds) || 0) * 1000
  cfg.batchTurns = Math.max(1, Math.floor(Number(cfg.batchTurns) || 1))
  const idleExitRaw = cfg.workerIdleMs === null || cfg.workerIdleMs === undefined || cfg.workerIdleMs === ''
    ? NaN
    : Number(cfg.workerIdleMs)
  cfg.workerIdleMs = Number.isFinite(idleExitRaw) && idleExitRaw >= 0 ? idleExitRaw : DEFAULTS.workerIdleMs

  let disposed = false

  // ---- audit log (JSONL, never the session log) ---------------------------
  function audit(record) {
    try {
      mkdirSync(dirname(cfg.auditPath), { recursive: true })
      try {
        const st = statSync(cfg.auditPath)
        if (cfg.auditMaxBytes > 0 && st.size >= cfg.auditMaxBytes) renameSync(cfg.auditPath, cfg.auditPath + '.1')
      } catch { /* no file yet */ }
      appendFileSync(cfg.auditPath, JSON.stringify({ at: nowIso(), ...record }) + '\n', 'utf8')
    } catch { /* auditing must never break a turn */ }
  }

  // ---- worker -------------------------------------------------------------
  const worker = new WorkerClient(cfg, {
    onReady: () => {
      audit({ kind: 'worker', event: 'model_ready' })
      onWorkerReady()
    },
    onModelError: (frame) => {
      audit({ kind: 'worker', event: 'model_error', error: errInfo(frame && frame.error) })
    },
    onExit: (info) => {
      audit({
        kind: 'worker',
        event: 'exit',
        code: info.code,
        signal: info.signal,
        stderrTail: info.stderrTail || [],
        ...(info.reason ? { reason: info.reason } : {}),
      })
    },
    onRestart: (attempt, delayMs) => audit({ kind: 'worker', event: 'restart_scheduled', attempt, delayMs }),
    onGiveUp: (info) => audit({ kind: 'worker', event: 'give_up', attempts: info.attempts }),
    onBadFrame: (snippet) => audit({ kind: 'worker', event: 'bad_frame', snippet }),
    onIdleExit: ({ pid }) => audit({ kind: 'worker', event: 'idle_exit', pid, idleMs: cfg.workerIdleMs }),
    onRelaunch: ({ reason }) => audit({ kind: 'worker', event: 'relaunch', reason }),
    onActive: () => cancelIdleExit(),
    onQuiescent: () => maybeArmIdleExit(),
  })

  // ═════════════════════════════════════════════════════════════════════════
  // Recall injection
  // ═════════════════════════════════════════════════════════════════════════
  const recalledIdsBySession = new Map() // sid -> Set<memoryId>

  ctx.on('agent/pre-step', async (payload, next) => {
    const decision = await next()
    if (!cfg.inject) return decision
    let baseAudit = { kind: 'recall' }
    try {
      const rawSessionId = payload?.agent?.session?.id
      const sessionId = rawSessionId !== undefined && rawSessionId !== null ? String(rawSessionId) : null
      baseAudit = {
        kind: 'recall',
        sessionId,
        turn: payload?.turn ?? null,
        step: payload?.step ?? null,
      }
      if (!decision || decision.kind !== 'enter') return decision
      if (!payload || payload.step !== 1) return decision
      if (payload.signal && payload.signal.aborted) return decision
      const messages = Array.isArray(decision.messages) ? decision.messages : []
      let anchorIndex = -1
      const texts = []
      for (let i = 0; i < messages.length; i++) {
        const m = messages[i]
        if (!isHumanMessage(m)) continue
        const text = extractText(m).trim()
        if (!text) continue
        if (anchorIndex < 0) anchorIndex = i
        texts.push(text)
      }
      if (anchorIndex < 0) return decision
      const fullQuery = texts.join('\n')
      const query = truncateText(fullQuery, cfg.maxQueryChars).trim()
      if (!query) return decision
      baseAudit = { ...baseAudit, queryChars: query.length }
      const t0 = Date.now()
      const skip = (outcome, reason, extra = {}) => {
        audit({ ...baseAudit, hits: [], injected: false, injectedChars: 0, outcome, reason, elapsedMs: Date.now() - t0, ...extra })
        return decision
      }
      if (worker.state !== 'ready') {
        const reason = worker.state === 'loading' ? 'model_loading' : worker.state === 'error' ? 'model_error' : worker.state === 'restarting' ? 'worker_restarting' : 'worker_unavailable'
        return skip('skipped', reason, { workerState: worker.state })
      }
      const frameOverhead = RECALL_HEAD.length + RECALL_TAIL.length
      const perItemOverhead = 4 // "- " + "\n"
      const contentBudget = Math.max(0, cfg.budgetChars - frameOverhead - perItemOverhead * cfg.topK)
      let result
      try {
        result = await worker.request(
          'recall',
          { query, top_k: cfg.topK, min_score: cfg.minScore, budget_chars: contentBudget },
          { timeoutMs: cfg.recallTimeoutMs, signal: payload.signal },
        )
      } catch (err) {
        const info = errInfo(err)
        const outcome = info.code === 'timeout' ? 'timeout' : info.code === 'aborted' ? 'aborted' : 'error'
        return skip(outcome, info.code, { message: info.message })
      }
      const items = Array.isArray(result && result.items) ? result.items : []
      const hits = items
        .filter((it) => it && typeof it.id === 'string' && typeof it.content === 'string')
        .map((it) => ({ id: it.id, score: typeof it.score === 'number' ? it.score : null, chars: it.content.length }))
      if (hits.length === 0) return skip('no_hit', 'no_hit_above_threshold', { minScore: cfg.minScore })
      const seenIds = cfg.dedupePerSession && sessionId ? recalledIdsBySession.get(sessionId) : null
      const dedupedIds = []
      const freshItems = []
      for (const it of items) {
        if (!it || typeof it.id !== 'string' || typeof it.content !== 'string') continue
        if (seenIds && seenIds.has(it.id)) {
          dedupedIds.push(it.id)
          continue
        }
        freshItems.push(it)
      }
      if (freshItems.length === 0) {
        return skip('no_hit', 'all_deduped', { hits, dedupedIds, dedupedCount: dedupedIds.length })
      }
      const lines = []
      const injectedIds = []
      let bodyLen = 0
      for (const it of freshItems) {
        const content = sanitizeRecallContent(it.content)
        const line = '- ' + content + '\n'
        if (frameOverhead + bodyLen + line.length > cfg.budgetChars) continue
        bodyLen += line.length
        lines.push(line)
        injectedIds.push(it.id)
      }
      if (lines.length === 0) {
        return skip('no_hit', 'budget_exhausted', {
          budgetChars: cfg.budgetChars,
          hits,
          ...(dedupedIds.length ? { dedupedIds, dedupedCount: dedupedIds.length } : {}),
        })
      }
      const text = RECALL_HEAD + lines.join('') + RECALL_TAIL
      const recallMessage = {
        id: randomUUID(),
        role: 'user',
        content: [{ type: 'text', text }],
        source: { kind: 'memory-recall', form: 'recall' },
      }
      const nextMessages = [...messages.slice(0, anchorIndex), recallMessage, ...messages.slice(anchorIndex)]
      if (cfg.dedupePerSession && sessionId) {
        let set = recalledIdsBySession.get(sessionId)
        if (!set) {
          set = new Set()
          recalledIdsBySession.set(sessionId, set)
        }
        for (const id of injectedIds) set.add(id)
      }
      audit({
        ...baseAudit,
        hits,
        injectedIds,
        ...(dedupedIds.length ? { dedupedIds, dedupedCount: dedupedIds.length } : {}),
        injected: true,
        injectedChars: text.length,
        outcome: 'injected',
        reason: null,
        elapsedMs: Date.now() - t0,
      })
      return { ...decision, messages: nextMessages }
    } catch (err) {
      try {
        audit({ ...baseAudit, hits: [], injected: false, injectedChars: 0, outcome: 'error', reason: 'internal', message: errInfo(err).message })
      } catch { /* ignore */ }
      return decision
    }
  })

  // ═════════════════════════════════════════════════════════════════════════
  // Capture + pending queue + background distillation
  // ═════════════════════════════════════════════════════════════════════════
  const activeTurns = new Map() // sid -> { turn, users: [{rpcId,text}], assistant: [{step,text}] }
  const pending = new Map() // record.id -> record
  const lastCompletionAt = new Map() // sid -> ms
  const sessionTimers = new Map() // sid -> timer
  const sessionBusyUntil = new Map() // sid -> ms; a busy batch for this session is not re-dispatched before then
  let inFlight = null // { sid, ids }
  let idleExitTimer = null // armed only while the worker is running and nothing needs it

  function pendingPath(id) {
    return join(cfg.pendingDir, id + '.json')
  }

  function writePending(record) {
    mkdirSync(cfg.pendingDir, { recursive: true })
    const path = pendingPath(record.id)
    const tmp = path + '.tmp'
    writeFileSync(tmp, JSON.stringify(record, null, 1), 'utf8')
    renameSync(tmp, path)
  }

  function removeRecord(id) {
    pending.delete(id)
    try { unlinkSync(pendingPath(id)) } catch { /* already gone */ }
  }

  function recordsFor(sid) {
    const out = []
    for (const rec of pending.values()) if (rec.session_id === sid) out.push(rec)
    return out
  }

  function freshFor(sid) {
    return recordsFor(sid)
      .filter((r) => r.state === 'pending')
      .sort((a, b) => (a.turn - b.turn) || String(a.completed_at).localeCompare(String(b.completed_at)))
  }

  function loadPending() {
    try {
      mkdirSync(cfg.pendingDir, { recursive: true })
      for (const fname of readdirSync(cfg.pendingDir)) {
        if (!fname.endsWith('.json')) continue
        try {
          const rec = JSON.parse(readFileSync(join(cfg.pendingDir, fname), 'utf8'))
          if (!rec || rec.schema !== 1 || typeof rec.id !== 'string' || typeof rec.session_id !== 'string'
            || typeof rec.turn !== 'number' || typeof rec.user_text !== 'string' || typeof rec.assistant_text !== 'string') {
            throw new Error('invalid pending record shape')
          }
          if (rec.state !== 'pending' && rec.state !== 'failed') rec.state = 'pending'
          // Non-retryable failures (missing credentials, auth) are not retried in a
          // tight loop, but get one fresh attempt after a restart with fixed config.
          const revived = rec.state === 'failed' && (rec.next_retry_at === null || rec.next_retry_at === undefined)
          if (revived) rec.state = 'pending'
          if (rec.id + '.json' !== fname) rec.id = fname.slice(0, -5)
          pending.set(rec.id, rec)
          if (revived) {
            try { writePending(rec) } catch { /* keep in-memory pending anyway */ }
            audit({ kind: 'ingest', event: 'revived_failed', id: rec.id, sessionId: rec.session_id })
          }
          const at = Date.parse(rec.completed_at)
          if (Number.isFinite(at)) {
            const prev = lastCompletionAt.get(rec.session_id) || 0
            if (at > prev) lastCompletionAt.set(rec.session_id, at)
          }
        } catch (err) {
          audit({ kind: 'ingest', event: 'corrupt_pending', file: fname, message: errInfo(err).message })
          try { renameSync(join(cfg.pendingDir, fname), join(cfg.pendingDir, fname + '.corrupt')) } catch { /* ignore */ }
        }
      }
    } catch (err) {
      audit({ kind: 'ingest', event: 'load_failed', message: errInfo(err).message })
    }
  }

  function finalizeTurn(sid, active) {
    if (!active.users.length) return
    const userRaw = active.users.map((u) => u.text).join('\n').trim()
    const assistantParts = active.assistant.slice().sort((a, b) => (a.step ?? 0) - (b.step ?? 0))
    const assistantRaw = assistantParts.map((a) => a.text).join('\n\n').trim()
    if (!userRaw) return
    if (!assistantRaw) {
      audit({ kind: 'ingest', event: 'skipped', sessionId: sid, turn: active.turn, reason: 'no_assistant_text' })
      return
    }
    const userText = truncateText(userRaw, cfg.maxUserChars)
    const assistantText = truncateText(assistantRaw, cfg.maxAssistantChars)
    const completedAt = nowIso()
    const id = `${safeNamePart(sid)}-${createHash('sha1').update(String(sid)).digest('hex').slice(0, 8)}-t${active.turn}-${Date.now()}-${randomUUID().slice(0, 8)}`
    const record = {
      schema: 1,
      id,
      session_id: sid,
      turn: active.turn,
      completed_at: completedAt,
      user_text: userText,
      assistant_text: assistantText,
      users: active.users.map((u) => ({ rpcId: u.rpcId, chars: u.text.length })),
      assistant_parts: assistantParts.map((p) => ({ step: p.step, chars: p.text.length })),
      truncated: { user: userText.length < userRaw.length, assistant: assistantText.length < assistantRaw.length },
      state: 'pending',
      attempts: 0,
      batch_id: null,
      last_error: null,
      next_retry_at: null,
    }
    try {
      writePending(record)
    } catch (err) {
      audit({ kind: 'ingest', event: 'persist_failed', sessionId: sid, turn: active.turn, message: errInfo(err).message })
      return
    }
    pending.set(id, record)
    lastCompletionAt.set(sid, Date.now())
    audit({ kind: 'ingest', event: 'enqueued', id, sessionId: sid, turn: active.turn, userChars: userText.length, assistantChars: assistantText.length })
    if (!cfg.autoWrite) return
    if (freshFor(sid).length >= cfg.batchTurns) {
      setImmediate(() => runSession(sid))
    } else {
      scheduleSession(sid)
    }
  }

  function onSessionEvent(session, event) {
    if (disposed || !cfg.capture) return
    try {
      const sid = session && session.id !== undefined && session.id !== null ? String(session.id) : ''
      if (!sid || !event || typeof event.type !== 'string') return
      const data = event.data || {}
      if (event.type === 'turn/start') {
        activeTurns.set(sid, { turn: data.turn, users: [], assistant: [] })
        return
      }
      const active = activeTurns.get(sid)
      if (!active) return
      if (event.type === 'user/message') {
        if (!isHumanMessage(data)) return
        const text = extractText(data).trim()
        if (text) active.users.push({ rpcId: data.source.rpcId, text })
        return
      }
      if (event.type === 'assistant/message') {
        if (data.turn !== active.turn) return
        const msg = data.message
        if (!msg || msg.role !== 'assistant' || !msg.source || msg.source.kind !== 'model') return
        const text = extractText(msg).trim()
        if (text) active.assistant.push({ step: typeof data.step === 'number' ? data.step : null, text })
        return
      }
      if (event.type === 'turn/end') {
        if (data.turn !== active.turn) return
        activeTurns.delete(sid)
        const reasonKind = data.reason && data.reason.kind
        if (reasonKind !== 'completed') {
          audit({ kind: 'ingest', event: 'discarded', sessionId: sid, turn: active.turn, reason: String(reasonKind || 'unknown') })
          return
        }
        finalizeTurn(sid, active)
      }
    } catch (err) {
      audit({ kind: 'ingest', event: 'capture_error', message: errInfo(err).message })
    }
  }

  // ---- scheduler ----------------------------------------------------------
  function lastCompletionMs(sid, fresh) {
    const stored = lastCompletionAt.get(sid)
    if (typeof stored === 'number' && Number.isFinite(stored)) return stored
    if (fresh && fresh.length) {
      const parsed = Date.parse(fresh[fresh.length - 1].completed_at)
      if (Number.isFinite(parsed)) return parsed
    }
    return Date.now()
  }

  /** Remaining ms of a busy hold for this session (0 = not held; expired holds are dropped). */
  function busyHoldMs(sid, now) {
    const until = sessionBusyUntil.get(sid)
    if (until === undefined) return 0
    if (until <= now) { sessionBusyUntil.delete(sid); return 0 }
    return until - now
  }

  function dueDecision(sid, now) {
    // Another process is distilling this session's batch: wait for the hold to expire.
    if (busyHoldMs(sid, now) > 0) return null
    const failedDue = recordsFor(sid)
      .filter((r) => r.state === 'failed' && typeof r.next_retry_at === 'number' && r.next_retry_at <= now)
      .sort((a, b) => a.next_retry_at - b.next_retry_at)
    if (failedDue.length) return failedDue.slice(0, cfg.batchTurns)
    const fresh = freshFor(sid)
    if (!fresh.length) return null
    if (fresh.length >= cfg.batchTurns) return fresh.slice(0, cfg.batchTurns)
    const last = lastCompletionMs(sid, fresh)
    if (now - last >= cfg.idleMs) return fresh.slice(0, cfg.batchTurns)
    return null
  }

  function nextDueAt(sid, now) {
    const holdMs = busyHoldMs(sid, now)
    if (holdMs > 0) return now + holdMs
    let best = Infinity
    const fresh = freshFor(sid)
    if (fresh.length >= cfg.batchTurns) best = now
    else if (fresh.length > 0) {
      const last = lastCompletionMs(sid, fresh)
      best = Math.min(best, last + cfg.idleMs)
    }
    for (const r of recordsFor(sid)) {
      if (r.state === 'failed' && typeof r.next_retry_at === 'number') best = Math.min(best, r.next_retry_at)
    }
    return best
  }

  function clearSessionTimer(sid) {
    const t = sessionTimers.get(sid)
    if (t) { clearTimeout(t); sessionTimers.delete(sid) }
  }

  function scheduleSession(sid) {
    if (disposed || !cfg.autoWrite) return
    clearSessionTimer(sid)
    if (inFlight) return
    const now = Date.now()
    if (dueDecision(sid, now)) {
      cancelIdleExit()
      if (worker.state === 'ready') {
        setImmediate(() => runSession(sid))
        return
      }
      // Worker may be stopped (idle exit) or still loading: start/respawn on demand,
      // keep the records pending, and retry; onReady also reschedules.
      ensureWorkerStarted()
      // Not ready yet: keep the records pending and try again later; onReady also reschedules.
      sessionTimers.set(sid, setTimeout(() => { sessionTimers.delete(sid); runSession(sid) }, Math.max(500, cfg.deferMs)))
      return
    }
    const at = nextDueAt(sid, now)
    if (!Number.isFinite(at)) return
    const delay = Math.max(0, Math.min(0x7fffffff, at - now))
    sessionTimers.set(sid, setTimeout(() => { sessionTimers.delete(sid); runSession(sid) }, delay))
  }

  function rescheduleAll() {
    if (disposed || !cfg.autoWrite) return
    const sids = new Set()
    for (const rec of pending.values()) sids.add(rec.session_id)
    for (const sid of sids) scheduleSession(sid)
    maybeArmIdleExit()
  }

  function onWorkerReady() {
    if (cfg.autoWrite) rescheduleAll()
    maybeArmIdleExit()
  }

  // ---- idle-exit state machine ---------------------------------------------
  function cancelIdleExit() {
    if (idleExitTimer) { clearTimeout(idleExitTimer); idleExitTimer = null }
  }

  /** True when the worker is needed right now: a distill in flight, or work already due. */
  function dueWorkExists(now) {
    if (inFlight) return true
    if (!cfg.autoWrite) return false
    const sids = new Set()
    for (const rec of pending.values()) sids.add(rec.session_id)
    for (const sid of sids) {
      if (dueDecision(sid, now)) return true
    }
    return false
  }

  /**
   * (Re)arm the idle countdown. Called when an RPC settles, after a distill ends,
   * after rescheduleAll looked at remaining work, and when a worker becomes ready.
   * Future session timers (e.g. idleSeconds=180) do NOT keep the worker alive.
   */
  function maybeArmIdleExit() {
    if (disposed) return
    cancelIdleExit()
    if (!worker.child) return
    if (worker.state === 'stopping' || worker.state === 'restarting' || worker.state === 'dead') return
    if (worker.pending.size > 0 || inFlight) return
    if (dueWorkExists(Date.now())) return
    const delay = Math.min(0x7fffffff, Math.max(0, cfg.workerIdleMs))
    idleExitTimer = setTimeout(onIdleExitElapsed, delay)
    if (idleExitTimer.unref) idleExitTimer.unref()
  }

  function onIdleExitElapsed() {
    idleExitTimer = null
    if (disposed) return
    if (!worker.child || worker.state === 'stopping') return
    if (worker.pending.size > 0 || inFlight) return
    if (dueWorkExists(Date.now())) {
      // Work became due in the same tick the countdown elapsed: serve it instead.
      rescheduleAll()
      return
    }
    worker.startIdleExit()
  }

  function markFailed(batchId, ids, error, delayMs) {
    const now = Date.now()
    const retryable = error.retryable !== false
    for (const id of ids) {
      const rec = pending.get(id)
      if (!rec) continue
      rec.state = 'failed'
      rec.attempts = (rec.attempts || 0) + 1
      rec.batch_id = batchId
      rec.last_error = { code: error.code || 'distill_failed', message: String(error.message || '').slice(0, 400), retryable }
      rec.failed_at = nowIso()
      rec.next_retry_at = retryable ? now + delayMs : null
      try { writePending(rec) } catch (err) {
        audit({ kind: 'ingest', event: 'persist_failed', id, message: errInfo(err).message })
      }
    }
  }

  function busyRetryDelayMs(serverMs) {
    const minRaw = Number(cfg.busyRetryMinMs)
    const maxRaw = Number(cfg.busyRetryMaxMs)
    const min = Number.isFinite(minRaw) && minRaw > 0 ? minRaw : DEFAULTS.busyRetryMinMs
    const max = Number.isFinite(maxRaw) && maxRaw >= min ? maxRaw : Math.max(min, DEFAULTS.busyRetryMaxMs)
    const fallbackRaw = Number(cfg.busyRetryMs)
    const fallback = Number.isFinite(fallbackRaw) && fallbackRaw > 0 ? fallbackRaw : DEFAULTS.busyRetryMs
    const wanted = Number.isFinite(serverMs) && serverMs > 0 ? serverMs : fallback
    return Math.max(min, Math.min(max, wanted))
  }

  function onDistillResult(batchId, sid, ids, result, elapsedMs) {
    inFlight = null
    if (disposed) return
    const status = result && typeof result.status === 'string' ? result.status : 'failed'
    if (status === 'busy') {
      // Another process (CLI or a second host) holds this batch's lease in memory.db.
      // Nothing is wrong with the batch: keep every pending record exactly as it is
      // (state stays pending/failed, attempts and last_error untouched), just wait a
      // short, bounded delay before asking again. The winner's done result will be
      // served from the ledger cache on the retry.
      const delayMs = busyRetryDelayMs(result && result.retry_after_ms)
      sessionBusyUntil.set(sid, Date.now() + delayMs)
      audit({ kind: 'distill', event: 'busy', batchId, sessionId: sid, ids, status: 'busy', retryAfterMs: delayMs, elapsedMs })
      rescheduleAll()
      return
    }
    sessionBusyUntil.delete(sid)
    const saved = Array.isArray(result && result.saved) ? result.saved : []
    const rejected = Array.isArray(result && result.rejected) ? result.rejected : []
    const error = result && result.error ? result.error : null
    audit({
      kind: 'distill',
      event: 'result',
      batchId,
      sessionId: sid,
      ids,
      status,
      extracted: result && result.extracted,
      saved: saved.map((s) => ({ index: s.index, id: s.id, chars: s.chars })),
      rejected: rejected.map((r) => ({ index: r.index, reason: r.reason, ...(r.match ? { match: r.match } : {}) })),
      droppedOverLimit: result && result.dropped_over_limit,
      error,
      llmMs: result && result.llm_ms,
      usage: result && result.usage,
      elapsedMs,
    })
    if (status === 'done') {
      for (const id of ids) removeRecord(id)
    } else {
      const err = error && typeof error === 'object'
        ? error
        : { code: status === 'partial' ? 'partial_failure' : 'distill_failed', message: `distill returned ${status}`, retryable: true }
      const delayMs = err.retryable === false ? 0 : err.code === 'model_loading' ? cfg.deferMs : cfg.retryFailedMs
      markFailed(batchId, ids, err, delayMs)
    }
    rescheduleAll()
  }

  function onDistillError(batchId, sid, ids, err, elapsedMs) {
    inFlight = null
    if (disposed) return
    sessionBusyUntil.delete(sid)
    const info = errInfo(err)
    const retryable = info.retryable !== undefined ? info.retryable : true
    const error = { code: info.code, message: info.message, retryable }
    audit({ kind: 'distill', event: 'error', batchId, sessionId: sid, ids, error, elapsedMs })
    let delayMs = cfg.retryFailedMs
    if (info.code === 'worker_unavailable' || info.code === 'worker_exited' || info.code === 'timeout' || info.code === 'worker_io') {
      delayMs = Math.min(cfg.retryFailedMs, Math.max(cfg.deferMs, 15000))
    } else if (info.code === 'model_loading') {
      delayMs = cfg.deferMs
    }
    markFailed(batchId, ids, error, delayMs)
    rescheduleAll()
  }

  function runSession(sid) {
    if (disposed || !cfg.autoWrite) return
    clearSessionTimer(sid)
    if (inFlight) return
    const now = Date.now()
    const batch = dueDecision(sid, now)
    if (!batch) { scheduleSession(sid); return }
    cancelIdleExit()
    if (worker.state !== 'ready') {
      ensureWorkerStarted()
      sessionTimers.set(sid, setTimeout(() => { sessionTimers.delete(sid); runSession(sid) }, Math.max(500, cfg.deferMs)))
      return
    }
    const ids = batch.map((r) => r.id)
    const batchId = batchIdForIds(ids)
    inFlight = { sid, ids }
    const turns = batch.map((r) => ({ session_id: r.session_id, turn: r.turn, user: r.user_text, assistant: r.assistant_text }))
    const t0 = Date.now()
    worker.request('distill', {
      batch_id: batchId,
      turns,
      model: cfg.llmModel,
      base_url: cfg.llmBaseUrl,
      timeout: cfg.llmTimeoutSec,
      max_items: cfg.maxDistillItems,
    }, { timeoutMs: cfg.distillTimeoutMs }).then(
      (result) => onDistillResult(batchId, sid, ids, result, Date.now() - t0),
      (err) => onDistillError(batchId, sid, ids, err, Date.now() - t0),
    )
  }

  // ═════════════════════════════════════════════════════════════════════════
  // Tools
  // ═════════════════════════════════════════════════════════════════════════
  const TEXT_OUTPUT = {
    schema: {
      type: 'object',
      properties: { text: { type: 'string' } },
      required: ['text'],
      additionalProperties: false,
    },
    render: (args, value) => [{ type: 'text', text: String(value && value.text != null ? value.text : '') }],
  }

  function toolTimeout(ms) {
    return Math.max(cfg.toolTimeoutMs, ms)
  }

  function ensureWorkerStarted() {
    if (disposed || worker.disposed) return
    cancelIdleExit()
    if (worker.state === 'stopping') { worker.requestRelaunch(); return }
    if (!worker.child && worker.state !== 'restarting' && worker.state !== 'dead') {
      audit({ kind: 'worker', event: 'lazy_start' })
      worker.start()
    }
  }

  function registerTools(child) {
    const tools = child && child.tools ? child.tools : null
    if (!tools || typeof tools.register !== 'function') return

    tools.register({
      name: 'memory_search',
      description: '查长期记忆库：需要回忆过去的人、事、决定、教训或偏好时用。向量优先，关键词兜底。',
      parameters: {
        type: 'object',
        properties: {
          query: { type: 'string', description: '要查的主题或问题，用自然语言' },
          top_k: { type: 'integer', minimum: 1, maximum: 20, description: '返回条数，默认 5' },
        },
        required: ['query'],
        additionalProperties: false,
      },
      output: TEXT_OUTPUT,
      async execute(args, exec) {
        const query = typeof (args && args.query) === 'string' ? args.query.trim() : ''
        if (!query) return { text: 'query 不能为空。' }
        ensureWorkerStarted()
        let topK = Number.isInteger(args && args.top_k) ? args.top_k : cfg.topK
        topK = Math.min(20, Math.max(1, topK))
        const signal = exec && exec.signal
        const fmt = (items, mode) => items.map((it, i) => {
          const score = typeof it.score === 'number' ? it.score.toFixed(4) : '?'
          const content = typeof it.content === 'string' ? it.content : ''
          return `${i + 1}. [${it.id}] score=${score} chars=${content.length}${mode === 'keyword' ? ' mode=keyword' : ''}\n${content}`
        }).join('\n\n')
        const keyword = async (note) => {
          try {
            const res = await worker.request('search', { query, top_k: topK }, { timeoutMs: toolTimeout(cfg.searchTimeoutMs), signal })
            const items = Array.isArray(res && res.items) ? res.items : []
            if (!items.length) return { text: `${note}关键词检索也没有命中。` }
            return { text: `${note}关键词检索命中 ${items.length} 条（score 是关键词分，不是余弦）：\n\n${fmt(items, 'keyword')}` }
          } catch (err) {
            return { text: `记忆检索不可用（${errInfo(err).code}）：worker 无响应或已停止。` }
          }
        }
        if (worker.state !== 'ready') {
          return keyword(`向量模型状态：${worker.state}；`)
        }
        try {
          const res = await worker.request('recall', { query, top_k: topK, min_score: cfg.minScore, budget_chars: null }, { timeoutMs: toolTimeout(cfg.recallTimeoutMs), signal })
          const items = Array.isArray(res && res.items) ? res.items : []
          if (items.length) return { text: `向量检索命中 ${items.length} 条（min_score=${cfg.minScore}）：\n\n${fmt(items, 'vector')}` }
          return { text: `向量检索没有相关度 ≥ ${cfg.minScore} 的记忆。` }
        } catch (err) {
          const info = errInfo(err)
          return keyword(`向量检索不可用（${info.code}）；`)
        }
      },
    })

    tools.register({
      name: 'memory_save',
      description: '把一条值得长期记住的事实、决定、教训或偏好写进记忆库（过查重闸）。',
      parameters: {
        type: 'object',
        properties: {
          content: { type: 'string', description: '一条独立成立的记忆正文，一段话讲一件事' },
          kind: { type: 'string', enum: ['work', 'life', 'mixed'], description: 'work=怎么干的；life=发生了什么；mixed=判不准' },
          tags: { type: 'array', items: { type: 'string' }, description: '可选标签' },
          mtype: { type: 'string', description: '可选：fact/decision/lesson/preference/note 等' },
        },
        required: ['content'],
        additionalProperties: false,
      },
      output: TEXT_OUTPUT,
      async execute(args, exec) {
        const content = typeof (args && args.content) === 'string' ? args.content : ''
        if (!content.trim()) return { text: '未写入：content 为空。' }
        ensureWorkerStarted()
        const params = {
          content,
          source: { via: 'manual', at: nowIso(), tool: 'memory_save' },
        }
        if (args.kind !== undefined) params.kind = args.kind
        if (args.tags !== undefined) params.tags = args.tags
        if (args.mtype !== undefined) params.mtype = args.mtype
        try {
          const res = await worker.request('gate_save', params, { timeoutMs: cfg.saveTimeoutMs, signal: exec && exec.signal })
          if (res && res.saved) {
            const kind = res.memory && res.memory.kind ? `, kind=${res.memory.kind}` : ''
            return { text: `已写入记忆 ${res.id}（chars=${res.chars}${kind}）。` }
          }
          let msg = `未写入：${(res && res.reason) || 'rejected'}`
          if (res && res.detail) msg += ` — ${res.detail}`
          if (res && res.match && res.match.id) msg += `（最相近：${res.match.id}，score=${res.match.score}）`
          return { text: msg + '。' }
        } catch (err) {
          const info = errInfo(err)
          return { text: `写入失败（${info.code}）：${info.message}` }
        }
      },
    })

    tools.register({
      name: 'memory_forget',
      description: '按 id 软删除一条记错的或不再需要的长期记忆（标为 deleted，不再参与召回/检索，保留审计记录）。',
      parameters: {
        type: 'object',
        properties: {
          id: { type: 'string', description: 'memory_search 返回的记忆 id，形如 mem_...' },
        },
        required: ['id'],
        additionalProperties: false,
      },
      output: TEXT_OUTPUT,
      async execute(args, exec) {
        const id = typeof (args && args.id) === 'string' ? args.id.trim() : ''
        if (!id) return { text: 'id 不能为空。' }
        ensureWorkerStarted()
        try {
          const res = await worker.request('forget', { id }, { timeoutMs: toolTimeout(cfg.forgetTimeoutMs), signal: exec && exec.signal })
          return { text: res && res.deleted ? `已软删除记忆 ${id}（不再参与召回/检索）。` : `没有找到记忆 ${id}（可能已删除）。` }
        } catch (err) {
          const info = errInfo(err)
          return { text: `删除失败（${info.code}）：${info.message}` }
        }
      },
    })
  }

  // ═════════════════════════════════════════════════════════════════════════
  // Wiring
  // ═════════════════════════════════════════════════════════════════════════
  ctx.on('session/event', onSessionEvent)

  if (typeof ctx.inject === 'function') {
    ctx.inject(['tools'], (child) => { registerTools(child) })
  } else {
    try { registerTools(ctx) } catch { /* tools absent */ }
  }

  ctx.effect(() => {
    loadPending()
    // autoWrite no longer starts the worker at boot: pending work pulls it in only
    // when a batch is actually due. inject=true keeps the eager path (recall needs
    // a warm model); lazyWorker=false is the explicit "always running" escape hatch.
    const eagerStart = Boolean(cfg.inject) || !cfg.lazyWorker
    if (eagerStart) {
      worker.start()
    } else {
      audit({ kind: 'worker', event: 'lazy_deferred', autoWrite: Boolean(cfg.autoWrite), lazyWorker: Boolean(cfg.lazyWorker) })
    }
    if (cfg.autoWrite) setImmediate(() => rescheduleAll())
    return () => {
      disposed = true
      cancelIdleExit()
      activeTurns.clear()
      recalledIdsBySession.clear()
      for (const t of sessionTimers.values()) clearTimeout(t)
      sessionTimers.clear()
      sessionBusyUntil.clear()
      inFlight = null
      return worker.dispose()
    }
  })

  // Exposed for tests/harness only; not part of the plugin contract.
  return { worker, cfg, audit, pending, activeTurns, recalledIdsBySession, _internal: { extractText, isHumanMessage, runSession, scheduleSession } }
}
