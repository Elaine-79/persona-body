// Deterministic stand-in for worker.py, speaking the same JSON-lines protocol.
// Used only by the JS runtime tests so they run in milliseconds without a GPU.
//
// Env:
//   MOCK_MODE=normal|never_ready|hang_all|hang_recall|recall_error|silent
//   MOCK_LOG=<file>            append each request as a JSON line
//   MOCK_READY_DELAY_MS=30
//   MOCK_CONTROL=<file>        distill outcome: ok|fail_retry|fail_noauth|hang|busy|busy_once
//                              (busy_once: first distill answers status=busy, later ones ok;
//                               marker file = MOCK_BUSY_MARKER or MOCK_CONTROL + '.busy-once')
//   MOCK_BUSY_RETRY_MS=40      retry_after_ms advertised by a busy answer
//   MOCK_DISTILL=ok            fallback when MOCK_CONTROL is absent
//   MOCK_CRASH_AFTER_READY=<marker file>  crash once (first spawn only)
//   MOCK_EXIT_DELAY_MS=<n>     delay process exit after stdin EOF (lets tests hit the 'stopping' window)
//
// Lifecycle records in MOCK_LOG (same file as requests): {event:'spawn'|'ready'|'exit', pid}.

import { appendFileSync, existsSync, readFileSync, writeFileSync } from 'node:fs'

const env = process.env
const mode = env.MOCK_MODE || 'normal'
const logFile = env.MOCK_LOG || ''
let ready = false
let counter = 0

function log(entry) {
  if (!logFile) return
  try { appendFileSync(logFile, JSON.stringify(entry) + '\n', 'utf8') } catch { /* ignore */ }
}

log({ event: 'spawn', pid: process.pid })

function send(payload) {
  try { process.stdout.write(JSON.stringify(payload) + '\n') } catch { /* ignore */ }
}

function ok(id, result) { send({ id, ok: true, result }) }
function fail(id, code, message, { retryable = false, status } = {}) {
  const frame = { id, ok: false, error: { code, message, retryable } }
  if (status) frame.status = status
  send(frame)
}

function distillOutcome() {
  if (env.MOCK_CONTROL) {
    try {
      const v = (awaitRead(env.MOCK_CONTROL) || '').trim()
      if (v) return v
    } catch { /* ignore */ }
  }
  return env.MOCK_DISTILL || 'ok'
}
function awaitRead(p) { return readFileSync(p, 'utf8') }

let buffer = ''
process.stdin.setEncoding('utf8')
process.stdin.on('data', (chunk) => {
  buffer += chunk
  let idx
  while ((idx = buffer.indexOf('\n')) >= 0) {
    const line = buffer.slice(0, idx).trim()
    buffer = buffer.slice(idx + 1)
    if (line) handle(line)
  }
})
process.stdin.on('end', () => {
  const delay = Number(env.MOCK_EXIT_DELAY_MS || 0)
  const finish = () => {
    log({ event: 'exit', pid: process.pid })
    process.exit(0)
  }
  if (delay > 0) setTimeout(finish, delay)
  else finish()
})

function handle(line) {
  let req
  try { req = JSON.parse(line) } catch { return }
  const { id, method } = req
  const params = req.params || {}
  log({ id, method, params })
  if (mode === 'hang_all') return
  if (method === 'status') {
    ok(id, { status: ready ? 'ready' : 'loading', model: { model: 'mock', device: 'cpu' }, storage: { total: 0, by_status: {}, write_log: 0, legacy_conflicts: 0 }, uptime_ms: 1 })
    return
  }
  if (method === 'recall') {
    if (!ready) { fail(id, 'model_loading', 'embedding model is still loading', { retryable: true, status: 'loading' }); return }
    if (mode === 'hang_recall') return
    if (mode === 'recall_error') { fail(id, 'model_error', 'mock model_error', { retryable: false, status: 'error' }); return }
    const q = String(params.query || '')
    let items = []
    if (q.includes('MEM_HIT')) {
      items = [
        { id: 'mem_hit1', content: '用户偏好把测试报告写成短摘要。', score: 0.71, kind: 'work', tags: [], mtype: 'preference', status: 'active' },
        { id: 'mem_hit2', content: '项目代号蓝鲸，交付目标是离线记忆插件。', score: 0.64, kind: 'work', tags: [], mtype: 'fact', status: 'active' },
      ]
    } else if (q.includes('MEM_BIG')) {
      items = [{ id: 'mem_big', content: '很长的记忆'.repeat(400), score: 0.8, kind: 'work', tags: [], mtype: 'fact', status: 'active' }]
    }
    ok(id, { items, count: items.length, budget_chars: params.budget_chars ?? null, min_score: params.min_score, top_k: params.top_k })
    return
  }
  if (method === 'search') {
    const q = String(params.query || '')
    const items = q.includes('NO_KW') ? [] : [{ id: 'mem_kw1', content: '关键词命中：静音门槛校准取 0.0015。', score: 1.02, matched_terms: ['关键词'], kind: 'work', tags: [], mtype: 'fact', status: 'active' }]
    ok(id, { items, count: items.length, mode: 'keyword', total_matched: items.length, terms: [], top_k: params.top_k })
    return
  }
  if (method === 'gate_save') {
    if (!ready) { fail(id, 'model_loading', 'embedding model is still loading', { retryable: true, status: 'loading' }); return }
    const content = String(params.content || '')
    if (content.includes('DUP')) {
      ok(id, { saved: false, gate: 'exact_hash', reason: 'duplicate_exact', detail: '库内已有完全相同的记忆', match: { id: 'mem_dup', score: 1 }, chars: content.trim().length })
      return
    }
    counter += 1
    const memId = 'mem_mock_' + counter
    ok(id, {
      saved: true, id: memId, created: true, changed: true, embedded: true, content_hash: 'h' + counter, chars: content.trim().length,
      memory: { id: memId, status: 'active', kind: params.kind ?? null, tags: params.tags ?? [], mtype: params.mtype ?? 'note', principle: null, content_hash: 'h' + counter, created_at: '2026-12-24T00:00:00.000Z', updated_at: '2026-12-24T00:00:00.000Z' },
    })
    return
  }
  if (method === 'forget') {
    ok(id, { id: params.id, deleted: params.id !== 'mem_missing' })
    return
  }
  if (method === 'distill') {
    let outcome = distillOutcome()
    if (outcome === 'busy_once') {
      const marker = env.MOCK_BUSY_MARKER || (env.MOCK_CONTROL ? env.MOCK_CONTROL + '.busy-once' : '')
      if (marker && !existsSync(marker)) {
        try { writeFileSync(marker, '1', 'utf8') } catch { /* ignore */ }
        outcome = 'busy'
      } else {
        outcome = 'ok'
      }
    }
    if (outcome === 'hang') return
    const base = { batch_id: params.batch_id, model: 'mock', extracted: 1, dropped_over_limit: 0, saved: [], rejected: [], error: null, llm_ms: 5, usage: { total_tokens: 1 }, total_ms: 8 }
    if (outcome === 'busy') {
      ok(id, { ...base, status: 'busy', extracted: 0, usage: {}, llm_ms: null, retry_after_ms: Number(env.MOCK_BUSY_RETRY_MS || 40) })
      return
    }
    if (outcome === 'fail_retry') {
      ok(id, { ...base, status: 'failed', extracted: 0, error: { code: 'llm_timeout', message: 'mock LLM timeout', retryable: true } })
      return
    }
    if (outcome === 'fail_noauth') {
      ok(id, { ...base, status: 'failed', extracted: 0, error: { code: 'llm_http_error', message: 'LLM HTTP 401: mock', retryable: false } })
      return
    }
    counter += 1
    ok(id, { ...base, status: 'done', saved: [{ index: 0, id: 'mem_auto_' + counter, content_hash: 'ha' + counter, chars: 12, kind: 'life', tags: [], mtype: 'fact' }] })
    return
  }
  fail(id, 'method_not_found', 'unknown method: ' + method)
}

setTimeout(() => {
  if (mode === 'never_ready' || mode === 'silent') return
  ready = true
  log({ event: 'ready', pid: process.pid })
  send({
    id: null, event: 'model_ready',
    result: { status: 'ready', model: 'mock', device: 'cpu', dimension: 1024, load_ms: 1, elapsed_ms: 1, error: null },
  })
  const marker = env.MOCK_CRASH_AFTER_READY
  if (env.MOCK_CRASH_ALWAYS === '1') {
    setTimeout(() => process.exit(3), Number(env.MOCK_CRASH_DELAY_MS || 15))
    return
  }
  if (marker && !existsSync(marker)) {
    try { writeFileSync(marker, 'crashed-once', 'utf8') } catch { /* ignore */ }
    setTimeout(() => process.exit(3), Number(env.MOCK_CRASH_DELAY_MS || 15))
  }
}, Number(env.MOCK_READY_DELAY_MS || 30))
