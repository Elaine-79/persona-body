// Real end-to-end integration: real Python worker + real embedding model on a
// FRESH database created inside a temporary directory, seeded only through the
// plugin's own tools, with a local mock chat/completions HTTP server.
// Proves the 3 tools (search/save/forget), the write gate and the distill
// pipeline through the real worker protocol. No existing memory database is read.
//
// Requirements: a Python environment with the worker's dependencies and the
// embedding model already available offline (see README). Environment knobs:
//   DSH_MEMORY_PYTHON       python executable (default: python/python3 on PATH)
//   DSH_MEMORY_HF_HOME      Hugging Face cache directory holding the model
//   DSH_MEMORY_TEST_DEVICE  cuda (default) or cpu
//
// Usage: node tests/python-integration.mjs

import { apply, DEFAULTS } from '../index.js'
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { randomUUID } from 'node:crypto'
import { spawnSync } from 'node:child_process'
import http from 'node:http'

const PY = DEFAULTS.pythonPath
const DUMMY_KEY = 'sk-test-dummy-key-1234567890'
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const log = (...a) => console.log(...a)

async function waitFor(fn, { timeout = 90000, interval = 50, label = 'condition' } = {}) {
  const t0 = Date.now()
  for (;;) {
    const v = await fn()
    if (v) return v
    if (Date.now() - t0 > timeout) throw new Error('timed out waiting for ' + label)
    await sleep(interval)
  }
}

class MockCtx {
  constructor() { this.handlers = new Map(); this.effects = []; this.toolDefs = []; this._disposed = false }
  on(name, fn) { if (!this.handlers.has(name)) this.handlers.set(name, []); return () => {} }
  effect(cb) { const d = cb(); if (typeof d === 'function') this.effects.push(d); return d }
  inject(deps, cb) { if (deps.includes('tools')) cb({ tools: { register: (def) => this.toolDefs.push(def) } }) }
  async dispose() { if (this._disposed) return; this._disposed = true; for (const d of this.effects) { try { await d() } catch { /* ignore */ } } }
}

// ---- mock LLM server -------------------------------------------------------
const llm = { mode: 'ok', requests: [], memories: [] }
const server = http.createServer((req, res) => {
  let raw = ''
  req.on('data', (c) => { raw += c })
  req.on('end', () => {
    let body = {}
    try { body = JSON.parse(raw) } catch { /* ignore */ }
    const auth = req.headers['authorization'] || ''
    llm.requests.push({
      path: req.url,
      authScheme: auth.split(' ')[0],
      authMatches: auth === 'Bearer ' + DUMMY_KEY,
      model: body.model,
      stream: body.stream,
      responseFormat: body.response_format,
      temperature: body.temperature,
      roles: Array.isArray(body.messages) ? body.messages.map((m) => m.role) : [],
      systemHasJsonWord: typeof body.messages?.[0]?.content === 'string' && body.messages[0].content.includes('JSON'),
      userHasTurns: typeof body.messages?.[1]?.content === 'string' && body.messages[1].content.includes('集成测试第一轮'),
    })
    const send = (status, payload) => { const out = JSON.stringify(payload); res.writeHead(status, { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(out) }); res.end(out) }
    if (llm.mode === 'http500') { send(500, { error: { message: 'mock upstream exploded' } }); return }
    const content = JSON.stringify({ memories: llm.memories })
    send(200, { choices: [{ message: { role: 'assistant', content } }], usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 } })
  })
})
await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve))
const llmUrl = `http://127.0.0.1:${server.address().port}/chat/completions`

const work = mkdtempSync(join(tmpdir(), 'dsh-memory-integ-'))
const dbPath = join(work, 'memory.db')
const ctx = new MockCtx()
const cfg = {
  ...DEFAULTS,
  dbPath,
  pendingDir: join(work, 'pending'),
  auditPath: join(work, 'audit.jsonl'),
  device: process.env.DSH_MEMORY_TEST_DEVICE || DEFAULTS.device,
  autoWrite: false,
  llmBaseUrl: llmUrl,
  llmTimeoutSec: 5,
  workerEnv: { DEEPSEEK_API_KEY: DUMMY_KEY, DSH_CREDENTIALS: '' },
}
const results = { checks: [] }
const check = (name, cond, detail = '') => {
  results.checks.push({ name, ok: !!cond, detail })
  log(`${cond ? 'PASS' : 'FAIL'}  ${name}${detail ? '  — ' + detail : ''}`)
  if (!cond) throw new Error('check failed: ' + name + ' ' + detail)
}

let handle
try {
  const t0 = Date.now()
  handle = apply(ctx, cfg)
  await waitFor(() => handle.worker.state === 'ready', { timeout: 120000, label: 'real worker ready' })
  results.coldReadyMs = Date.now() - t0
  log(`worker ready in ${results.coldReadyMs} ms`)
  const worker = handle.worker
  const tool = (name) => ctx.toolDefs.find((d) => d.name === name)

  const st0 = await worker.request('status', {}, { timeoutMs: 2000 })
  const total0 = st0.storage.total
  const active0 = st0.storage.by_status.active || 0
  const deleted0 = st0.storage.by_status.deleted || 0
  check('status: freshly created temp database starts empty', total0 === 0 && active0 === 0 && deleted0 === 0, JSON.stringify(st0.storage.by_status))
  check('status: llm credential readable (presence only)', st0.llm.credential_available === true && st0.llm.model === 'deepseek-chat')

  // ---- memory_save (manual gate) ----
  const save = tool('memory_save')
  const token = randomUUID().slice(0, 8)
  const contentA = `集成测试临时记忆（${token}）：测试报告应写成不超过十行的短摘要。`
  const m1 = await save.execute({ content: contentA, kind: 'work', tags: ['test', 'memory'], mtype: 'fact' }, {})
  const idMatch = m1.text.match(/^已写入记忆 (mem_[0-9a-f]+)（chars=(\d+), kind=work）。$/)
  check('memory_save manual: saved with new id', !!idMatch, m1.text)
  const idA = idMatch[1]
  const dup = await save.execute({ content: contentA, kind: 'work' }, {})
  check('memory_save manual: exact duplicate rejected with match id', dup.text.startsWith('未写入：duplicate_exact') && dup.text.includes(idA), dup.text)
  const nearText = contentA.replace(/。$/, '！')
  const near = await save.execute({ content: nearText }, {})
  check('memory_save manual: near duplicate rejected by vector gate (>=0.92)', near.text.startsWith('未写入：duplicate_near') && near.text.includes(idA), near.text)
  const short = await save.execute({ content: '嗯' }, {})
  check('memory_save manual: too short rejected by rule', short.text.startsWith('未写入：too_short'), short.text)
  const small = await save.execute({ content: '收到，谢谢！' }, {})
  check('memory_save manual: smalltalk rejected by rule', small.text.startsWith('未写入：smalltalk'), small.text)

  const contentB = `集成测试长期记忆（${token}）：离线记忆插件每天执行一次向量索引健康检查。`
  const m2 = await save.execute({ content: contentB, kind: 'work', tags: ['test'], mtype: 'fact' }, {})
  check('memory_save manual: second synthetic memory saved', m2.text.startsWith('已写入记忆 mem_'), m2.text)

  // ---- memory_search (vector) ----
  const search = tool('memory_search')
  const s1 = await search.execute({ query: contentA, top_k: 3 }, {})
  check('memory_search vector: top hit is the seeded memory with a cosine score', s1.text.includes('向量检索命中') && s1.text.includes(`[${idA}`) && /score=0\.\d{4}/.test(s1.text), s1.text.split('\n')[0])
  check('memory_search render: single text block', search.output.render({}, s1)[0].text === s1.text)

  const s2 = await search.execute({ query: `集成测试临时记忆 ${token}`, top_k: 3 }, {})
  check('memory_search finds the freshly saved memory by its topic text', s2.text.includes(idA), s2.text.split('\n')[0])

  // ---- memory_forget (soft-delete) ----
  const forget = tool('memory_forget')
  const stBeforeForget = await worker.request('status', {}, { timeoutMs: 2000 })
  const f1 = await forget.execute({ id: idA }, {})
  check('memory_forget: first delete reports soft-deleted', f1.text === `已软删除记忆 ${idA}（不再参与召回/检索）。`, f1.text)
  const f2 = await forget.execute({ id: idA }, {})
  check('memory_forget: second delete reports not found', f2.text === `没有找到记忆 ${idA}（可能已删除）。`, f2.text)
  const st1 = await worker.request('status', {}, { timeoutMs: 2000 })
  check('status: active -1, deleted +1 after soft-delete', st1.storage.by_status.active === stBeforeForget.storage.by_status.active - 1 && st1.storage.by_status.deleted === (stBeforeForget.storage.by_status.deleted || 0) + 1, JSON.stringify(st1.storage.by_status))
  const s3 = await search.execute({ query: contentA, top_k: 3 }, {})
  check('memory_search no longer returns the soft-deleted memory', !s3.text.includes(idA), s3.text.split('\n')[0])

  // ---- distill via real worker + mock LLM ----
  llm.mode = 'ok'
  llm.memories = [
    { content: `集成测试自动提炼（${token}）：项目代号蓝鲸，交付目标是离线记忆插件。`, kind: 'work', tags: ['集成测试'], mtype: 'fact' },
    { content: `集成测试自动提炼（${token}）：项目代号蓝鲸，交付目标是离线记忆插件。`, kind: 'work', tags: [], mtype: 'fact' },
    { content: `集成测试自动提炼（${token}）：项目代号蓝鲸，交付目标是离线记忆插件！`, kind: 'work', tags: [], mtype: 'fact' },
    { content: '收到，谢谢！', kind: 'life', tags: [], mtype: 'note' },
    { content: `集成测试自动提炼（${token}）：测试报告写成不超过十行的短摘要。`, kind: 'life', tags: ['测试'], mtype: 'preference' },
  ]
  const turns = [
    { session_id: 'sess-integration', turn: 7, user: '集成测试第一轮：这个项目代号蓝鲸，交付离线记忆插件。', assistant: '好的。' },
    { session_id: 'sess-integration', turn: 8, user: '集成测试第二轮：测试报告写短一点。', assistant: '明白。' },
  ]
  const before = await worker.request('status', {}, { timeoutMs: 2000 })
  const beforeTotal = before.storage.total
  const beforeActive = before.storage.by_status.active || 0
  const beforeDeleted = before.storage.by_status.deleted || 0

  const d1 = await worker.request('distill', { batch_id: 'bat_integration_1', turns, model: 'deepseek-chat', base_url: llmUrl, timeout: 5, max_items: 10 }, { timeoutMs: 30000 })
  log('distill result:', JSON.stringify({ status: d1.status, extracted: d1.extracted, saved: d1.saved.map((s) => ({ index: s.index, id: s.id.slice(0, 12), kind: s.kind, chars: s.chars })), rejected: d1.rejected.map((r) => ({ index: r.index, reason: r.reason, match: r.match ? r.match.score : undefined })), error: d1.error, llm_ms: d1.llm_ms, usage: d1.usage }))
  results.distill = { status: d1.status, extracted: d1.extracted, saved: d1.saved.map((s) => ({ id: s.id, kind: s.kind, chars: s.chars })), rejected: d1.rejected.map((r) => ({ index: r.index, reason: r.reason })) }
  check('distill: status done, 2 saved, 0 dropped', d1.status === 'done' && d1.extracted === 5 && d1.saved.length === 2 && d1.dropped_over_limit === 0)
  const reasons = d1.rejected.map((r) => r.reason)
  check('distill gate: exact dup, near dup, smalltalk rejected', reasons.includes('duplicate_exact') && reasons.includes('duplicate_near') && reasons.includes('smalltalk'), JSON.stringify(reasons))
  const reqLLM = llm.requests.at(-1)
  check('LLM request: deepseek-chat, json_object, non-stream, dummy auth present', reqLLM.model === 'deepseek-chat' && reqLLM.stream === false && reqLLM.responseFormat?.type === 'json_object' && reqLLM.authMatches && reqLLM.authScheme === 'Bearer' && reqLLM.systemHasJsonWord && reqLLM.userHasTurns, JSON.stringify({ model: reqLLM.model, stream: reqLLM.stream, rf: reqLLM.responseFormat?.type, authMatches: reqLLM.authMatches }))
  check('distill result does not leak the API key', !JSON.stringify(d1).includes(DUMMY_KEY))

  // verify persisted rows + source_json + write_log through Python (read-only on the temp DB)
  const inspect = spawnSync(PY, ['-X', 'utf8', '-c', [
    'import json,sqlite3,sys',
    'db=sys.argv[1]; ids=json.loads(sys.argv[2])',
    'c=sqlite3.connect(db); c.row_factory=sqlite3.Row',
    'out=[]',
    'for i in ids:',
    '    r=c.execute("SELECT id,content,kind,tags_json,mtype,source_json,status,length(vec) AS vlen FROM memories WHERE id=?",(i,)).fetchone()',
    '    out.append(dict(r) if r else None)',
    'wl=c.execute("SELECT action,memory_id FROM write_log WHERE memory_id IN (%s)" % ",".join("?"*len(ids)), ids).fetchall()',
    'print(json.dumps({"rows":out,"write_log":[tuple(x) for x in wl]}, ensure_ascii=False))',
  ].join('\n'), dbPath, JSON.stringify(d1.saved.map((s) => s.id))], { encoding: 'utf8' })
  check('sqlite inspect subprocess succeeded', inspect.status === 0, String(inspect.stderr || '').slice(0, 200))
  const dbInfo = JSON.parse(inspect.stdout)
  check('distill persisted 2 rows with vectors', dbInfo.rows.length === 2 && dbInfo.rows.every((r) => r && r.vlen === 4096 && r.status === 'active'))
  const src = JSON.parse(dbInfo.rows[0].source_json)
  check('source_json: via=auto, session_id, turns, at, batch_id', src.via === 'auto' && src.session_id === 'sess-integration' && JSON.stringify(src.turns) === '[7,8]' && typeof src.at === 'string' && src.batch_id === 'bat_integration_1' && src.model === 'deepseek-chat', JSON.stringify(src))
  check('distill rows: kind/tags/mtype persisted', dbInfo.rows[0].kind === 'work' && JSON.parse(dbInfo.rows[0].tags_json)[0] === '集成测试' && dbInfo.rows[0].mtype === 'fact' && dbInfo.rows[1].kind === 'life' && dbInfo.rows[1].mtype === 'preference')
  check('write_log recorded 2 saves for distilled ids', dbInfo.write_log.filter((x) => x[0] === 'save').length === 2, JSON.stringify(dbInfo.write_log))

  // ---- LLM failure through real worker ----
  llm.mode = 'http500'
  const d2 = await worker.request('distill', { batch_id: 'bat_integration_2', turns, timeout: 5, max_items: 10 }, { timeoutMs: 20000 })
  check('distill LLM HTTP 500 -> failed + retryable + nothing saved', d2.status === 'failed' && d2.error?.code === 'llm_http_error' && d2.error?.retryable === true && d2.saved.length === 0, JSON.stringify(d2.error))
  check('failure message sanitized (no key)', !JSON.stringify(d2).includes(DUMMY_KEY))

  // worker is still responsive after the failed distill (async thread, main loop alive)
  const st2 = await worker.request('status', {}, { timeoutMs: 2000 })
  check('status still answers after failed distill', st2.storage.total === beforeTotal + 2, `${st2.storage.total} vs ${beforeTotal + 2}`)
  check('both auto memories persisted in the temp DB', st2.storage.by_status.active === beforeActive + 2 && (st2.storage.by_status.deleted || 0) === beforeDeleted, JSON.stringify(st2.storage.by_status))

  results.auditLines = existsSync(cfg.auditPath) ? readFileSync(cfg.auditPath, 'utf8').trim().split('\n').length : 0
  results.ok = true
} catch (err) {
  results.ok = false
  results.error = String(err && err.stack || err)
  console.error('INTEGRATION FAILED:', err)
} finally {
  try { await ctx.dispose() } catch { /* ignore */ }
  await new Promise((resolve) => server.close(resolve))
  const stillExists = existsSync(work)
  try { rmSync(work, { recursive: true, force: true }) } catch { /* ignore */ }
  log('temp dir removed:', !existsSync(work), '| existed before cleanup:', stillExists)
  log('summary:', JSON.stringify({ ok: results.ok, checks: results.checks.length, auditLines: results.auditLines }))
}
process.exit(results.ok ? 0 : 1)
