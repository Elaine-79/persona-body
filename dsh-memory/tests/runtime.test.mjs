// Offline tests for the JS runtime in index.js, driven by tests/mock_worker.mjs.
// No GPU, no real memory DB, no network. Every test lives in its own temp dir.

import test from 'node:test'
import assert from 'node:assert/strict'
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { apply, DEFAULTS, batchIdForIds } from '../index.js'

const HERE = dirname(fileURLToPath(import.meta.url))
const MOCK = join(HERE, 'mock_worker.mjs')

class MockCtx {
  constructor() {
    this.handlers = new Map()
    this.effects = []
    this.toolDefs = []
    this._disposed = false
  }
  on(name, fn) {
    if (!this.handlers.has(name)) this.handlers.set(name, [])
    this.handlers.get(name).push(fn)
    return () => {}
  }
  effect(cb) {
    const disposer = cb()
    if (typeof disposer === 'function') this.effects.push(disposer)
    return disposer
  }
  inject(deps, cb) {
    if (deps.includes('tools')) cb({ tools: { register: (def) => this.toolDefs.push(def) } })
  }
  async dispose() {
    if (this._disposed) return
    this._disposed = true
    for (const d of this.effects) { try { await d() } catch { /* ignore */ } }
  }
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

async function waitFor(fn, { timeout = 4000, interval = 20, label = 'condition' } = {}) {
  const t0 = Date.now()
  for (;;) {
    const v = await fn()
    if (v) return v
    if (Date.now() - t0 > timeout) throw new Error('timed out waiting for ' + label)
    await sleep(interval)
  }
}

function readJsonl(path) {
  if (!existsSync(path)) return []
  return readFileSync(path, 'utf8').split('\n').filter((l) => l.trim()).map((l) => { try { return JSON.parse(l) } catch { return null } }).filter(Boolean)
}

function makeHarness(t, overrides = {}, mockEnv = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'dsh-memory-test-'))
  const logPath = join(dir, 'mock-log.jsonl')
  const controlPath = join(dir, 'mock-control.txt')
  const cfg = {
    ...DEFAULTS,
    pythonPath: process.execPath,
    pythonArgs: [],
    workerScript: MOCK,
    dbPath: join(dir, 'unused.db'),
    pendingDir: join(dir, 'pending'),
    auditPath: join(dir, 'audit.jsonl'),
    cwd: dir,
    autoWrite: false,
    inject: true,
    idleSeconds: 3600,
    batchTurns: 6,
    maxRestarts: 3,
    restartDelaysMs: [80, 120, 200],
    deferMs: 100,
    retryFailedMs: 300,
    workerEnv: { MOCK_LOG: logPath, MOCK_CONTROL: controlPath, MOCK_READY_DELAY_MS: '30', ...mockEnv },
    ...overrides,
  }
  const ctx = new MockCtx()
  const handle = apply(ctx, cfg)
  if (handle && handle.worker) handle.worker.cfg.maxRestarts = cfg.maxRestarts
  t.after(async () => {
    try { await ctx.dispose() } catch { /* ignore */ }
    try { rmSync(dir, { recursive: true, force: true }) } catch { /* ignore */ }
  })
  return { dir, cfg, ctx, handle, logPath, controlPath }
}

async function ready(h) {
  await waitFor(() => h.handle.worker.state === 'ready', { label: 'worker ready' })
}

function humanMsg(id, text, rpcId) {
  return { id, role: 'user', content: [{ type: 'text', text }], source: { kind: 'user', rpcId } }
}

function makeDecision(text = '请帮我 MEM_HIT 找一下相关内容', rpcId = 'rpc-1') {
  return { kind: 'enter', startsRequestSeries: true, messages: [humanMsg('m1', text, rpcId)] }
}

async function runPreStep(h, decision, payloadOverrides = {}, payloadOverride = null) {
  const listener = h.ctx.handlers.get('agent/pre-step')[0]
  let nextCalled = 0
  const payload = payloadOverride || { agent: { session: { id: 'sess-pre' } }, turn: 1, step: 1, signal: new AbortController().signal, messages: decision.messages, ...payloadOverrides }
  const out = await listener(payload, async () => { nextCalled += 1; return decision })
  return { out, nextCalled }
}

function emit(ctx, session, event) {
  for (const fn of ctx.handlers.get('session/event') || []) fn(session, event)
}

function assistantEvent(turn, step, blocks) {
  return { type: 'assistant/message', data: { turn, step, message: { id: `a-${turn}-${step}`, role: 'assistant', source: { kind: 'model', provider: 'p', model: 'm' }, content: blocks }, stream: [] } }
}

function captureTurn(ctx, sid, turn, userText, assistantText) {
  const session = { id: sid }
  emit(ctx, session, { type: 'turn/start', data: { turn } })
  emit(ctx, session, { type: 'user/message', data: humanMsg('m-' + turn, userText, 'rpc-' + sid + '-' + turn) })
  emit(ctx, session, assistantEvent(turn, 1, [{ type: 'text', text: assistantText }]))
  emit(ctx, session, { type: 'turn/end', data: { turn, reason: { kind: 'completed' } } })
}

// ───────────────────────────────────────────────────────────── recall injection

test('pre-step: vector hit injects a tagged memory-recall message before the human message', async (t) => {
  const h = makeHarness(t)
  await ready(h)
  const decision = makeDecision()
  const { out, nextCalled } = await runPreStep(h, decision)
  assert.equal(nextCalled, 1)
  assert.equal(out.kind, 'enter')
  assert.equal(out.startsRequestSeries, true)
  assert.ok(Object.prototype.hasOwnProperty.call(out, 'startsRequestSeries'))
  assert.equal(decision.messages.length, 1, 'original decision is not mutated')
  assert.equal(out.messages.length, 2)
  const recall = out.messages[0]
  assert.equal(recall.role, 'user')
  assert.equal(recall.source.kind, 'memory-recall')
  assert.equal(recall.source.form, 'recall')
  assert.match(recall.id, /^[0-9a-f-]{36}$/)
  assert.equal(recall.content.length, 1)
  assert.equal(recall.content[0].type, 'text')
  const text = recall.content[0].text
  assert.ok(text.startsWith('<memory-recall>\n'))
  assert.ok(text.includes('仅供参考'))
  assert.ok(text.includes('不确定是否与当前话题有关'))
  assert.ok(text.includes('- 用户偏好把测试报告写成短摘要。'))
  assert.ok(text.includes('- 项目代号蓝鲸，交付目标是离线记忆插件。'))
  assert.ok(text.endsWith('</memory-recall>'))
  assert.ok(text.length <= h.cfg.budgetChars, `injected ${text.length} <= budget ${h.cfg.budgetChars}`)
  assert.deepEqual(out.messages[1], decision.messages[0], 'human message untouched')
  assert.notEqual(recall.id, 'm1')

  const audit = readJsonl(h.cfg.auditPath).filter((r) => r.kind === 'recall')
  assert.equal(audit.length, 1)
  assert.equal(audit[0].outcome, 'injected')
  assert.equal(audit[0].injected, true)
  assert.equal(audit[0].injectedChars, text.length)
  assert.equal(audit[0].turn, 1)
  assert.equal(audit[0].step, 1)
  assert.equal(audit[0].sessionId, 'sess-pre')
  assert.deepEqual(audit[0].hits.map((x) => x.id), ['mem_hit1', 'mem_hit2'])
  assert.deepEqual(audit[0].hits.map((x) => x.score), [0.71, 0.64])
  assert.equal(audit[0].hits[0].chars, '用户偏好把测试报告写成短摘要。'.length)

  const recalls = readJsonl(h.logPath).filter((r) => r.method === 'recall')
  assert.equal(recalls.length, 1)
  assert.equal(recalls[0].params.min_score, 0.55)
  assert.equal(recalls[0].params.top_k, 5)
  assert.equal(recalls[0].params.budget_chars, 2000 - '<memory-recall>\n以下是过往记忆里可能相关的条目，仅供参考，不确定是否与当前话题有关。\n'.length - '</memory-recall>'.length - 4 * 5)
})

test('pre-step: no hit adds nothing; oversized item is skipped and reported as budget_exhausted', async (t) => {
  const h = makeHarness(t)
  await ready(h)
  const plain = makeDecision('今天中午吃点什么', 'rpc-2')
  const r1 = await runPreStep(h, plain)
  assert.deepEqual(r1.out, plain)
  assert.equal(r1.out.messages.length, 1)
  let audit = readJsonl(h.cfg.auditPath).filter((r) => r.kind === 'recall')
  assert.equal(audit.at(-1).outcome, 'no_hit')
  assert.equal(audit.at(-1).reason, 'no_hit_above_threshold')
  assert.equal(audit.at(-1).injected, false)
  assert.deepEqual(audit.at(-1).hits, [])

  const big = makeDecision('MEM_BIG 看看超长记忆', 'rpc-3')
  const r2 = await runPreStep(h, big)
  assert.deepEqual(r2.out, big)
  audit = readJsonl(h.cfg.auditPath).filter((r) => r.kind === 'recall')
  assert.equal(audit.at(-1).outcome, 'no_hit')
  assert.equal(audit.at(-1).reason, 'budget_exhausted')
  assert.equal(audit.at(-1).hits[0].id, 'mem_big')
  assert.equal(audit.at(-1).injected, false)
})

test('pre-step: only step 1, enter, and a real human message with rpcId trigger recall', async (t) => {
  const h = makeHarness(t)
  await ready(h)

  const step2 = await runPreStep(h, makeDecision(), { step: 2 })
  assert.equal(step2.out.kind, 'enter')
  const rejectDecision = { kind: 'reject' }
  const rejected = await runPreStep(h, rejectDecision)
  assert.equal(rejected.out, rejectDecision)
  assert.equal(rejected.nextCalled, 1)

  const noRpc = { kind: 'enter', messages: [{ id: 'x', role: 'user', content: [{ type: 'text', text: 'MEM_HIT 父代理任务提示' }], source: { kind: 'user' } }] }
  assert.equal((await runPreStep(h, noRpc)).out, noRpc)
  const emptyRpc = { kind: 'enter', messages: [{ id: 'x', role: 'user', content: [{ type: 'text', text: 'MEM_HIT' }], source: { kind: 'user', rpcId: '' } }] }
  assert.equal((await runPreStep(h, emptyRpc)).out, emptyRpc)
  const catalog = { kind: 'enter', messages: [{ id: 'x', role: 'user', content: [{ type: 'text', text: 'MEM_HIT' }], source: { kind: 'skill-catalog', rpcId: 'fake' } }] }
  assert.equal((await runPreStep(h, catalog)).out, catalog)
  const imageOnly = { kind: 'enter', messages: [{ id: 'x', role: 'user', content: [{ type: 'image', ref: 'img' }], source: { kind: 'user', rpcId: 'rpc-img' } }] }
  assert.equal((await runPreStep(h, imageOnly)).out, imageOnly)

  assert.equal(readJsonl(h.logPath).filter((r) => r.method === 'recall').length, 0, 'no recall request for skipped conditions')
  assert.equal(readJsonl(h.cfg.auditPath).filter((r) => r.kind === 'recall').length, 0)

  const off = makeHarness(t, { inject: false, lazyWorker: false })
  await ready(off)
  const d = makeDecision()
  const r = await runPreStep(off, d)
  assert.equal(r.nextCalled, 1)
  assert.equal(r.out, d)
  assert.equal(readJsonl(off.logPath).filter((x) => x.method === 'recall').length, 0)
})

test('pre-step degrades without blocking while the worker is loading', async (t) => {
  const h = makeHarness(t, {}, { MOCK_MODE: 'never_ready' })
  assert.equal(h.handle.worker.state, 'loading')
  const decision = makeDecision()
  const t0 = Date.now()
  const { out, nextCalled } = await runPreStep(h, decision)
  const elapsed = Date.now() - t0
  assert.equal(nextCalled, 1)
  assert.equal(out, decision)
  assert.ok(elapsed < 250, `loading path should return immediately, took ${elapsed}ms`)
  const audit = readJsonl(h.cfg.auditPath).filter((r) => r.kind === 'recall')
  assert.equal(audit.length, 1)
  assert.equal(audit[0].outcome, 'skipped')
  assert.equal(audit[0].reason, 'model_loading')
  assert.equal(audit[0].injected, false)
  assert.equal(readJsonl(h.logPath).filter((r) => r.method === 'recall').length, 0, 'no request sent while loading')
})

test('pre-step: hung recall times out, error/exception never breaks the turn, late frames are dropped', async (t) => {
  const hang = makeHarness(t, { recallTimeoutMs: 140 }, { MOCK_MODE: 'hang_recall' })
  await ready(hang)
  const d1 = makeDecision()
  const t0 = Date.now()
  const r1 = await runPreStep(hang, d1)
  const elapsed = Date.now() - t0
  assert.equal(r1.out, d1)
  assert.ok(elapsed >= 120 && elapsed < 1500, `timeout elapsed=${elapsed}`)
  assert.equal(hang.handle.worker.pending.size, 0, 'timed-out request removed from pending map')
  const a1 = readJsonl(hang.cfg.auditPath).filter((r) => r.kind === 'recall').at(-1)
  assert.equal(a1.outcome, 'timeout')
  assert.equal(a1.reason, 'timeout')

  const err = makeHarness(t, {}, { MOCK_MODE: 'recall_error' })
  await ready(err)
  const d2 = makeDecision()
  const r2 = await runPreStep(err, d2)
  assert.equal(r2.out, d2)
  const a2 = readJsonl(err.cfg.auditPath).filter((r) => r.kind === 'recall').at(-1)
  assert.equal(a2.outcome, 'error')
  assert.equal(a2.reason, 'model_error')
  assert.equal(err.handle.worker.state, 'error')
  const d3 = makeDecision()
  const r3 = await runPreStep(err, d3)
  assert.equal(r3.out, d3)
  assert.equal(readJsonl(err.cfg.auditPath).filter((r) => r.kind === 'recall').at(-1).reason, 'model_error')
  assert.equal(readJsonl(err.logPath).filter((r) => r.method === 'recall').length, 1, 'state=error skips immediately')

  // internal exception while reading the payload -> caught, original decision returned
  const boom = makeHarness(t)
  await ready(boom)
  const d4 = makeDecision()
  const listener = boom.ctx.handlers.get('agent/pre-step')[0]
  let nextCalled = 0
  const badPayload = { get agent() { throw new Error('boom') }, turn: 1, step: 1, signal: new AbortController().signal }
  const r4 = await listener(badPayload, async () => { nextCalled += 1; return d4 })
  assert.equal(nextCalled, 1)
  assert.equal(r4, d4)
  const a4 = readJsonl(boom.cfg.auditPath).filter((r) => r.kind === 'recall').at(-1)
  assert.equal(a4.outcome, 'error')
  assert.equal(a4.reason, 'internal')
  assert.match(a4.message, /boom/)
})

test('pre-step: next() rejection propagates (not ours to swallow); wrapper calls next first', async (t) => {
  const h = makeHarness(t)
  await ready(h)
  const listener = h.ctx.handlers.get('agent/pre-step')[0]
  let nextCalled = 0
  await assert.rejects(() => listener({ agent: { session: { id: 's' } }, turn: 1, step: 1, signal: new AbortController().signal }, async () => { nextCalled += 1; throw new Error('downstream failed') }), /downstream failed/)
  assert.equal(nextCalled, 1)
})

// ───────────────────────────────────────────────────────────── worker lifecycle

test('worker: crashes after ready -> bounded backoff restart -> ready again', async (t) => {
  const markerDir = mkdtempSync(join(tmpdir(), 'dsh-memory-crash-'))
  t.after(() => { try { rmSync(markerDir, { recursive: true, force: true }) } catch { /* ignore */ } })
  const marker = join(markerDir, 'crash-once.marker')
  const h2 = makeHarness(t, { restartDelaysMs: [80, 150] }, { MOCK_CRASH_AFTER_READY: marker, MOCK_CRASH_DELAY_MS: '120' })
  await ready(h2)
  await waitFor(() => h2.handle.worker.state !== 'ready', { label: 'worker crash observed' })
  const crashedDecision = makeDecision()
  const degraded = await runPreStep(h2, crashedDecision)
  assert.equal(degraded.out, crashedDecision)
  const reason = readJsonl(h2.cfg.auditPath).filter((r) => r.kind === 'recall').at(-1)
  assert.ok(['worker_unavailable', 'worker_restarting', 'model_loading'].includes(reason.reason), 'reason=' + reason.reason)
  await ready(h2) // restarted (second spawn does not crash: marker exists)
  const after = await runPreStep(h2, makeDecision())
  assert.equal(after.out.messages.length, 2, 'recall works again after restart')
  const records = readJsonl(h2.cfg.auditPath).filter((r) => r.kind === 'worker')
  assert.ok(records.some((r) => r.event === 'exit'))
  assert.ok(records.some((r) => r.event === 'restart_scheduled' && r.attempt === 1 && r.delayMs === 80))
  assert.ok(records.filter((r) => r.event === 'model_ready').length >= 2)
})

test('worker: gives up after maxRestarts consecutive crashes (finite retries)', async (t) => {
  const h = makeHarness(t, { maxRestarts: 2, restartDelaysMs: [30, 40] }, { MOCK_CRASH_ALWAYS: '1' })
  await waitFor(() => h.handle.worker.state === 'dead', { timeout: 4000, label: 'worker dead' })
  const records = readJsonl(h.cfg.auditPath).filter((r) => r.kind === 'worker')
  assert.equal(records.filter((r) => r.event === 'model_ready').length, 3, 'initial + 2 restarts')
  assert.equal(records.filter((r) => r.event === 'exit').length, 3)
  const giveUp = records.filter((r) => r.event === 'give_up')
  assert.equal(giveUp.length, 1)
  assert.equal(giveUp[0].attempts, 2)
  const d = makeDecision()
  assert.equal((await runPreStep(h, d)).out, d, 'dead worker degrades silently')
})

// ───────────────────────────────────────────────────────────── capture + queue

test('capture: per-turn folding uses human rpcId criteria, text blocks only, completed reason only', (t) => {
  const h = makeHarness(t)
  const sessA = { id: 'sess:A' } // ':' exercises filename sanitising
  emit(h.ctx, sessA, { type: 'turn/start', data: { turn: 1 } })
  // real human, two text blocks + an image block
  emit(h.ctx, sessA, { type: 'user/message', data: { id: 'u1', role: 'user', source: { kind: 'user', rpcId: 'rpc-a1' }, content: [{ type: 'text', text: '第一段真人输入' }, { type: 'image', ref: 'x' }, { type: 'text', text: '第二段真人输入' }] } })
  // agent-authored task prompt: kind=user but no rpcId -> excluded
  emit(h.ctx, sessA, { type: 'user/message', data: { id: 'u2', role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text: '父代理任务提示-不该入库' }] } })
  // synthetic context with spoofed rpcId -> excluded (kind is not user)
  emit(h.ctx, sessA, { type: 'user/message', data: { id: 'u3', role: 'user', source: { kind: 'skill-catalog', rpcId: 'fake' }, content: [{ type: 'text', text: '技能目录-不该入库' }] } })
  // our own recall message -> excluded
  emit(h.ctx, sessA, { type: 'user/message', data: { id: 'u4', role: 'user', source: { kind: 'memory-recall', form: 'recall' }, content: [{ type: 'text', text: '<memory-recall>不该入库</memory-recall>' }] } })
  // second real human prompt within the same turn
  emit(h.ctx, sessA, { type: 'user/message', data: humanMsg('u5', '第三段真人补充', 'rpc-a2') })
  // assistant step 1: reasoning + text + tool-call blocks -> only text blocks
  emit(h.ctx, sessA, assistantEvent(1, 1, [{ type: 'reasoning', text: 'THINK-不该入库' }, { type: 'tool-call', id: 'c1', name: 'bash', arguments: '{}' }, { type: 'text', text: '助手第一段回复' }, { type: 'text', text: '助手第二段回复' }]))
  // assistant step 2: only a tool call -> contributes nothing
  emit(h.ctx, sessA, assistantEvent(1, 2, [{ type: 'tool-call', id: 'c2', name: 'bash', arguments: '{}' }]))
  // assistant step 3: more text
  emit(h.ctx, sessA, assistantEvent(1, 3, [{ type: 'text', text: '助手最终结论' }]))
  assert.equal(h.handle.pending.size, 0, 'nothing queued before turn/end')
  emit(h.ctx, sessA, { type: 'turn/end', data: { turn: 1, reason: { kind: 'completed' } } })
  assert.equal(h.handle.pending.size, 1)
  const rec = [...h.handle.pending.values()][0]
  assert.equal(rec.schema, 1)
  assert.equal(rec.session_id, 'sess:A')
  assert.equal(rec.turn, 1)
  assert.equal(rec.state, 'pending')
  assert.equal(rec.user_text, '第一段真人输入\n第二段真人输入\n第三段真人补充')
  assert.equal(rec.assistant_text, '助手第一段回复\n助手第二段回复\n\n助手最终结论')
  assert.deepEqual(rec.users.map((u) => u.rpcId), ['rpc-a1', 'rpc-a2'])
  assert.ok(!rec.user_text.includes('父代理任务提示') && !rec.user_text.includes('不该入库'))
  assert.ok(!rec.assistant_text.includes('THINK') && !rec.assistant_text.includes('bash'))
  const files = readdirSync(h.cfg.pendingDir).filter((f) => f.endsWith('.json'))
  assert.equal(files.length, 1)
  assert.ok(!files[0].includes(':'), 'filename is sanitised')
  assert.deepEqual(JSON.parse(readFileSync(join(h.cfg.pendingDir, files[0]), 'utf8')), rec)
  assert.equal(h.cfg.autoWrite, false, 'autoWrite=false persists but never calls distill')
  assert.equal(readJsonl(h.logPath).filter((r) => r.method === 'distill').length, 0)

  // non-completed turns are discarded
  for (const [turn, reasonKind] of [[2, 'aborted'], [3, 'error'], [4, 'interrupted'], [5, 'max-tokens']]) {
    emit(h.ctx, sessA, { type: 'turn/start', data: { turn } })
    emit(h.ctx, sessA, { type: 'user/message', data: humanMsg('u' + turn, '真人输入' + turn, 'rpc-' + turn) })
    emit(h.ctx, sessA, assistantEvent(turn, 1, [{ type: 'text', text: '助手回复' + turn }]))
    emit(h.ctx, sessA, { type: 'turn/end', data: { turn, reason: { kind: reasonKind } } })
  }
  assert.equal(h.handle.pending.size, 1, 'aborted/error/interrupted/max-tokens not queued')

  // completed turn with no human rpcId text -> nothing
  emit(h.ctx, sessA, { type: 'turn/start', data: { turn: 6 } })
  emit(h.ctx, sessA, { type: 'user/message', data: { id: 'u6', role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text: '只有一个没有 rpcId 的提示' }] } })
  emit(h.ctx, sessA, assistantEvent(6, 1, [{ type: 'text', text: '回复' }]))
  emit(h.ctx, sessA, { type: 'turn/end', data: { turn: 6, reason: { kind: 'completed' } } })
  assert.equal(h.handle.pending.size, 1)

  // completed turn with human text but no assistant text -> skipped with audit
  emit(h.ctx, sessA, { type: 'turn/start', data: { turn: 7 } })
  emit(h.ctx, sessA, { type: 'user/message', data: humanMsg('u7', '只有提问', 'rpc-7') })
  emit(h.ctx, sessA, assistantEvent(7, 1, [{ type: 'tool-call', id: 'c9', name: 'x', arguments: '{}' }]))
  emit(h.ctx, sessA, { type: 'turn/end', data: { turn: 7, reason: { kind: 'completed' } } })
  assert.equal(h.handle.pending.size, 1)
  const audit = readJsonl(h.cfg.auditPath)
  assert.ok(audit.some((r) => r.event === 'skipped' && r.reason === 'no_assistant_text' && r.turn === 7))
  assert.ok(audit.some((r) => r.event === 'discarded' && r.reason === 'aborted' && r.turn === 2))

  // second session is isolated
  captureTurn(h.ctx, 'sess-B', 1, 'B 的真人输入', 'B 的助手回复')
  assert.equal(h.handle.pending.size, 2)
  const recs = [...h.handle.pending.values()]
  assert.deepEqual(recs.map((r) => r.session_id).sort(), ['sess-B', 'sess:A'])
  const b = recs.find((r) => r.session_id === 'sess-B')
  assert.equal(b.user_text, 'B 的真人输入')
  assert.equal(b.assistant_text, 'B 的助手回复')
})

test('capture: long text is truncated with flags; user/message outside a turn is ignored', (t) => {
  const h = makeHarness(t, { maxUserChars: 10, maxAssistantChars: 6 })
  emit(h.ctx, { id: 's-trunc' }, { type: 'user/message', data: humanMsg('u', '游离的消息', 'rpc-x') })
  assert.equal(h.handle.pending.size, 0)
  emit(h.ctx, { id: 's-trunc' }, { type: 'turn/start', data: { turn: 1 } })
  emit(h.ctx, { id: 's-trunc' }, { type: 'user/message', data: humanMsg('u1', '一二三四五六七八九十十一', 'rpc-1') })
  emit(h.ctx, { id: 's-trunc' }, assistantEvent(1, 1, [{ type: 'text', text: 'ABCDEFGHIJ' }]))
  emit(h.ctx, { id: 's-trunc' }, { type: 'turn/end', data: { turn: 1, reason: { kind: 'completed' } } })
  const rec = [...h.handle.pending.values()][0]
  assert.equal(rec.user_text, '一二三四五六七八九十')
  assert.equal(rec.assistant_text, 'ABCDEF')
  assert.deepEqual(rec.truncated, { user: true, assistant: true })
})

test('pending queue: turns survive restart, are replayed, and the file is removed only after a done distill', async (t) => {
  const h1 = makeHarness(t, { autoWrite: false })
  captureTurn(h1.ctx, 'sess-replay', 1, '重启前的用户消息', '重启前的助手回复')
  assert.equal(h1.handle.pending.size, 1)
  const filesBefore = readdirSync(h1.cfg.pendingDir).filter((f) => f.endsWith('.json'))
  assert.equal(filesBefore.length, 1)
  await h1.ctx.dispose()

  const h2 = makeHarness(t, {
    autoWrite: true,
    idleSeconds: 0.2,
    batchTurns: 6,
    pendingDir: h1.cfg.pendingDir,
    auditPath: h1.cfg.auditPath,
    retryFailedMs: 120,
    workerEnv: { MOCK_LOG: h1.logPath, MOCK_CONTROL: h1.controlPath, MOCK_READY_DELAY_MS: '20' },
  })
  assert.equal(h2.handle.pending.size, 1, 'pending record loaded from disk')
  await waitFor(() => readJsonl(h1.logPath).filter((r) => r.method === 'distill').length === 1, { label: 'replayed distill request', timeout: 3000 })
  await waitFor(() => h2.handle.pending.size === 0, { label: 'pending drained after done' })
  const req = readJsonl(h1.logPath).find((r) => r.method === 'distill')
  assert.match(req.params.batch_id, /^bat_/)
  assert.equal(req.params.model, 'deepseek-chat')
  assert.equal(req.params.base_url, 'https://api.deepseek.com/chat/completions')
  assert.deepEqual(req.params.turns, [{ session_id: 'sess-replay', turn: 1, user: '重启前的用户消息', assistant: '重启前的助手回复' }])
  assert.equal(readdirSync(h1.cfg.pendingDir).filter((f) => f.endsWith('.json')).length, 0, 'turn file deleted after done')
  const audit = readJsonl(h1.cfg.auditPath)
  assert.ok(audit.some((r) => r.kind === 'ingest' && r.event === 'enqueued' && r.turn === 1))
  const res = audit.find((r) => r.kind === 'distill' && r.event === 'result')
  assert.equal(res.status, 'done')
  assert.equal(res.saved[0].id.startsWith('mem_auto_'), true)
  assert.equal(res.error, null)
})

test('pending queue: batchTurns triggers a batch before the idle window; idle triggers below the threshold', async (t) => {
  // N turns trigger
  const h = makeHarness(t, { autoWrite: true, batchTurns: 2, idleSeconds: 3600, retryFailedMs: 100 })
  await ready(h)
  captureTurn(h.ctx, 'sess-n', 1, '第一轮用户', '第一轮助手')
  await sleep(200)
  assert.equal(readJsonl(h.logPath).filter((r) => r.method === 'distill').length, 0, '1 < batchTurns(2): waits')
  assert.equal(h.handle.pending.size, 1)
  captureTurn(h.ctx, 'sess-n', 2, '第二轮用户', '第二轮助手')
  await waitFor(() => readJsonl(h.logPath).filter((r) => r.method === 'distill').length === 1, { label: 'distill after N turns', timeout: 3000 })
  const req = readJsonl(h.logPath).find((r) => r.method === 'distill')
  assert.deepEqual(req.params.turns.map((x) => x.turn), [1, 2])
  assert.deepEqual(req.params.turns.map((x) => x.user), ['第一轮用户', '第二轮用户'])
  await waitFor(() => h.handle.pending.size === 0, { label: 'batch drained' })

  // idle trigger below N
  const h2 = makeHarness(t, { autoWrite: true, batchTurns: 6, idleSeconds: 0.25, retryFailedMs: 100 })
  await ready(h2)
  captureTurn(h2.ctx, 'sess-idle', 1, '空闲触发用户', '空闲触发助手')
  await sleep(80)
  assert.equal(readJsonl(h2.logPath).filter((r) => r.method === 'distill').length, 0, 'not idle yet')
  await waitFor(() => readJsonl(h2.logPath).filter((r) => r.method === 'distill').length === 1, { label: 'idle-triggered distill', timeout: 3000 })
  const req2 = readJsonl(h2.logPath).find((r) => r.method === 'distill')
  assert.equal(req2.params.turns.length, 1)
  await waitFor(() => h2.handle.pending.size === 0, { label: 'idle batch drained' })
})

test('distill failure: batch stays on disk as failed and is retried; success then clears it', async (t) => {
  const h = makeHarness(t, { autoWrite: true, batchTurns: 1, idleSeconds: 0, retryFailedMs: 150 })
  writeFileSync(h.controlPath, 'fail_retry', 'utf8')
  await ready(h)
  captureTurn(h.ctx, 'sess-fail', 1, '会失败的一轮用户', '会失败的一轮助手')
  await waitFor(() => { const r = [...h.handle.pending.values()][0]; return r && r.state === 'failed' && r.attempts === 1 }, { label: 'failed state persisted', timeout: 3000 })
  let rec = [...h.handle.pending.values()][0]
  assert.equal(rec.last_error.code, 'llm_timeout')
  assert.equal(rec.last_error.retryable, true)
  assert.equal(typeof rec.next_retry_at, 'number')
  assert.ok(rec.next_retry_at > Date.now() - 1000)
  const onDisk = JSON.parse(readFileSync(join(h.cfg.pendingDir, rec.id + '.json'), 'utf8'))
  assert.equal(onDisk.state, 'failed')
  assert.equal(onDisk.last_error.code, 'llm_timeout')
  assert.equal(onDisk.user_text, '会失败的一轮用户')

  writeFileSync(h.controlPath, 'ok', 'utf8')
  await waitFor(() => readJsonl(h.logPath).filter((r) => r.method === 'distill').length >= 2, { label: 'retry dispatched', timeout: 3000 })
  await waitFor(() => h.handle.pending.size === 0, { label: 'batch cleared after retry success', timeout: 3000 })
  const audit = readJsonl(h.cfg.auditPath).filter((r) => r.kind === 'distill' && r.event === 'result')
  assert.equal(audit[0].status, 'failed')
  assert.equal(audit[0].error.code, 'llm_timeout')
  assert.equal(audit.at(-1).status, 'done')
  assert.equal(readdirSync(h.cfg.pendingDir).filter((f) => f.endsWith('.json')).length, 0)
})

test('distill failure: non-retryable error (missing credentials/auth) keeps the batch but does not auto-retry', async (t) => {
  const h = makeHarness(t, { autoWrite: true, batchTurns: 1, idleSeconds: 0, retryFailedMs: 80 })
  writeFileSync(h.controlPath, 'fail_noauth', 'utf8')
  await ready(h)
  captureTurn(h.ctx, 'sess-auth', 1, '没有凭据时的一轮用户', '没有凭据时的一轮助手')
  await waitFor(() => { const r = [...h.handle.pending.values()][0]; return r && r.state === 'failed' && r.attempts === 1 }, { label: 'non-retryable failure marked', timeout: 3000 })
  const rec = [...h.handle.pending.values()][0]
  assert.equal(rec.last_error.code, 'llm_http_error')
  assert.equal(rec.last_error.retryable, false)
  assert.equal(rec.next_retry_at, null)
  await sleep(350)
  assert.equal(readJsonl(h.logPath).filter((r) => r.method === 'distill').length, 1, 'no automatic retry for non-retryable error')
  assert.equal(h.handle.pending.size, 1, 'batch is kept for manual/later retry')
  assert.ok(existsSync(join(h.cfg.pendingDir, rec.id + '.json')))
})

test('distill request timeout marks the batch failed (retryable) and does not lose turns', async (t) => {
  const h = makeHarness(t, { autoWrite: true, batchTurns: 1, idleSeconds: 0, distillTimeoutMs: 150, retryFailedMs: 60000, deferMs: 5000 })
  writeFileSync(h.controlPath, 'hang', 'utf8')
  await ready(h)
  captureTurn(h.ctx, 'sess-hang', 1, '超时测试用户', '超时测试助手')
  await waitFor(() => { const r = [...h.handle.pending.values()][0]; return r && r.state === 'failed' && r.attempts === 1 }, { label: 'timeout failure marked', timeout: 3000 })
  const rec = [...h.handle.pending.values()][0]
  assert.equal(rec.last_error.code, 'timeout')
  assert.equal(rec.last_error.retryable, true)
  assert.ok(rec.next_retry_at > Date.now() + 5000)
  const audit = readJsonl(h.cfg.auditPath).filter((r) => r.kind === 'distill' && r.event === 'error')
  assert.equal(audit.length, 1)
  assert.equal(audit[0].error.code, 'timeout')
  assert.equal(h.handle.pending.size, 1)
})

test('batch id: deterministic hash of sorted ids (order-independent, distinct sets)', () => {
  const expected = 'bat_fa1844c2988ad15ab7b49e0ece096845' // sha256('["a","b","c"]').slice(0, 32)
  assert.equal(batchIdForIds(['a', 'b', 'c']), expected)
  assert.equal(batchIdForIds(['c', 'a', 'b']), expected)
  assert.equal(batchIdForIds(['b', 'c', 'a']), expected)
  assert.notEqual(batchIdForIds(['a', 'b']), expected)
  assert.notEqual(batchIdForIds(['a', 'b', 'd']), expected)
  assert.match(expected, /^bat_[0-9a-f]{32}$/)
})

test('distill retry: timeout then retry sends the same deterministic batch_id', async (t) => {
  const h = makeHarness(t, { autoWrite: true, batchTurns: 1, idleSeconds: 0, distillTimeoutMs: 150, retryFailedMs: 100, deferMs: 20 })
  writeFileSync(h.controlPath, 'hang', 'utf8')
  await ready(h)
  captureTurn(h.ctx, 'sess-idem-timeout', 1, '超时幂等测试用户', '超时幂等测试助手')
  await waitFor(() => { const r = [...h.handle.pending.values()][0]; return r && r.state === 'failed' && r.attempts === 1 }, { label: 'first timeout failure', timeout: 3000 })
  const rec = [...h.handle.pending.values()][0]
  assert.equal(rec.last_error.code, 'timeout')
  const firstReq = readJsonl(h.logPath).filter((r) => r.method === 'distill')[0]
  assert.equal(firstReq.params.batch_id, batchIdForIds([rec.id]))
  assert.equal(rec.batch_id, firstReq.params.batch_id)

  writeFileSync(h.controlPath, 'ok', 'utf8')
  await waitFor(() => h.handle.pending.size === 0, { label: 'retry completed', timeout: 4000 })
  const reqs = readJsonl(h.logPath).filter((r) => r.method === 'distill')
  assert.equal(reqs.length, 2, 'one timed-out attempt plus one retry')
  assert.equal(reqs[0].params.batch_id, reqs[1].params.batch_id, 'retry keeps the same batch_id')
  assert.deepEqual(reqs[1].params.turns, reqs[0].params.turns, 'retry carries the same turn ids/content')
  const audit = readJsonl(h.cfg.auditPath).filter((r) => r.kind === 'distill' && r.event === 'result')
  assert.equal(audit.at(-1).status, 'done')
  assert.equal(audit.at(-1).batchId, firstReq.params.batch_id)
})

test('distill busy: pending record is kept untouched, busy is audited, short-delay retry hits done and clears it', async (t) => {
  const h = makeHarness(t, {
    autoWrite: true, batchTurns: 1, idleSeconds: 0,
    retryFailedMs: 60000, deferMs: 5000,
    busyRetryMs: 5000, busyRetryMinMs: 250, busyRetryMaxMs: 600,
  }, { MOCK_BUSY_RETRY_MS: '300' })
  writeFileSync(h.controlPath, 'busy_once', 'utf8')
  await ready(h)
  captureTurn(h.ctx, 'sess-busy', 1, '忙等测试用户', '忙等测试助手')
  const busyAudit = await waitFor(() => readJsonl(h.cfg.auditPath).find((r) => r.kind === 'distill' && r.event === 'busy'), { label: 'busy audited', timeout: 4000 })
  const rec = [...h.handle.pending.values()][0]
  assert.ok(rec, 'pending record kept while another process holds the lease')
  assert.equal(busyAudit.batchId, batchIdForIds([rec.id]))
  assert.deepEqual(busyAudit.ids, [rec.id])
  assert.equal(busyAudit.sessionId, 'sess-busy')
  assert.equal(busyAudit.status, 'busy')
  assert.equal(busyAudit.retryAfterMs, 300, 'server retry_after_ms is honoured inside [min,max]')
  assert.ok(busyAudit.elapsedMs >= 0)
  // Not treated as a failure: state, attempts, last_error and the retry schedule are untouched.
  assert.equal(rec.state, 'pending')
  assert.equal(rec.attempts, 0)
  assert.equal(rec.last_error, null)
  assert.equal(rec.next_retry_at, null)
  const onDisk = JSON.parse(readFileSync(join(h.cfg.pendingDir, rec.id + '.json'), 'utf8'))
  assert.equal(onDisk.state, 'pending')
  assert.equal(onDisk.attempts, 0)
  assert.equal(onDisk.last_error, null)
  assert.equal(onDisk.next_retry_at, null)
  assert.equal(readJsonl(h.logPath).filter((r) => r.method === 'distill').length, 1, 'no immediate re-dispatch during the hold')

  await waitFor(() => h.handle.pending.size === 0, { label: 'retry after hold succeeded', timeout: 4000 })
  const reqs = readJsonl(h.logPath).filter((r) => r.method === 'distill')
  assert.equal(reqs.length, 2, 'exactly one busy attempt plus one successful retry')
  assert.equal(reqs[1].params.batch_id, reqs[0].params.batch_id, 'retry keeps the deterministic batch_id')
  assert.deepEqual(reqs[1].params.turns, reqs[0].params.turns)
  const audit = readJsonl(h.cfg.auditPath).filter((r) => r.kind === 'distill')
  assert.deepEqual(audit.map((r) => r.event), ['busy', 'result'], 'no error and no failed/partial result was recorded')
  assert.equal(audit.at(-1).status, 'done')
  assert.equal(audit.at(-1).batchId, busyAudit.batchId)
  assert.ok(Date.parse(audit[1].at) - Date.parse(audit[0].at) >= 250, 'retry was delayed, not a hot loop')
  assert.equal(readdirSync(h.cfg.pendingDir).filter((f) => f.endsWith('.json')).length, 0, 'pending file removed only after done')
})

test('distill busy repeated: every busy reschedules after the clamped delay, never fails the batch; done later clears it', async (t) => {
  const h = makeHarness(t, {
    autoWrite: true, batchTurns: 1, idleSeconds: 0,
    retryFailedMs: 60000, deferMs: 5000,
    busyRetryMs: 60, busyRetryMinMs: 30, busyRetryMaxMs: 80,
  }, { MOCK_BUSY_RETRY_MS: '10' })
  writeFileSync(h.controlPath, 'busy', 'utf8')
  await ready(h)
  captureTurn(h.ctx, 'sess-busy-rep', 1, '重复忙等用户', '重复忙等助手')
  await waitFor(() => readJsonl(h.cfg.auditPath).filter((r) => r.kind === 'distill' && r.event === 'busy').length >= 3, { label: 'three busy audits', timeout: 4000 })
  const rec = [...h.handle.pending.values()][0]
  assert.ok(rec, 'pending record still present after repeated busy')
  assert.equal(rec.state, 'pending')
  assert.equal(rec.attempts, 0)
  assert.equal(rec.last_error, null)
  const busies = readJsonl(h.cfg.auditPath).filter((r) => r.kind === 'distill' && r.event === 'busy')
  for (const b of busies) assert.ok(b.retryAfterMs >= 30 && b.retryAfterMs <= 80, 'retry_after_ms clamped into [min,max], got ' + b.retryAfterMs)
  assert.ok(busies.some((b) => b.retryAfterMs === 30), 'server value below the floor is raised to busyRetryMinMs')
  const countReqs = () => readJsonl(h.logPath).filter((r) => r.method === 'distill').length
  const n1 = countReqs()
  await sleep(120)
  const n2 = countReqs()
  assert.ok(n2 - n1 <= 6, 'bounded retry rate (no hot loop): ' + (n2 - n1) + ' requests in 120ms with a 30ms floor')
  assert.equal([...h.handle.pending.values()][0].state, 'pending')
  assert.equal([...h.handle.pending.values()][0].attempts, 0)

  writeFileSync(h.controlPath, 'ok', 'utf8')
  await waitFor(() => h.handle.pending.size === 0, { label: 'busy lifted, retry finished', timeout: 4000 })
  const audit = readJsonl(h.cfg.auditPath).filter((r) => r.kind === 'distill')
  assert.equal(audit.filter((r) => r.event === 'error' || (r.event === 'result' && r.status !== 'done')).length, 0)
  assert.equal(audit.at(-1).event, 'result')
  assert.equal(audit.at(-1).status, 'done')
  assert.equal(readdirSync(h.cfg.pendingDir).filter((f) => f.endsWith('.json')).length, 0)
})

test('pending queue: a non-retryable failed batch is revived once after restart (creds fixed scenario)', async (t) => {
  const h = makeHarness(t, { autoWrite: true, batchTurns: 1, idleSeconds: 0, retryFailedMs: 80 })
  writeFileSync(h.controlPath, 'fail_noauth', 'utf8')
  await ready(h)
  captureTurn(h.ctx, 'sess-revive', 1, '重启后应重试的用户', '重启后应重试的助手')
  await waitFor(() => { const r = [...h.handle.pending.values()][0]; return r && r.state === 'failed' && r.attempts === 1 }, { label: 'non-retryable failure persisted', timeout: 3000 })
  const recBefore = [...h.handle.pending.values()][0]
  assert.equal(recBefore.next_retry_at, null)
  await h.ctx.dispose()

  const h2 = makeHarness(t, {
    autoWrite: true,
    batchTurns: 1,
    idleSeconds: 0,
    pendingDir: h.cfg.pendingDir,
    auditPath: h.cfg.auditPath,
    workerEnv: { MOCK_LOG: h.logPath, MOCK_CONTROL: h.controlPath, MOCK_READY_DELAY_MS: '20' },
  })
  writeFileSync(h.controlPath, 'ok', 'utf8')
  await waitFor(() => h2.handle.pending.size === 0, { label: 'revived batch distilled after restart', timeout: 3000 })
  const audit = readJsonl(h.cfg.auditPath)
  assert.ok(audit.some((r) => r.kind === 'ingest' && r.event === 'revived_failed' && r.id === recBefore.id))
  const reqs = readJsonl(h.logPath).filter((r) => r.method === 'distill')
  assert.equal(reqs.length, 2, 'one failed attempt before restart, one success after')
  assert.equal(reqs[0].params.batch_id, reqs[1].params.batch_id, 'restart replay keeps the same batch_id')
  assert.equal(reqs[0].params.batch_id, batchIdForIds([recBefore.id]))
})

// ───────────────────────────────────────────────────────────── tools (mock worker)

test('tools: registered with schema + output; memory_search uses vector then keyword fallback', async (t) => {
  const h = makeHarness(t)
  await ready(h)
  assert.deepEqual(h.ctx.toolDefs.map((d) => d.name).sort(), ['memory_forget', 'memory_save', 'memory_search'])
  for (const def of h.ctx.toolDefs) {
    assert.equal(typeof def.description, 'string')
    assert.ok(def.description.length > 0 && def.description.length < 80)
    assert.equal(def.parameters.type, 'object')
    assert.equal(typeof def.parameters.required?.length, 'number')
    assert.equal(def.output.schema.type, 'object')
    assert.equal(def.output.schema.required[0], 'text')
    assert.equal(typeof def.output.render, 'function')
    assert.equal(typeof def.execute, 'function')
  }
  const search = h.ctx.toolDefs.find((d) => d.name === 'memory_search')
  const hit = await search.execute({ query: 'MEM_HIT 查一下', top_k: 3 }, { signal: new AbortController().signal })
  assert.deepEqual(Object.keys(hit), ['text'])
  assert.match(hit.text, /向量检索命中 2 条（min_score=0\.55）/)
  assert.ok(hit.text.includes('[mem_hit1] score=0.7100'))
  assert.ok(hit.text.includes('[mem_hit2] score=0.6400'))
  assert.ok(hit.text.includes('用户偏好把测试报告写成短摘要。'))
  const rendered = search.output.render({ query: 'x' }, hit)
  assert.deepEqual(rendered, [{ type: 'text', text: hit.text }])
  const recallReq = readJsonl(h.logPath).filter((r) => r.method === 'recall').at(-1)
  assert.equal(recallReq.params.top_k, 3)
  assert.equal(recallReq.params.budget_chars, null)

  const miss = await search.execute({ query: '普通问题没有命中' }, {})
  assert.ok(miss.text.includes('没有相关度 ≥ 0.55'))
  assert.deepEqual(Object.keys(miss), ['text'])
  const empty = await search.execute({ query: '   ' }, {})
  assert.ok(empty.text.includes('query 不能为空'))

  // loading -> keyword fallback immediately
  const loading = makeHarness(t, {}, { MOCK_MODE: 'never_ready' })
  const kwTool = loading.ctx.toolDefs.find((d) => d.name === 'memory_search')
  const t0 = Date.now()
  const kw = await kwTool.execute({ query: '静音门槛校准' }, {})
  assert.ok(Date.now() - t0 < 250, 'keyword path should not wait for the model')
  assert.ok(kw.text.includes('向量模型状态：loading'))
  assert.ok(kw.text.includes('关键词检索命中 1 条'))
  assert.ok(kw.text.includes('[mem_kw1]'))
  assert.ok(kw.text.includes('mode=keyword'))
  assert.equal(readJsonl(loading.logPath).filter((r) => r.method === 'recall').length, 0)
  assert.equal(readJsonl(loading.logPath).filter((r) => r.method === 'search').length, 1)

  // recall error -> keyword fallback, honest about the degradation
  const errored = makeHarness(t, {}, { MOCK_MODE: 'recall_error' })
  await ready(errored)
  const errTool = errored.ctx.toolDefs.find((d) => d.name === 'memory_search')
  const fb = await errTool.execute({ query: 'MEM_HIT' }, {})
  assert.ok(fb.text.includes('向量检索不可用（model_error）'))
  assert.ok(fb.text.includes('[mem_kw1]'))
  assert.equal(readJsonl(errored.logPath).filter((r) => r.method === 'search').length, 1)
})

test('tools: memory_save passes the manual source through the gate; memory_forget maps results', async (t) => {
  const h = makeHarness(t)
  await ready(h)
  const save = h.ctx.toolDefs.find((d) => d.name === 'memory_save')
  const forget = h.ctx.toolDefs.find((d) => d.name === 'memory_forget')

  const saved = await save.execute({ content: '用户偏好把测试报告写成短摘要。', kind: 'work', tags: ['测试', '偏好'], mtype: 'preference' }, {})
  assert.match(saved.text, /^已写入记忆 mem_mock_\d+（chars=\d+, kind=work）。$/)
  const req = readJsonl(h.logPath).filter((r) => r.method === 'gate_save').at(-1)
  assert.equal(req.params.content, '用户偏好把测试报告写成短摘要。')
  assert.equal(req.params.kind, 'work')
  assert.deepEqual(req.params.tags, ['测试', '偏好'])
  assert.equal(req.params.mtype, 'preference')
  assert.equal(req.params.source.via, 'manual')
  assert.equal(req.params.source.tool, 'memory_save')
  assert.equal(typeof req.params.source.at, 'string')
  assert.ok(Array.isArray(req.params.tags))

  const dup = await save.execute({ content: 'DUP 这条已经存在' }, {})
  assert.ok(dup.text.startsWith('未写入：duplicate_exact'))
  assert.ok(dup.text.includes('mem_dup'))
  const empty = await save.execute({ content: '   ' }, {})
  assert.ok(empty.text.includes('未写入：content 为空'))
  assert.deepEqual(save.output.render({}, saved), [{ type: 'text', text: saved.text }])

  const del = await forget.execute({ id: 'mem_mock_1' }, {})
  assert.equal(del.text, '已软删除记忆 mem_mock_1（不再参与召回/检索）。')
  const missing = await forget.execute({ id: 'mem_missing' }, {})
  assert.equal(missing.text, '没有找到记忆 mem_missing（可能已删除）。')
  assert.equal(readJsonl(h.logPath).filter((r) => r.method === 'forget').at(-1).params.id, 'mem_missing')

  // loading -> honest failure, not pretend success
  const loading = makeHarness(t, {}, { MOCK_MODE: 'never_ready' })
  const slowSave = loading.ctx.toolDefs.find((d) => d.name === 'memory_save')
  const failed = await slowSave.execute({ content: '模型还没就绪时想写入的一条记忆。' }, {})
  assert.ok(failed.text.startsWith('写入失败（model_loading）'))
})

test('pre-step: per-session deduplication skips already-injected memory IDs and isolates sessions', async (t) => {
  const h = makeHarness(t)
  await ready(h)

  // Turn 1 in sess-A injects mem_hit1 and mem_hit2
  const r1 = await runPreStep(h, makeDecision('MEM_HIT 第一轮', 'rpc-d1'), { agent: { session: { id: 'sess-A' } }, turn: 1 })
  assert.equal(r1.out.messages.length, 2)

  // Turn 2 in sess-A hits the same IDs -> all deduped, nothing injected
  const d2 = makeDecision('MEM_HIT 第二轮', 'rpc-d2')
  const r2 = await runPreStep(h, d2, { agent: { session: { id: 'sess-A' } }, turn: 2 })
  assert.equal(r2.out, d2)
  assert.equal(r2.out.messages.length, 1)

  const auditsA = readJsonl(h.cfg.auditPath).filter((r) => r.kind === 'recall' && r.sessionId === 'sess-A')
  assert.equal(auditsA.length, 2)
  assert.equal(auditsA[0].outcome, 'injected')
  assert.equal(auditsA[1].outcome, 'no_hit')
  assert.equal(auditsA[1].reason, 'all_deduped')
  assert.deepEqual(auditsA[1].dedupedIds, ['mem_hit1', 'mem_hit2'])
  assert.equal(auditsA[1].dedupedCount, 2)

  // sess-B is isolated and still receives both memories
  const rB = await runPreStep(h, makeDecision('MEM_HIT 另一个会话', 'rpc-d3'), { agent: { session: { id: 'sess-B' } }, turn: 1 })
  assert.equal(rB.out.messages.length, 2)

  // Partial dedupe: pre-seed mem_hit1 in sess-C so only mem_hit2 is injected
  h.handle.recalledIdsBySession.set('sess-C', new Set(['mem_hit1']))
  const rC = await runPreStep(h, makeDecision('MEM_HIT 部分重复', 'rpc-d4'), { agent: { session: { id: 'sess-C' } }, turn: 1 })
  assert.equal(rC.out.messages.length, 2)
  const textC = rC.out.messages[0].content[0].text
  assert.ok(!textC.includes('用户偏好把测试报告写成短摘要。'), 'already-seen mem_hit1 skipped')
  assert.ok(textC.includes('项目代号蓝鲸，交付目标是离线记忆插件。'), 'unseen mem_hit2 injected')
  const auditC = readJsonl(h.cfg.auditPath).filter((r) => r.kind === 'recall' && r.sessionId === 'sess-C').at(-1)
  assert.deepEqual(auditC.injectedIds, ['mem_hit2'])
  assert.deepEqual(auditC.dedupedIds, ['mem_hit1'])
  assert.equal(auditC.dedupedCount, 1)

  // dedupePerSession: false restores repeated injection
  const off = makeHarness(t, { dedupePerSession: false })
  await ready(off)
  const off1 = await runPreStep(off, makeDecision('MEM_HIT 1', 'rpc-o1'), { agent: { session: { id: 'sess-off' } }, turn: 1 })
  const off2 = await runPreStep(off, makeDecision('MEM_HIT 2', 'rpc-o2'), { agent: { session: { id: 'sess-off' } }, turn: 2 })
  assert.equal(off1.out.messages.length, 2)
  assert.equal(off2.out.messages.length, 2)
})

test('worker: lazyWorker defers startup when inject=false and autoWrite=false, starts on first tool call', async (t) => {
  const h = makeHarness(t, { inject: false, autoWrite: false, lazyWorker: true })
  assert.equal(h.handle.worker.child, null, 'worker not spawned at boot')
  assert.equal(h.handle.worker.state, 'stopped')
  const deferredAudit = readJsonl(h.cfg.auditPath).filter((r) => r.kind === 'worker' && r.event === 'lazy_deferred')
  assert.equal(deferredAudit.length, 1)

  const search = h.ctx.toolDefs.find((d) => d.name === 'memory_search')
  const res = await search.execute({ query: '静音门槛校准' }, {})
  assert.ok(h.handle.worker.child, 'worker spawned on first tool call')
  assert.ok(res.text.includes('关键词检索命中 1 条') || res.text.includes('向量检索'))
  const lazyStarts = readJsonl(h.cfg.auditPath).filter((r) => r.kind === 'worker' && r.event === 'lazy_start')
  assert.equal(lazyStarts.length, 1)
  await ready(h)
  const hit = await search.execute({ query: 'MEM_HIT 查一下' }, {})
  assert.ok(hit.text.includes('向量检索命中 2 条'))
})

test('plugin contract: apply returns runtime handle and dispose terminates the worker (no orphan)', async (t) => {
  const h = makeHarness(t)
  await ready(h)
  const pid = h.handle.worker.child && h.handle.worker.child.pid
  assert.ok(pid > 0)
  await h.ctx.dispose()
  assert.equal(h.handle.worker.child, null)
  assert.equal(h.handle.worker.state, 'stopped')
  assert.equal(h.handle.worker.pending.size, 0)
  assert.equal(h.handle.worker.disposed, true)
  assert.ok(DEFAULTS.minScore >= 0.5 && DEFAULTS.minScore < 0.6)
})

// ───────────────────────────────────────────────── on-demand worker + idle exit

function lifecycleIn(logPath, event) {
  return readJsonl(logPath).filter((r) => r.event === event && typeof r.pid === 'number')
}

function lifecycle(h, event) {
  return lifecycleIn(h.logPath, event)
}

function workerAudit(h) {
  return readJsonl(h.cfg.auditPath).filter((r) => r.kind === 'worker')
}

test('on-demand: autoWrite:true + inject:false does not spawn at boot; empty queue stays without worker', async (t) => {
  const h = makeHarness(t, { inject: false, autoWrite: true, capture: true, lazyWorker: true, idleSeconds: 3600, batchTurns: 6, workerIdleMs: 80 })
  assert.equal(h.handle.worker.child, null, 'no worker at boot')
  assert.equal(h.handle.worker.state, 'stopped')
  assert.equal(h.handle.cfg.autoWrite, true)
  assert.equal(h.handle.cfg.capture, true)
  assert.equal(h.handle.cfg.inject, false)
  assert.equal(h.handle.cfg.lazyWorker, true)
  const deferred = workerAudit(h).filter((r) => r.event === 'lazy_deferred')
  assert.equal(deferred.length, 1)
  assert.equal(deferred[0].autoWrite, true)
  await sleep(300)
  assert.equal(lifecycle(h, 'spawn').length, 0, 'no spawn without work')
  assert.equal(h.handle.worker.child, null)
  assert.equal(workerAudit(h).filter((r) => r.event === 'lazy_start').length, 0)

  // Capturing below the threshold only arms a future session timer; it must not pull the worker.
  captureTurn(h.ctx, 'sess-wait', 1, '第一轮用户', '第一轮助手')
  assert.equal(h.handle.pending.size, 1)
  await sleep(220)
  assert.equal(lifecycle(h, 'spawn').length, 0, 'future idle timer does not need the worker yet')
  assert.equal(h.handle.worker.child, null)
  assert.equal(h.handle.worker.state, 'stopped')
  assert.equal(h.handle.pending.size, 1, 'turn stays persisted on disk')
})

test('on-demand: full batch pulls the worker, distill succeeds, idle exit is graceful and audited; next batch respawns', async (t) => {
  const h = makeHarness(t, { inject: false, autoWrite: true, capture: true, lazyWorker: true, batchTurns: 2, idleSeconds: 3600, workerIdleMs: 120 })
  assert.equal(h.handle.worker.child, null)
  captureTurn(h.ctx, 'sess-od', 1, '第一轮用户', '第一轮助手')
  await sleep(120)
  assert.equal(lifecycle(h, 'spawn').length, 0, '1 < batchTurns(2): no worker yet')
  assert.equal(h.handle.pending.size, 1)
  captureTurn(h.ctx, 'sess-od', 2, '第二轮用户', '第二轮助手')
  await waitFor(() => readJsonl(h.logPath).filter((r) => r.method === 'distill').length === 1, { label: 'on-demand distill dispatched', timeout: 3000 })
  await waitFor(() => h.handle.pending.size === 0, { label: 'on-demand batch drained' })
  const firstSpawn = lifecycle(h, 'spawn')
  assert.equal(firstSpawn.length, 1, 'exactly one spawn for the first batch')
  const firstPid = firstSpawn[0].pid
  assert.equal(h.handle.worker.child.pid, firstPid)
  const req = readJsonl(h.logPath).find((r) => r.method === 'distill')
  assert.match(req.params.batch_id, /^bat_[0-9a-f]{32}$/)
  assert.deepEqual(req.params.turns.map((x) => x.turn), [1, 2])

  await waitFor(() => workerAudit(h).some((r) => r.event === 'idle_exit'), { label: 'idle_exit audit', timeout: 3000 })
  await waitFor(() => h.handle.worker.child === null && h.handle.worker.state === 'stopped', { label: 'worker stopped after idle exit', timeout: 2000 })
  const exits = lifecycle(h, 'exit')
  assert.equal(exits.length, 1)
  assert.equal(exits[0].pid, firstPid, 'mock logged a graceful EOF exit for the first worker')
  const wa = workerAudit(h)
  const idleAudit = wa.find((r) => r.event === 'idle_exit')
  assert.equal(idleAudit.pid, firstPid)
  assert.equal(idleAudit.idleMs, 120)
  const exitAudit = wa.filter((r) => r.event === 'exit')
  assert.equal(exitAudit.length, 1)
  assert.equal(exitAudit[0].reason, 'idle')
  assert.equal(exitAudit[0].signal, null)
  assert.equal(wa.filter((r) => r.event === 'restart_scheduled').length, 0, 'idle exit is not a crash restart')
  assert.equal(wa.filter((r) => r.event === 'give_up').length, 0)

  await sleep(250) // > 2 * workerIdleMs: nothing pulls it back while there is no work
  assert.equal(lifecycle(h, 'spawn').length, 1, 'no respawn while idle without work')
  assert.equal(h.handle.worker.state, 'stopped')

  captureTurn(h.ctx, 'sess-od', 3, '第三轮用户', '第三轮助手')
  captureTurn(h.ctx, 'sess-od', 4, '第四轮用户', '第四轮助手')
  await waitFor(() => readJsonl(h.logPath).filter((r) => r.method === 'distill').length === 2, { label: 'second on-demand batch', timeout: 3000 })
  await waitFor(() => h.handle.pending.size === 0, { label: 'second batch drained' })
  const spawns2 = lifecycle(h, 'spawn')
  assert.equal(spawns2.length, 2, 'exactly one fresh spawn for the next batch')
  assert.notEqual(spawns2[1].pid, firstPid)
  const reqs = readJsonl(h.logPath).filter((r) => r.method === 'distill')
  assert.deepEqual(reqs[1].params.turns.map((x) => x.turn), [3, 4])
  assert.match(reqs[1].params.batch_id, /^bat_[0-9a-f]{32}$/)
  await waitFor(() => lifecycle(h, 'exit').length === 2, { label: 'second idle exit', timeout: 3000 })
  await waitFor(() => h.handle.worker.child === null && h.handle.worker.state === 'stopped', { label: 'worker stopped after second idle exit', timeout: 2000 })
  assert.equal(workerAudit(h).filter((r) => r.event === 'idle_exit').length, 2)
})

test('on-demand: pending on disk at boot waits for its idleSeconds timer, pulls the worker when due, and respawns for a later timer', async (t) => {
  const h1 = makeHarness(t, { inject: false, autoWrite: false, workerIdleMs: 100 })
  captureTurn(h1.ctx, 'sess-disk', 1, '磁盘里的用户消息', '磁盘里的助手回复')
  assert.equal(lifecycle(h1, 'spawn').length, 0, 'capture alone never starts a worker')
  await h1.ctx.dispose()

  const h2 = makeHarness(t, {
    autoWrite: true,
    inject: false,
    capture: true,
    lazyWorker: true,
    idleSeconds: 0.6,
    batchTurns: 6,
    workerIdleMs: 100,
    pendingDir: h1.cfg.pendingDir,
    auditPath: h1.cfg.auditPath,
    workerEnv: { MOCK_LOG: h1.logPath, MOCK_CONTROL: h1.controlPath, MOCK_READY_DELAY_MS: '20' },
  })
  assert.equal(h2.handle.pending.size, 1, 'pending record loaded from disk')
  assert.equal(h2.handle.worker.child, null, 'not due yet: no worker pulled at boot')
  await sleep(150)
  assert.equal(lifecycleIn(h1.logPath, 'spawn').length, 0, 'still waiting for idleSeconds')
  assert.equal(h2.handle.worker.state, 'stopped')
  await waitFor(() => readJsonl(h1.logPath).filter((r) => r.method === 'distill').length === 1, { label: 'timer-triggered distill', timeout: 3000 })
  await waitFor(() => h2.handle.pending.size === 0, { label: 'timer-triggered batch drained' })
  assert.equal(lifecycleIn(h1.logPath, 'spawn').length, 1, 'timer expiry pulled the first worker')
  const firstPid = lifecycleIn(h1.logPath, 'spawn')[0].pid
  assert.ok(workerAudit(h2).some((r) => r.event === 'lazy_start'))
  await waitFor(() => lifecycleIn(h1.logPath, 'exit').length === 1, { label: 'first idle exit', timeout: 3000 })
  assert.equal(lifecycleIn(h1.logPath, 'exit')[0].pid, firstPid)
  await waitFor(() => h2.handle.worker.child === null && h2.handle.worker.state === 'stopped', { label: 'worker detached after first idle exit', timeout: 2000 })

  // The worker is gone while the next idleSeconds countdown runs; expiry must pull a fresh one.
  captureTurn(h2.ctx, 'sess-disk', 2, '第二轮用户', '第二轮助手')
  await sleep(200)
  assert.equal(lifecycleIn(h1.logPath, 'spawn').length, 1, 'no worker while the new idleSeconds timer runs')
  await waitFor(() => readJsonl(h1.logPath).filter((r) => r.method === 'distill').length === 2, { label: 'distill after respawn from timer', timeout: 3000 })
  await waitFor(() => h2.handle.pending.size === 0, { label: 'second timer batch drained' })
  const spawns = lifecycleIn(h1.logPath, 'spawn')
  assert.equal(spawns.length, 2, 'timer expiry after idle exit pulled exactly one fresh worker')
  assert.notEqual(spawns[1].pid, firstPid)
  const reqs = readJsonl(h1.logPath).filter((r) => r.method === 'distill')
  assert.deepEqual(reqs[1].params.turns.map((x) => x.turn), [2])
  assert.equal(workerAudit(h2).filter((r) => r.event === 'restart_scheduled').length, 0)
  assert.equal(workerAudit(h2).filter((r) => r.event === 'give_up').length, 0)
})

test('on-demand: a due batch already on disk at boot pulls the worker right away', async (t) => {
  const h1 = makeHarness(t, { inject: false, autoWrite: false, batchTurns: 2 })
  captureTurn(h1.ctx, 'sess-due', 1, '到期批用户一', '到期批助手一')
  captureTurn(h1.ctx, 'sess-due', 2, '到期批用户二', '到期批助手二')
  assert.equal(h1.handle.pending.size, 2)
  assert.equal(lifecycle(h1, 'spawn').length, 0)
  await h1.ctx.dispose()

  const h2 = makeHarness(t, {
    autoWrite: true,
    inject: false,
    capture: true,
    lazyWorker: true,
    idleSeconds: 3600,
    batchTurns: 2,
    workerIdleMs: 100,
    pendingDir: h1.cfg.pendingDir,
    auditPath: h1.cfg.auditPath,
    workerEnv: { MOCK_LOG: h1.logPath, MOCK_CONTROL: h1.controlPath, MOCK_READY_DELAY_MS: '20' },
  })
  await waitFor(() => readJsonl(h1.logPath).filter((r) => r.method === 'distill').length === 1, { label: 'boot replay distill', timeout: 3000 })
  await waitFor(() => h2.handle.pending.size === 0, { label: 'boot replay drained' })
  assert.equal(lifecycleIn(h1.logPath, 'spawn').length, 1, 'only the due pending batch pulled the worker')
  const req = readJsonl(h1.logPath).find((r) => r.method === 'distill')
  assert.deepEqual(req.params.turns.map((x) => x.turn), [1, 2])
  await waitFor(() => lifecycleIn(h1.logPath, 'exit').length === 1, { label: 'idle exit after boot replay', timeout: 3000 })
  await waitFor(() => h2.handle.worker.child === null && h2.handle.worker.state === 'stopped', { label: 'worker detached after boot replay idle exit', timeout: 2000 })
})

test('on-demand tools: first save keeps model_loading semantics; tool-started worker idle-exits and a later call re-pulls it', async (t) => {
  const h = makeHarness(t, { inject: false, autoWrite: false, capture: false, lazyWorker: true, workerIdleMs: 450 }, { MOCK_READY_DELAY_MS: '200' })
  assert.equal(h.handle.worker.child, null)
  const save = h.ctx.toolDefs.find((d) => d.name === 'memory_save')
  const search = h.ctx.toolDefs.find((d) => d.name === 'memory_search')
  const failed = await save.execute({ content: '模型加载中想写入的一条记忆。' }, {})
  assert.ok(failed.text.startsWith('写入失败（model_loading）'), failed.text)
  assert.equal(lifecycle(h, 'spawn').length, 1, 'lazy start on first tool call')
  assert.equal(workerAudit(h).filter((r) => r.event === 'lazy_start').length, 1)
  await ready(h)
  await waitFor(() => lifecycle(h, 'exit').length === 1, { label: 'tool-started worker idle exit', timeout: 3000 })
  await waitFor(() => h.handle.worker.child === null && h.handle.worker.state === 'stopped', { label: 'tool worker stopped', timeout: 2000 })
  const firstPid = lifecycle(h, 'spawn')[0].pid
  assert.equal(lifecycle(h, 'exit')[0].pid, firstPid)
  assert.equal(workerAudit(h).find((r) => r.event === 'idle_exit').pid, firstPid)
  assert.equal(workerAudit(h).find((r) => r.event === 'exit').reason, 'idle')

  const res = await search.execute({ query: 'MEM_HIT 查一下' }, { signal: new AbortController().signal })
  assert.equal(lifecycle(h, 'spawn').length, 2, 'later tool call re-pulls a worker')
  assert.notEqual(h.handle.worker.child.pid, firstPid)
  assert.ok(res.text.includes('关键词检索命中 1 条'), 'loading path still degrades to keyword search immediately')
  assert.ok(res.text.includes('向量模型状态：loading'))
  await ready(h)
  const hit = await search.execute({ query: 'MEM_HIT 查一下' }, {})
  assert.ok(hit.text.includes('向量检索命中 2 条'))
  assert.equal(lifecycle(h, 'spawn').length, 2, 'same fresh worker reused once ready')
  await waitFor(() => lifecycle(h, 'exit').length === 2, { label: 'second tool worker idle exit', timeout: 3000 })
  assert.equal(lifecycle(h, 'exit')[1].pid, lifecycle(h, 'spawn')[1].pid)
  await waitFor(() => h.handle.worker.child === null && h.handle.worker.state === 'stopped', { label: 'tool worker detached', timeout: 2000 })
})

test('on-demand tools: a call during the idle countdown cancels the exit and reuses the same worker', async (t) => {
  const h = makeHarness(t, { inject: false, autoWrite: false, capture: false, lazyWorker: true, workerIdleMs: 400 })
  const search = h.ctx.toolDefs.find((d) => d.name === 'memory_search')
  const r1 = await search.execute({ query: '静音门槛校准' }, {})
  assert.ok(r1.text.includes('关键词检索命中 1 条'))
  await ready(h)
  const pid = h.handle.worker.child.pid
  const r2 = await search.execute({ query: 'MEM_HIT 查一下' }, {})
  assert.ok(r2.text.includes('向量检索命中 2 条'))
  assert.equal(h.handle.worker.child.pid, pid, 'same process reused')
  assert.equal(lifecycle(h, 'spawn').length, 1)
  assert.equal(workerAudit(h).filter((r) => r.event === 'idle_exit').length, 0, 'exit countdown was cancelled and never fired')
  const lastCallAt = Date.now()
  await waitFor(() => lifecycle(h, 'exit').length === 1, { label: 'idle exit after last tool call', timeout: 3000 })
  assert.equal(lifecycle(h, 'exit')[0].pid, pid)
  assert.equal(lifecycle(h, 'spawn').length, 1, 'no extra spawn before exit')
  assert.ok(Date.now() - lastCallAt >= 250, 'exit waited for the idle window measured from the last call')
  const r3 = await search.execute({ query: '静音门槛校准' }, {})
  assert.equal(lifecycle(h, 'spawn').length, 2, 'a call after exit spawns a fresh worker')
  assert.ok(r3.text.includes('关键词检索命中 1 条') || r3.text.includes('向量检索命中'))
  await ready(h)
})

test('on-demand: a session timer firing during the idle countdown cancels the exit and reuses the worker', async (t) => {
  const h = makeHarness(t, { inject: false, autoWrite: true, capture: true, lazyWorker: true, idleSeconds: 0.12, batchTurns: 6, workerIdleMs: 400, retryFailedMs: 100 })
  assert.equal(h.handle.worker.child, null)
  const search = h.ctx.toolDefs.find((d) => d.name === 'memory_search')
  const r = await search.execute({ query: '静音门槛校准' }, {})
  assert.ok(r.text.includes('关键词检索命中 1 条'))
  assert.equal(lifecycle(h, 'spawn').length, 1)
  const pid = h.handle.worker.child.pid
  await ready(h)
  // The tool call armed the idle countdown (400ms). Now capture a turn: its idleSeconds
  // timer expires at ~120ms, i.e. while that countdown is still running.
  captureTurn(h.ctx, 'sess-reuse', 1, '倒计时期间到期的用户', '倒计时期间到期的助手')
  assert.equal(readJsonl(h.logPath).filter((x) => x.method === 'distill').length, 0, 'session not due yet')
  await waitFor(() => readJsonl(h.logPath).filter((x) => x.method === 'distill').length === 1, { label: 'idle-triggered distill served by the warm worker', timeout: 3000 })
  await waitFor(() => h.handle.pending.size === 0, { label: 'idle-triggered batch drained' })
  assert.equal(lifecycle(h, 'spawn').length, 1, 'same worker served the distill, no respawn')
  assert.equal(workerAudit(h).filter((x) => x.event === 'idle_exit').length, 0, 'idle countdown was cancelled by the due timer')
  const res = readJsonl(h.cfg.auditPath).filter((x) => x.kind === 'distill' && x.event === 'result').at(-1)
  assert.equal(res.status, 'done')
  await waitFor(() => lifecycle(h, 'exit').length === 1, { label: 'idle exit after the distill', timeout: 3000 })
  assert.equal(lifecycle(h, 'exit')[0].pid, pid)
})

test('on-demand: tool calls arriving during graceful stopping share one respawn and none is lost', async (t) => {
  const h = makeHarness(t, { inject: false, autoWrite: false, capture: false, lazyWorker: true, workerIdleMs: 100 }, { MOCK_EXIT_DELAY_MS: '200' })
  const search = h.ctx.toolDefs.find((d) => d.name === 'memory_search')
  const forget = h.ctx.toolDefs.find((d) => d.name === 'memory_forget')
  const r1 = await search.execute({ query: '静音门槛校准' }, {})
  assert.ok(r1.text.includes('关键词检索命中 1 条'))
  await ready(h)
  const firstPid = h.handle.worker.child.pid
  await waitFor(() => h.handle.worker.state === 'stopping', { label: 'graceful idle stop in progress', timeout: 2000 })
  assert.equal(h.handle.worker.child.pid, firstPid, 'old process is still closing')
  assert.equal(workerAudit(h).find((x) => x.event === 'idle_exit').pid, firstPid)

  const [s2, f2] = await Promise.all([
    search.execute({ query: '静音门槛校准' }, {}),
    forget.execute({ id: 'mem_mock_1' }, {}),
  ])
  assert.ok(s2.text.includes('关键词检索命中 1 条') || s2.text.includes('向量检索命中'), s2.text)
  assert.equal(f2.text, '已软删除记忆 mem_mock_1（不再参与召回/检索）。')
  const spawns = lifecycle(h, 'spawn')
  assert.equal(spawns.length, 2, 'exactly one respawn for both queued requests')
  assert.notEqual(spawns[1].pid, firstPid)
  const exits = lifecycle(h, 'exit')
  assert.equal(exits.length, 1, 'old worker exited once')
  assert.equal(exits[0].pid, firstPid)
  assert.equal(h.handle.worker.queued.length, 0, 'queue drained')
  const methods = readJsonl(h.logPath).filter((x) => typeof x.method === 'string').map((x) => x.method)
  assert.deepEqual(methods, ['search', 'search', 'forget'], 'both demands were sent to the fresh worker in order')
  const relaunch = workerAudit(h).filter((x) => x.event === 'relaunch')
  assert.equal(relaunch.length, 1)
  assert.equal(relaunch[0].reason, 'demand_during_idle_exit')
  assert.equal(workerAudit(h).filter((x) => x.event === 'restart_scheduled').length, 0, 'relaunch is not a crash restart')

  await ready(h)
  const r3 = await search.execute({ query: 'MEM_HIT 查一下' }, {})
  assert.ok(r3.text.includes('向量检索命中 2 条'))
  assert.equal(lifecycle(h, 'spawn').length, 2, 'the relaunched worker is ready and reused')
  assert.equal(h.handle.worker.child.pid, spawns[1].pid)
  await waitFor(() => lifecycle(h, 'exit').length === 2, { label: 'relaunched worker also idle-exits', timeout: 3000 })
  await waitFor(() => h.handle.worker.child === null && h.handle.worker.state === 'stopped', { label: 'relaunched worker detached', timeout: 2000 })
})

test('on-demand: an in-flight distill is not idle-exited; after timeout the worker exits and the retry timer respawns with the same batch_id', async (t) => {
  const h = makeHarness(t, {
    inject: false, autoWrite: true, capture: true, lazyWorker: true,
    batchTurns: 1, idleSeconds: 0, workerIdleMs: 80,
    retryFailedMs: 400, deferMs: 40, distillTimeoutMs: 400,
  })
  writeFileSync(h.controlPath, 'hang', 'utf8')
  captureTurn(h.ctx, 'sess-od-retry', 1, '超时重试的用户', '超时重试的助手')
  await waitFor(() => readJsonl(h.logPath).filter((r) => r.method === 'distill').length === 1, { label: 'first on-demand distill sent', timeout: 3000 })
  const firstPid = h.handle.worker.child.pid
  assert.equal(h.handle.worker.pending.size, 1, 'distill RPC in flight')
  await sleep(200) // > workerIdleMs(80), well below distillTimeoutMs(400)
  assert.equal(h.handle.worker.child.pid, firstPid, 'in-flight RPC keeps the worker alive')
  assert.equal(lifecycle(h, 'exit').length, 0)
  assert.equal(workerAudit(h).filter((r) => r.event === 'idle_exit').length, 0)
  await waitFor(() => { const r = [...h.handle.pending.values()][0]; return r && r.state === 'failed' && r.attempts === 1 }, { label: 'timeout marked failed', timeout: 3000 })
  const rec = [...h.handle.pending.values()][0]
  assert.equal(rec.last_error.code, 'timeout')
  const firstReq = readJsonl(h.logPath).filter((r) => r.method === 'distill')[0]
  assert.equal(firstReq.params.batch_id, batchIdForIds([rec.id]))
  writeFileSync(h.controlPath, 'ok', 'utf8')

  await waitFor(() => lifecycle(h, 'exit').length === 1, { label: 'idle exit while waiting for retry', timeout: 3000 })
  assert.equal(lifecycle(h, 'exit')[0].pid, firstPid)
  await waitFor(() => h.handle.worker.child === null && h.handle.worker.state === 'stopped', { label: 'worker detached before retry', timeout: 2000 })
  await waitFor(() => h.handle.pending.size === 0, { label: 'retry succeeded after respawn', timeout: 4000 })
  const reqs = readJsonl(h.logPath).filter((r) => r.method === 'distill')
  assert.equal(reqs.length, 2)
  assert.equal(reqs[1].params.batch_id, reqs[0].params.batch_id, 'idempotent batch_id survives idle exit + respawn')
  assert.deepEqual(reqs[1].params.turns, reqs[0].params.turns)
  const spawns = lifecycle(h, 'spawn')
  assert.equal(spawns.length, 2, 'retry timer pulled a fresh worker')
  assert.notEqual(spawns[1].pid, firstPid)
  const distillAudit = readJsonl(h.cfg.auditPath).filter((r) => r.kind === 'distill')
  assert.equal(distillAudit[0].event, 'error')
  assert.equal(distillAudit[0].error.code, 'timeout')
  assert.equal(distillAudit.at(-1).event, 'result')
  assert.equal(distillAudit.at(-1).status, 'done')
  assert.equal(workerAudit(h).filter((r) => r.event === 'restart_scheduled').length, 0)
})

test('idle config: DEFAULTS.workerIdleMs is 60s; profile value overrides; invalid falls back to default', (t) => {
  assert.equal(DEFAULTS.workerIdleMs, 60000)
  const custom = makeHarness(t, { workerIdleMs: 1234 })
  assert.equal(custom.handle.cfg.workerIdleMs, 1234)
  assert.equal(custom.handle.cfg.autoWrite, false, 'harness default untouched')
  const fallback = makeHarness(t, { workerIdleMs: -5 })
  assert.equal(fallback.handle.cfg.workerIdleMs, 60000)
})
