# dsh-memory 设计说明

本文只描述公开仓库里这一份实现。它是 `persona-body` 的子目录，不依赖、也不包含任何旧记忆管线的数据或迁移脚本。

## 1. 目标与边界

- 让 DSH 会话能跨会话记住长期信息：可查（向量 / 关键词）、可注入（`agent/pre-step`）、可写（人工工具与后台自动提炼，共用一道写闸）、可删（软删除）。
- 一切数据留在本机 SQLite 与本地缓存模型；唯一的外部调用是自动提炼时向配置的 OpenAI 兼容接口发送选中的对话轮次正文。
- 嵌入模型强制离线加载（`HF_HUB_OFFLINE=1` 等），缺失时 worker 报 `model_error`，不会尝试联网下载。
- 不做旧库迁移、不做加密、不做物理删除、不做多用户隔离。

## 2. 组件

```
DSH 宿主（Node）
  index.js ── spawn ──> python worker.py ──> dsh_memory.*（storage / embedder / service / gate / distill）
     │                        │
     ├─ agent/pre-step       ├─ SQLite（memory.db，WAL）
     ├─ session/event        └─ 本地嵌入模型（SentenceTransformer，1024 维）
     ├─ tools: memory_search / memory_save / memory_forget
     └─ 审计 JSONL
```

- `index.js`：合并 `DEFAULTS` 与用户 config；管理 worker 生命周期（按需启动、空闲退出、崩溃重启退避、dispose 清理）；每步召回与注入；折叠轮次写入 pending 并调度提炼；注册三个工具。
- `worker.py`：stdin 逐行读请求，stdout 逐行写响应；日志只去 stderr。嵌入模型在后台线程加载，加载完成后主动发一条 `model_ready` 通知；提炼在独立异步任务里跑，主循环保持响应。
- `dsh_memory/config.py`：所有默认值来自用户主目录与环境变量，不含任何机器专属绝对路径。
- `dsh_memory/storage.py`：建表、事务、向量 BLOB、写日志、提炼批次/条目/租约。
- `dsh_memory/service.py`：业务规则（召回、关键词检索、保存、写闸、删除、提炼入库）。
- `dsh_memory/gate.py`：纯规则与相似度判定，无 IO。
- `dsh_memory/distill.py`：构造提示、取凭据、调接口、解析候选；不直接写库。
- `tools/distill_pending.py`：脱离宿主的批处理入口；默认干跑，`--apply` 才真正提炼写库，与运行时共用 `distill_leases` 批次租约。

## 3. Worker 协议

行分隔 JSON，一条请求一行、一条响应一行；stdout 只有协议帧。

请求：

```json
{"id": 12, "method": "recall", "params": {"query": "…", "top_k": 5, "min_score": 0.55}}
```

响应（成功 / 失败）：

```json
{"id": 12, "ok": true, "result": {...}}
{"id": 12, "ok": false, "error": {"code": "…", "message": "…", "retryable": true}}
```

方法：`status`、`recall`、`search`、`embed`、`save`、`forget`、`gate_save`、`distill`。未知方法或参数校验失败返回 `ok:false`。除 `model_ready` / `model_error` 通知外，不主动写别的无 id 帧。宿主对每个 RPC 设超时与 AbortSignal；超时、进程退出会拒绝该请求并触发有限次重启。空闲（无在途请求且无到期任务）超过 `workerIdleMs` 后关闭进程，下次需求再启动。

## 4. 数据模型（SQLite，WAL，SCHEMA_VERSION=2）

- `memories`：`id`（`mem_` + hash 前缀）、`content`、`kind`（work/life/mixed，可空）、`tags_json`、`mtype`、`principle`、`source_json`、`status`（`active` / `test` / `deleted`）、`content_hash`、`vec`（float32 1024 维 = 4096 字节）、`created_at`、`updated_at`。
- `episodes`：早期留存结构（id/source/session_id/turn/…）；当前运行时只统计展示，不写入。
- `write_log`：追加式审计（`save` / `forget` 等动作、memory_id、seq、时间与详情 JSON）。
- `distill_batches` / `distill_batch_items`：以 `batch_id` 记录一次提炼的状态、尝试次数、结果缓存（幂等重放）与每个候选的去向；`source_json` 进 memories 时带 `via='auto'`、`batch_id`、`session_id`、`turns`、`at`、`model`。
- `distill_leases`：按 batch 的租约（持有者、到期时间），防止宿主 worker 与手工 CLI 同时提炼同一批。
- `legacy_conflicts` / `meta`：兼容与杂项键值。

`status='active'` 参与召回与写闸；`test` 不参与召回（可按参数用于测试）；`deleted` 不参与召回/检索，但行、向量与写日志保留。

## 5. 写闸与提炼

人工保存（`memory_save` → `gate_save`）：

1. 参数与类型校验（content 必填；kind/tags/mtype 受限）。
2. 规则检查：空、长度（裁剪后 `<6` 或 `>2000` 字）、常见寒暄表 → 拒绝。
3. 精确重复：归一化后哈希相同 → `duplicate_exact`，返回已有 id。
4. 近重复：对 active 记忆算余弦；`best ≥ 0.92` → `duplicate_near`，返回最相近 id 与分数。
5. 通过：写入 memories（生成向量、content_hash）并追加 `write_log`。

自动提炼（`distill`）与手工保存共用写闸；候选先被 LLM 以 JSON 输出，解析后逐条执行规则/查重，通过者以 `source.via='auto'` 入库。批内精确重复、近重复、寒暄都会被拒并记入 `rejected`；超过 `max_items` 的候选记 `dropped_over_limit`。同一 `batch_id` 重放直接返回缓存结果；租约被占用时返回 `status:'busy'`。

LLM 调用：POST `llmBaseUrl`，Bearer 凭据，`model`、非流式、`temperature: 0.2`，固定携带 `response_format: {"type":"json_object"}`（不做不带该字段的重试）；响应里的 JSON 允许被代码围栏包住，解析前会剥掉围栏。凭据先取 `DEEPSEEK_API_KEY`，再取 `DSH_CREDENTIALS` 指定的文件，最后 `~/.dsh/.credentials.yaml`；每次调用时解析，不缓存到磁盘、不进错误文本。

## 6. 召回与注入

- 触发：`agent/pre-step` 的 turn 第 1 步，只对真人文本（而非工具结果/思考）查询。
- 查询：worker 就绪时调 `recall`：嵌入 → 与 active 记忆余弦 → `score ≥ minScore` → 按分数取 `topK` → 在 `budgetChars` 内拼正文。
- 未就绪、超时或出错时不注入、不报错给用户；审计记录结果。`memory_search` 工具在向量不可用时才退回 SQLite 关键词检索（中文按片段/词项匹配，返回 `mode=keyword`，分数是关键词分不是余弦）。
- 注入文本以 `<memory-recall>` 开头并注明「仅供参考、不确定是否与当前话题有关」；同一会话已注入过的 id 按 `dedupePerSession` 去重。

## 7. 捕获、待提炼队列与调度

- `session/event` 聚合真人/助手正文；一轮完成后写成 `<pendingDir>/<id>.json`（含 session、turn、user、assistant、状态、尝试次数、下次重试时间、batch_id 等）。
- 触发：同一 session 空闲达到 `idleSeconds`，或累计达到 `batchTurns` 轮；失败的批次按 `retryFailedMs` 退避重试，`busy` 按 `busyRetryMinMs..busyRetryMaxMs` 重试且不计失败。
- `batch_id` 由该批 turn id 集合确定性哈希得到，跨重启稳定。
- 提炼成功（`done`）后删除对应 pending 文件；失败/部分成功写回失败状态与错误码；`busy` 保留原样。
- `autoWrite:false` 时宿主不捕获/不自动提炼；`capture:false` 时不落 pending。

## 8. 宿主生命周期与审计

- 状态：`idle` → `starting` → `ready` → 空闲 `idle_exit` / 崩溃重启（最多 `maxRestarts`，`restartDelaysMs` 退避，连续稳定 `restartResetMs` 后清零计数）→ `dispose` 时杀掉子进程。
- 环境：继承 `process.env`（含凭据环境变量，因此不需要把凭据放命令行），再叠加 `workerEnv`，并强制离线相关变量与 `HF_HOME=cfg.hfHome`。
- 审计写入 `auditPath`（JSONL；写入前若已有文件达到 `auditMaxBytes`，把它改名为 `<auditPath>.1` 再继续写），事件包括 `worker`（`ready` / `model_ready` / `idle_exit` / 错误）、`recall`（注入/未命中/超时）、`distill`（`done` / `failed` / `busy`）等；不写凭据与完整正文（候选内容只在 LLM 请求与入库中出现；错误文本截断到 400 字）。

## 9. 测试与可重复性

- `tests/runtime.test.mjs` + `tests/mock_worker.mjs`：Node 内置测试、假 worker，不依赖 Python/模型，覆盖默认值、配置校验、生命周期、注入/捕获/工具渲染等宿主逻辑。
- `tests/test_gate_distill.py`、`tests/test_distill_idempotency.py`、`tests/test_distill_crossproc_lock.py`：Python `unittest`，使用临时目录、dummy key 和本地 mock HTTP LLM，覆盖规则写闸、向量闸、解析、幂等、租约互斥、错误脱敏。
- `tests/python-integration.mjs`：在 `mkdtemp` 新建空库，经真实工具写入合成记忆，走真实 worker + 本地嵌入模型，再由本地 mock LLM 验证提炼全链路；不读任何现有记忆库。
- 全部测试只写系统临时目录并在结束时删除；仓库不附带真实校准样本或报告。

## 10. 已知边界

- 默认阈值 0.55 来自作者环境中一组正/负例的标定，不是对任意语料都成立的普适常数。语料、语言、模型或嵌入维度变化后需要重新标定（可用自己的样本，但不要把私人样本提交进仓库）。
- 嵌入模型必须在 `hfHome` 中预置；冷启动耗时取决于设备。
- 英文/非中文关键词检索与分词只做基础切分；中文以外的召回质量未专门验证。
- 内存中没有跨进程的写入锁（除提炼租约）；多个宿主同时写同一库时应避免并发写，SQLite 自身仍是最后一道一致性保证。
- 审计与 pending 文件包含会话 id、轮次与正文片段，与 memory.db 同属敏感本地数据；仓库的 `.gitignore` 只防误提交，不防本机泄露。
- DSH 引擎声明范围只说明兼容性约束；实际运行环境与实测结果见仓库根 README。
