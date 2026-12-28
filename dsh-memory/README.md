# dsh-memory · 长期记忆插件

`persona-body` 仓库的子目录，不单独建仓。给 DSH 提供本地长期记忆：向量召回注入、后台对话提炼、`memory_search` / `memory_save` / `memory_forget` 三个工具。数据全部留在本机 SQLite 与本地模型中，除自动提炼调用你配置的 OpenAI 兼容接口外不向外发送。

- 包名：`persona-body-memory`（插件 id 仍是 `dsh-memory`），版本 `0.2.0`，随 `persona-body` 根包一同维护。
- 端口：只读注入为宿主进程内直接读 SQLite；写入走常驻 Python worker（按需启动、空闲退出、崩溃有限次重启）。

## 组成

| 路径 | 作用 |
| --- | --- |
| `index.js` | DSH 宿主侧插件：worker 生命周期、`agent/pre-step` 召回注入、`session/event` 捕获与排队、三个工具注册、运行审计 |
| `worker.py` | Python worker 入口；stdin/stdout 行分隔 JSON 协议，日志只走 stderr |
| `dsh_memory/config.py` | 默认路径、模型、离线环境开关 |
| `dsh_memory/storage.py` | SQLite（WAL）：记忆、写日志、提炼批次与租约 |
| `dsh_memory/embedder.py` | 离线 `SentenceTransformer` 嵌入，懒加载线程 + 就绪事件 |
| `dsh_memory/gate.py` | 写闸规则：长度、寒暄、精确哈希、向量近重复（≥ 0.92） |
| `dsh_memory/service.py` | 业务层：保存/召回/软删除、提炼结果入库、关键词兜底 |
| `dsh_memory/distill.py` | 调 OpenAI 兼容 chat/completions 提炼候选记忆；凭据只在内存里使用 |
| `dsh_memory/worker.py` | 协议循环与异步提炼任务 |
| `tools/distill_pending.py` | 手工批处理待提炼轮次；默认干跑，显式 `--apply` 才写库 |
| `tests/` | 宿主侧（Node + mock worker）、写闸/提炼（Python + mock LLM）、真实 worker 集成测试 |
| `cordis.patch.yml` | DSH bundle 默认配置（不含机器专属路径） |

## 依赖

- DSH：`^0.3.0-rc.4 || ^0.4.0-rc.1`（声明在 `package.json` 的 `engines.dsh`）。
- Node.js 18+（ESM，使用 `node:test`）。仅用内置模块，无 npm 依赖。
- Python 3.10+，需安装 `numpy`、`torch`、`sentence-transformers`（含 `transformers` / `huggingface_hub`）。
- 嵌入模型 `microsoft/harrier-oss-v1-0.6b`（输出 1024 维 float32）。worker 强制离线：`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`，**不会自动下载**，需提前放进 `hfHome` 指向的缓存目录。默认设备 `cuda`；没有可用 GPU 时用 `cpu`（能跑但明显慢）。

## 默认位置（全部可覆盖）

| 项 | 默认值 |
| --- | --- |
| 数据目录 | `~/.dsh/memory`（可用 `DSH_MEMORY_HOME` 整体改） |
| SQLite | `<数据目录>/memory.db` |
| 待提炼队列 | `<数据目录>/pending/` |
| 运行审计 | `<数据目录>/logs/runtime-audit.jsonl` |
| Python | Windows 用 `python`，其他系统用 `python3`（`DSH_MEMORY_PYTHON` 或配置 `pythonPath` 指定虚拟环境解释器） |
| worker 脚本 | `<插件目录>/worker.py` |
| HF 缓存 | `DSH_MEMORY_HF_HOME`，其次已有的 `HF_HOME`，否则 `~/.cache/huggingface` |

## 配置

`index.js` 的 `DEFAULTS` 与 `cordis.patch.yml` 列出全部项。常用项：

| 配置键 | 默认 | 说明 |
| --- | --- | --- |
| `dbPath` / `pendingDir` / `auditPath` | 见上表 | SQLite 文件、待处理轮次目录、JSONL 审计 |
| `pythonPath` / `workerScript` / `cwd` | 见上表 | worker 启动命令；三者可分别覆盖 |
| `hfHome` | 见上表 | 由宿主传给 worker 作为 `HF_HOME` |
| `model` / `device` | `microsoft/harrier-oss-v1-0.6b` / `cuda` | 嵌入模型与设备；无 GPU 改 `cpu` |
| `inject` | `true` | 是否做召回注入 |
| `lazyWorker` | `true` | `inject` 关闭时是否仍延迟在首次需要时启动 worker |
| `topK` / `minScore` / `budgetChars` | 5 / 0.55 / 2000 | 注入条数、余弦阈值、正文字符预算 |
| `recallTimeoutMs` | 1500 | 召回侧 RPC 超时；超时按无命中处理，不阻塞对话 |
| `capture` / `autoWrite` | `true` / `true` | 是否捕获对话轮次、是否允许后台自动提炼 |
| `idleSeconds` / `batchTurns` | 180 / 6 | 空闲多久或攒够多少轮后触发提炼 |
| `llmModel` / `llmBaseUrl` | `deepseek-chat` / `https://api.deepseek.com/chat/completions` | 提炼所用 OpenAI 兼容接口 |
| `llmTimeoutSec` / `distillTimeoutMs` / `maxDistillItems` | 60 / 90000 / 12 | 单次 LLM 超时、整批 RPC 超时、单批最多候选数 |
| `workerIdleMs` | 60000 | 空闲多久后优雅退出 worker（0 = 尽快；下次需要再拉起） |
| `maxRestarts` / `restartDelaysMs` | 5 / `[1000, 2000, 5000, 10000, 30000]` | 崩溃重启上限与退避 |

**凭据不进配置**：`DEEPSEEK_API_KEY` 环境变量，或 `DSH_CREDENTIALS` / `~/.dsh/.credentials.yaml` 里含 `DEEPSEEK_API_KEY` 的文件。只在进程内用于 `Authorization: Bearer`，结果、错误、日志、命令行都不回显。没有凭据时手动保存/检索仍可用，自动提炼会以 `no_credentials` 失败。

## 安装与启用

1. 准备 Python 环境（示例，路径自定）：

   ```powershell
   python -m venv D:\你的路径\memory-venv
   D:\你的路径\memory-venv\Scripts\pip install numpy torch sentence-transformers
   ```

   把模型放进缓存目录（按你的网络环境用 huggingface 工具下载 `microsoft/harrier-oss-v1-0.6b` 到 `hfHome` 对应位置），再把 `pythonPath` 指到该虚拟环境的 `python.exe`。
2. 写最小配置（profile 的 `cordis.patch.yml`；路径按你的实际目录替换）：

   ```yaml
   - insert:
       - id: dsh-memory
         name: 'persona-body-memory'
         config:
           pythonPath: 'D:/你的路径/memory-venv/Scripts/python.exe'
           hfHome: 'D:/你的路径/hf-cache'
           device: 'cuda'
   ```
   其余项省略即用默认值。装法同仓库根插件：把 `persona-body/dsh-memory` 目录经 DSH 插件安装流程（本地目录）登记进 profile，或在 profile `package.json` 的 `dependencies` 写 `"persona-body-memory": "link:D:/你的路径/persona-body/dsh-memory"` 并把 `"persona-body-memory"` 加进 `dsh.profile.bundles`。若 bundle 已自带插入行，不要再写一条 `insert`，只写 `- id: dsh-memory` 覆盖。
3. 重启 DSH 后检查：插件列表有 `dsh-memory`；`<数据目录>/logs/runtime-audit.jsonl` 出现 `model_ready`；直接问它一件之前存过的事能触发 `memory_search`；审计里可见 `recall` 的 `injected` / `no_hit`。

## 工具与行为

- `memory_search({query, top_k?})`：向量优先；向量模型未就绪、召回超时或出错时退回关键词检索。`top_k` 1–20，默认 5。向量检索零命中时直接报「没有相关度 ≥ 阈值的记忆」，不自动再走关键词。
- `memory_save({content, kind?, tags?, mtype?})`：经写闸；拒绝空、过短（<6 字）、过长（>2000 字）、寒暄、精确重复、近重复（余弦 ≥ 0.92）。`source` 由宿主记为手动写入，不接受调用方传入。
- `memory_forget({id})`：**软删除**（`status='deleted'`，保留行、向量与 `write_log`；不再参与召回/检索）。
- 召回：每轮第 1 步对真人原文做向量检索，过滤阈值与预算后以 `<memory-recall>` 包装注入；同一会话去重。
- 捕获与提炼：完整对话轮次落 `<pendingDir>/<id>.json`；空闲或满批时在后台调 LLM 提炼候选，再过同一道写闸入库；`source_json` 记录 `via='auto'`、会话、轮次、批号。SQLite 里的 `distill_leases` 保证同一批次跨进程不会被重复提炼。

## 自检

在 `dsh-memory` 目录执行（三者都只用临时目录，不读写你现有的记忆库）：

```powershell
# 1) 宿主侧：Node 内置测试 + mock worker，不需要 Python
node --test tests/runtime.test.mjs

# 2) Python 侧：写闸/提炼/幂等/跨进程租约，mock LLM，不需要嵌入模型
python -m unittest discover -s tests -p "test_*.py" -v

# 3) 真实 worker 集成：临时新库 + 真实嵌入模型 + 本地 mock LLM（需要已备好的 Python 环境与模型缓存）
$env:DSH_MEMORY_PYTHON = 'D:\你的路径\memory-venv\Scripts\python.exe'
$env:DSH_MEMORY_HF_HOME = 'D:\你的路径\hf-cache'
$env:DSH_MEMORY_TEST_DEVICE = 'cuda'   # 无 GPU 用 cpu
node tests/python-integration.mjs
```

报告脚本不写仓库文件，只在 stdout 打印 PASS/FAIL 与摘要。Windows 下 `python` 若不在 PATH，把 unittest 命令里的 `python` 换成你的解释器路径。

**2026-12-29 在本机实跑（公开子目录副本；Node v24.20.0、Python 3.12.14、GPU/cuda）：**

- `node --test tests/runtime.test.mjs`：**35 项通过，0 失败**（16.7 s，mock worker）。
- `python -m unittest discover -s tests -p "test_*.py"`：**28 项通过**（17.0 s，mock LLM；stderr 里的 `simulated ...` 是测试故意注入的失败路径）。
- `node tests/python-integration.mjs`：**28 项检查全部 PASS**，退出码 0；真实 worker 冷启动到就绪约 19.4 s；临时库从空库开始，写入两条合成记忆，软删除一条；提炼 mock LLM 的 5 个候选中 2 条入库（1 条精确重复、1 条近重复、1 条寒暄被拒），LLM 500 时整批失败且不落库；临时目录随后删除。该脚本只连 127.0.0.1 上的临时 mock LLM，不调用外部 API。

## 隐私与已知边界

- 仓库只带代码、文档和合成夹具；**不含**任何真实记忆库、待提炼对话、审计日志、迁移报告或校准样本。
- 运行期产物（`memory.db`、`pending/`、`audit.jsonl`）含真实记忆正文/对话正文，是本地数据，不是仓库内容；请自行保护该目录与备份。
- `memory.db` 与 `pending/` 是纯本地明文 SQLite/JSON；没有加密。软删除保留物理行，彻底清除需自行处理数据库与备份。
- `minScore=0.55` 是当前实现随附的默认阈值；换模型、换语言或换语料后应重新校准，阈值过松会注入无关记忆。
- 自动提炼需要可访问的 OpenAI 兼容接口与有效凭据；它把选中的对话轮次正文发给该接口，使用前请自行确认边界。
- 嵌入模型必须提前缓存；首次加载（含预热）需要时间，冷启动期间召回会按无命中处理，后续请求待 worker 就绪后再恢复。

## License

MIT，随 `persona-body` 根仓库。
