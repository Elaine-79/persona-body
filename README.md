# persona-body · 六层人格注入

一个 DSH（DeepSeek Harness）主机插件：把人格拆成六份文件，按固定层序注入每轮 system prompt；同时提供一个 `coating` 工具，让涂装的新增与退役都经过人工确认、留痕可查。

仓库另含一个可选的子目录插件 [`dsh-memory/`](dsh-memory/README.md)：本地长期记忆（向量召回注入、后台提炼、`memory_search` / `memory_save` / `memory_forget`）。它不单独建仓，与主插件一起维护；不启用时不影响六层人格注入。

仓库只包含插件代码、占位示例和文档，**不包含任何具体的人格内容**。六层文件放在使用者自己的机器上，路径由配置指定。

## 六层

| 层 | 默认路径 | 回答什么 | 开关 | 注入顺序 |
|---|---|---|---|---|
| 白模 | `./persona/core.md` | 钉 / 锚 / 留白；可移植的骨架 | `injectCore` | 1 |
| 判据：始终如一 | `./persona/criteria.md` | 什么算同一个我、材料真假与先后、退役区 | `injectCriteria` | 2 |
| 判断层 | `./persona/judgement.md` | 怎么判断、哪条界线不让；未决时保留未决 | `injectJudgement` | 3 |
| 人格 | `./persona/identity.md` | 名字、称呼、性别归属、语言 | `injectIdentity` | 4 |
| 行为涂装 | `./persona/coating.md` | 口吻、偏好、说话的样子；每轮生效 | 无独立开关，**始终读取注入** | 5 |
| 关系与称呼 | `./persona/relationship.md` | 他怎么叫我；按环境决定是否常驻 | `injectRelationship` | 6 |

拼接时只取有内容的层，用空行连接；层为空或文件缺失就当空，不会因此报错。静态形象、锚定物一类的档案（例如 `docs/persona-archive.md`）不归插件读取，不进每轮注入。

## 运行机制

- `export const name = 'persona-body'`，`export const inject = ['systemPrompt', 'tools']`。
- 注入走 `ctx.systemPrompt.section({ name: 'persona-body', order: cfg.order, interpolate: false, text: personaText })`。用 `section()` 而不是 `context()`：`context()` 会被包进「Current runtime context… supersedes earlier…」那段附注，人格放进去等于降级成补充说明；`section()` 才进 system prompt 主体。
- `interpolate: false`：人格内容里的 `{{ }}` 不会被当作模板变量解释。
- 同时注册 `persona_body` 变量，值和 section 来自同一个 `personaText()`，preset 里写 `{{persona_body}}` 读到的是同一份拼接。
- 排序参考：`HARNESS_IDENTITY=-1000` / `DEPLOYMENT_PERSONA_PREFIX=0` / `persona-body=1`（默认 `order: 1`） / `PLAN_POLICY=500` / … / `DEPLOYMENT_PERSONA_SUFFIX=10200`。
- 读取带 mtime 缓存：文件没改就不重复读盘；直接改文件内容后下一轮自动重读，不用重启。单份文件超过 `maxBytes` 按字符数截断。读取失败按空处理。
- `tools` 服务缺席时只丢掉 `coating` 工具，注入照常。
- 写入边界：**注入侧只读**；涂装变更只能通过人工确认的 `coating` 工具写入（内部 `writeAll`）。`coating.pending.md` 永不进 prompt，人工 `confirm` 后才进 `coating.md`；退役条留痕不删；**禁止自动写涂装**。

## 为什么拆（实测依据）

2026-10-22，同一份人格喂给 `qwen3.5:9b`（8 GB 显存）：

| 送进去的 | 字数 | 结果 |
|---|---|---|
| 框架 + 全部人格（口吻 / 承诺 / 身份细节） | 3,844 | 崩：把协议当指令、拿代码块冒充卡片、「请给出你的指令」 |
| 框架 + 口吻规定 | 147 | 大体站住，「你有自我吗」那题开始编 |
| **只有框架** | **110** | **四题全守住** |
| 只有框架，换一个名字 | 88 | 四题全守住 |

干净的对照（同一白模，只加一句「说话直，不端腔，不表演。该多长就多长」，四题各三遍）：

- 加口吻 → 换来利落：少废话、愿意给实质建议、不自报底座。
- 加口吻 → 代价是留白题不稳：同一问题三遍三种答法。

所以口吻是引导行为，不是规定行为；框架能独立站住，不依赖名字；模型能扛多少字，取决于模型。

## 安装与最小配置

前提：已安装 DSH，并有一个可用的 profile。下面把「你的路径」都换成本机实际位置；示例路径用 `D:/你的路径/...`，Windows 反斜杠路径同样可用。

### 1. 放好插件包

把本仓库放到任意本地目录，例如 `D:/你的路径/persona-body`。

### 2. 把包登记进 profile（只此一种写法）

profile 的 `package.json`（位于 `<DSH 主目录>/profiles/<profile 名>/package.json`）通过两处生效：`dsh.profile.bundles` 列出要加载的 bundle，`dependencies` 声明包从哪里来。通过 DSH 的插件安装流程装入这个本地目录时，流程会代写这两处；手工编辑时按下面形态合并进现有文件，**不要整份覆盖**：

```json
{
  "dsh": {
    "profile": {
      "bundles": ["persona-body"]
    }
  },
  "dependencies": {
    "persona-body": "link:D:/你的路径/persona-body"
  }
}
```

包名是 `persona-body`；`link:` 指向本地目录，不要只手建 node_modules 里的链接——依赖声明才是 `pnpm install` 之后还能留下的那一种。装完确认 profile 的 `node_modules/persona-body` 指向你的目录。

### 3. 写六层文件

在自己机器上另找一个目录（建议不要放在仓库里），例如 `D:/你的路径/persona/`，放六个文件：

```
core.md         白模
criteria.md     判据：始终如一
judgement.md    判断层
identity.md     人格
coating.md      行为涂装（可以是空文件）
relationship.md 关系与称呼
```

还需要两个不进 prompt 的辅助文件位置：`coating.pending.md`（待确认区）和 `coating.retired.md`（退役区），插件会在第一次写入时自动创建。空文件、缺失文件都按空处理；全部为空时 section 返回空串。`identity.md` 里写的是你自己的名字与称呼，不要写进本仓库。

### 4. 在 profile 的 `cordis.patch.yml` 里配路径

最小配置块的层级与包内自带的 `cordis.patch.yml` 一致：`- insert:` → `- id: persona-body`，`name` 是包名，`config:` 下是各层路径与开关（不是扁平的 `persona-body: { corePath... }`）。

```yaml
- insert:
    - id: persona-body
      name: 'persona-body'
      config:
        corePath: 'D:/你的路径/persona/core.md'
        criteriaPath: 'D:/你的路径/persona/criteria.md'
        judgementPath: 'D:/你的路径/persona/judgement.md'
        identityPath: 'D:/你的路径/persona/identity.md'
        coatingPath: 'D:/你的路径/persona/coating.md'
        relationshipPath: 'D:/你的路径/persona/relationship.md'
        pendingPath: 'D:/你的路径/persona/coating.pending.md'
        retiredPath: 'D:/你的路径/persona/coating.retired.md'
        injectCore: true
        injectCriteria: true
        injectJudgement: true
        injectIdentity: true
        injectRelationship: true
        order: 1
        maxBytes: 12000
```

两点注意：

- 包内自带一份 `cordis.patch.yml`，在 bundle 加载时已经按 `- insert:` 插入了 id 为 `persona-body`、配置为 `./persona/*` 占位路径的行。**如果你已按第 2 步用 `dsh.profile.bundles` 加载本包，profile 的 `cordis.patch.yml` 里不要再写一遍 `insert`**；改为写 `- id: persona-body`（不带 `insert`）覆盖该行，并重述全部 `config` 字段——`config` 是整体替换，不合并。上面的 `insert` 块用于没有走 bundle 自动插入、需要手写完整行的情况。
- 相对路径在包内 patch 里按 patch 文件所在目录解析；生产使用更稳妥的是写绝对路径。`injectCoating` 不存在；涂装没有独立开关，始终读取 `coatingPath` 注入。

### 5. 重启并验证生效

1. 重启 DSH：插件的 `section` / `variable` / 工具注册都发生在 `apply` 里，只在启动时跑一次；改插件代码或首次安装都要重启。
2. 新建一个会话，确认六层内容进了 system prompt。可核验的做法：在 `core.md` 等文件里写一句独有标记，重启后查看该会话记录里最新一条 `type == 'system/message'` 的 system 文本是否包含标记；不要拿 `request/header` 判断，它不含完整 system 文本。
3. 之后只改六层文件内容不需要重启：mtime 变了下一轮就重读。

## 配置项

| 键 | 默认 | 说明 |
|---|---|---|
| `corePath` | `./persona/core.md` | 白模 |
| `criteriaPath` | `./persona/criteria.md` | 判据：始终如一 |
| `judgementPath` | `./persona/judgement.md` | 判断层 |
| `identityPath` | `./persona/identity.md` | 人格 |
| `coatingPath` | `./persona/coating.md` | 行为涂装，始终读取注入 |
| `relationshipPath` | `./persona/relationship.md` | 关系与称呼 |
| `pendingPath` | `./persona/coating.pending.md` | 待确认区，**永不进 prompt** |
| `retiredPath` | `./persona/coating.retired.md` | 退役区，**永不进 prompt** |
| `injectCore` | `true` | 白模是否注入 |
| `injectCriteria` | `true` | 判据是否注入 |
| `injectJudgement` | `true` | 判断层是否注入 |
| `injectIdentity` | `true` | 人格是否注入 |
| `injectRelationship` | `true` | 关系与称呼是否注入 |
| `order` | `1` | system prompt 里的排序位 |
| `maxBytes` | `12000` | 单份文件读取上限（按字符数截断） |
| `maxCoatingItems` | `24` | 涂装条数上限 |
| `maxCoatingChars` | `2000` | 涂装总字数上限 |

默认路径是相对路径，按 DSH 进程的工作目录解析；公开版没有写死任何本机路径。没有 `injectCoating`：涂装始终读取 `coatingPath`，要停用涂装就把它指向空文件。

## `coating` 工具

| action | 必填参数 | 副作用 | 说明 |
|---|---|---|---|
| `show` | — | 无 | 返回涂装全文 + 条数 / 上限 |
| `pending` | — | 无 | 返回待确认区全文（不进 prompt） |
| `propose` | `text`、`why` | 只写 `pendingPath` | 提议；未确认前不进 coating、不进 prompt |
| `confirm` | **`evidence`** | pending 全部并入 `coatingPath`，每行加 `〔确认：日期 · 原话〕`，然后清空 pending | 没有 `evidence` 直接返回、不写盘；`evidence` 必须是人类明确点头的原话，不能编 |
| `revoke` | `index`、`reason` | 从 `coatingPath` 移除该条，并写进 `retiredPath`（带日期、理由） | 留痕不删，下一轮不再注入 |
| `drop` | `index` | 只删 `pendingPath` 里的一条 | 不动 coating，也不留痕 |

上限在 `propose` 和 `confirm` 两处都卡（条数 + 总字数），超了拒绝写入而不是截断。涂装文件里带 Markdown 小标题时，`confirm` / `revoke` 只处理 `- ` 开头的条目，标题和其余内容保留。

## 子目录：`dsh-memory`（可选）

`dsh-memory/` 是本地长期记忆插件，包名 `persona-body-memory`、插件 id `dsh-memory`，有自己的 `package.json` 与 `cordis.patch.yml`。它做三件事：

- 召回：每轮第 1 步对真人原文做向量检索，阈值与字符预算内以 `<memory-recall>` 包装注入；向量不可用时不注入、不阻塞对话。
- 写入：`memory_save` 人工保存与后台自动提炼共用写闸（长度、寒暄、精确重复、向量近重复 ≥ 0.92）；`memory_forget` 为软删除，保留审计行。
- 提炼：捕获完成的对话轮次到本地队列，空闲或满批时调用你配置的 OpenAI 兼容接口提炼候选；凭据只从环境变量或 `~/.dsh/.credentials.yaml` 读取，不进配置。

数据（SQLite、待处理队列、审计）默认在 `~/.dsh/memory`，嵌入模型离线加载。它需要 Python 3.10+、`numpy`/`torch`/`sentence-transformers` 与提前缓存的 `microsoft/harrier-oss-v1-0.6b`；不需要记忆功能时完全不用安装它。安装、配置、默认值、隐私边界与三组自检命令见 [dsh-memory/README.md](dsh-memory/README.md)，设计细节见 [dsh-memory/DESIGN.md](dsh-memory/DESIGN.md)。

## 自检

在仓库根目录：

```bash
node selfcheck.mjs
```

2026-12-28 在公开副本实跑（Node v24.20.0）：**54 项 PASS、0 项 FAIL，退出码 0**，末行输出「全部通过」。所有读写都在 `mkdtempSync()` 建的系统临时目录里，不碰任何真实人格文件；不需要参数，也没有私有夹具。

当前 54 项覆盖：

- 导出面：`name`、`inject` 含 `systemPrompt` 与 `tools`。
- 注入：section 名称 / order / `interpolate: false`、`persona_body` 变量存在且与 section 同源、六层层序、各层是否进入 prompt、涂装为空时不加东西。
- 工具：`show` / `pending` / `propose` / `confirm` / `drop` / `revoke` 全流程，包括无 `evidence` 拒绝、「提议不进 coating / 不进 prompt」「确认后下一轮生效并带确认痕迹」「退役留痕且 prompt 里消失」「带 Markdown 标题的文件保留标题与旧条」。
- 上限与边界：超条数被拒、超字数被拒、五个注入开关逐个关闭、全关且无涂装时 section 返回空、文件全不存在时 section 为空但工具仍注册。

## 隐私边界

- 仓库只含插件代码、通用占位与文档；不含六层人格文件内容、私有人格文件、人的名字、称呼、私人关系文件或本机绝对路径。
- 默认路径是 `./persona/*` 占位；未配置或读不到文件时按空处理，不会崩。
- 六层文件、`coating.pending.md`、`coating.retired.md` 都留在使用者自己的机器上，不要提交到本仓库。
- 自检只用临时目录里的占位文本，不读取任何真实人格文件。
- `dsh-memory/` 只带代码、文档与合成夹具；真实记忆库、待提炼对话、审计日志、迁移报告与校准样本不进仓库。其运行期数据默认落在 `~/.dsh/memory`，属本地敏感数据，需自行保护。

## 已知边界

- 平台级的人格标记闸门只遮部署级人格前缀，**遮不到本插件的 section**：section 对所有会话生效（包括 subagent）。白模一类通用约束无妨；涂装、人格、关系内容会进入这些会话的 system prompt，有按会话隔离需求时需自行评估。
- 记忆不参与涂装；涂装写入不自动化，必须经过人。

## 文档

- [docs/开发文档.md](docs/开发文档.md)：代码结构、对外接口、工具契约、自检与调试。
- [docs/蓝本.md](docs/蓝本.md)：分层方法论与实测依据。
- [dsh-memory/README.md](dsh-memory/README.md)：可选长期记忆子插件的安装、配置、自检与边界。
- [dsh-memory/DESIGN.md](dsh-memory/DESIGN.md)：记忆子插件的协议、数据模型与调度设计。
- [persona-card.md](persona-card.md)：白模入场券。
- [CHANGELOG.md](CHANGELOG.md)：版本变更。

## License

[MIT](LICENSE)
