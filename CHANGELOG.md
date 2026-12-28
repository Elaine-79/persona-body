# Changelog

## 0.2.0 - 2026-12-28

### Breaking

- 常驻层从旧版三层重排为六层（重排日 2026-12-25）：白模 → 判据 → 判断层 → 人格 → 行为涂装 → 关系与称呼。旧「三层」口径废弃。
- 配置由旧版仅 `injectCore` 扩为六个层的路径（`corePath` / `criteriaPath` / `judgementPath` / `identityPath` / `coatingPath` / `relationshipPath`）加五个注入开关（`injectCore` / `injectCriteria` / `injectJudgement` / `injectIdentity` / `injectRelationship`）；另有两个不进 prompt 的辅助路径 `pendingPath` / `retiredPath`。
- 涂装没有独立开关，始终读取 `coatingPath` 注入；不存在 `injectCoating`。

### Changed

- 读写边界口径修正：注入侧只读；涂装变更只通过人工确认的 `coating` 工具写入（内部 `writeAll`）。`coating.pending.md` 永不进 prompt，`confirm` 后才进 `coating.md`，退役条留痕不删；禁止自动写涂装。
- `index.js` 同步六层实现：六层各自可关（涂装除外）、新增 `persona_body` 变量、`coating` 工具保留人工确认与上限/退役机制。
- `selfcheck.mjs` 同步为六层自检；公开版夹具改用占位文本，不含私人名字或称呼。
- 公开版默认路径改为通用占位 `./persona/*`，不含本机绝对路径；未配置/文件缺失时按空处理，不抛错。
- `README.md` 按六层当前实现重写：六层表、运行机制、实测依据、配置项、安装与最小配置、生效验证、隐私边界。
- `package.json` 版本升到 `0.2.0`，`description` 更新为六层口径；`name` 保持 `persona-body`、`private: false`、`license: MIT`。
- 更新 `cordis.patch.yml` 为六层默认配置（通用占位路径）。
- 更新 `docs/开发文档.md`、`docs/蓝本.md`、`persona-card.md`，清除旧「三层」「只读不写」「@local/persona-body」与本机路径写法。
- 新增本 `CHANGELOG.md`。
