#!/usr/bin/env python3
"""一次性把 pending 队列里的对话轮次经 dsh_memory 的 distill 逻辑提炼进记忆库。

默认干跑：只读 pending 目录并打印计划，不调 LLM、不写库、不改 pending、不写审计。
显式 --apply 才真正执行。

语义对齐 index.js 的后台提炼（DEFAULTS.batchTurns=6、maxDistillItems=12 等）：
- 每次只取一个 session 的一批，最多 batchTurns 条；
- 该 session 里 state=failed 且 next_retry_at 已到期的记录优先，否则取 state=pending，
  按 turn、completed_at 排序；失败的到期批次不与 pending 混批；
- 与插件不同：一次性 CLI 把 pending 视为立即到期，不等待 idleSeconds=180s；
  并以启动时刻为 next_retry_at 的到期判断基准；
- status=="done" 才删除这批 pending 文件；failed/partial/异常写回 state=failed、
  attempts+1、batch_id、last_error、failed_at、next_retry_at（规则同 index.js）；
- status=="busy"（同一 batch_id 正由另一进程持租约提炼，例如 worker）：打印提示并跳过该批，
  pending 原样保留、不计失败、不写 last_error；稍后重跑会命中持有者的 done 缓存或接管过期租约；
- 审计写入 runtime-audit.jsonl，kind="distill"、event="result"|"error"|"busy"，字段同 index.js。

与运行中插件并存：互斥靠 memory.db 的 distill_leases 批次租约（见 dsh_memory/storage.py），
不是靠进程外约定；租约由持有者续租，硬崩后过期即可被接管。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from dsh_memory.config import (  # noqa: E402
    DEFAULT_DB,
    DEFAULT_DEVICE,
    DEFAULT_HF_HOME,
    DEFAULT_AUDIT_PATH,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MAX_ITEMS,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_TIMEOUT,
    DEFAULT_MODEL,
    DEFAULT_PENDING_DIR,
    configure_offline_env,
)
from dsh_memory.distill import build_messages, credential_available  # noqa: E402
from dsh_memory.embedder import EmbeddingService  # noqa: E402
from dsh_memory.errors import ServiceError  # noqa: E402
from dsh_memory.service import MemoryService  # noqa: E402
from dsh_memory.storage import Store  # noqa: E402

# 与 index.js DEFAULTS 对齐（批大小、重试与审计上限）
DEFAULT_BATCH_TURNS = 6
DEFAULT_RETRY_FAILED_MS = 300_000
DEFAULT_DEFER_MS = 10_000
DEFAULT_AUDIT_MAX_BYTES = 8 * 1024 * 1024
MODEL_READY_TIMEOUT_SEC = 120.0
PLAN_PREVIEW_BATCHES = 10


def js_now_iso() -> str:
    """同 JS new Date().toISOString()：UTC、毫秒、Z 结尾。"""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def js_now_ms() -> int:
    """同 JS Date.now()。"""
    return int(time.time() * 1000)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def batch_id_for_ids(ids: list[str]) -> str:
    """同 index.js batchIdForIds()：'bat_' + sha256(JSON.stringify(sorted(ids))).slice(0,32)。"""
    canonical = json.dumps(sorted(str(i) for i in ids), ensure_ascii=False, separators=(",", ":"))
    return "bat_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def max_output_tokens(max_items: int) -> int:
    """同 service.distill 里传给 chat_completion 的 max_tokens 上限公式。"""
    return min(4000, max(800, max_items * 220))


def audit_path_append(
    audit_path: Path,
    record: dict,
    *,
    max_bytes: int = DEFAULT_AUDIT_MAX_BYTES,
) -> None:
    """同 index.js audit()：JSONL，先按上限轮转，再追加 {"at": ISO, ...record}。"""
    try:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if max_bytes > 0 and audit_path.stat().st_size >= max_bytes:
                os.replace(audit_path, str(audit_path) + ".1")
        except FileNotFoundError:
            pass
        line = json.dumps(
            {"at": js_now_iso(), **record},
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        with audit_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")
    except Exception as exc:  # 审计失败不能打断主流程
        print(f"警告：写审计失败（主流程继续）：{type(exc).__name__}: {exc}", file=sys.stderr)


def write_pending(pending_dir: Path, record: dict) -> None:
    """同 index.js writePending()：先写 <id>.json.tmp 再 rename 覆盖。"""
    pending_dir.mkdir(parents=True, exist_ok=True)
    path = pending_dir / f"{record['id']}.json"
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, indent=1, allow_nan=False))
    os.replace(tmp, path)


def load_pending(
    pending_dir: Path,
    *,
    persist: bool,
    audit_fn: Callable[[dict], None] | None = None,
    session_filter: str | None = None,
) -> tuple[dict[str, dict], list[str], dict]:
    """读 pendingDir/*.json，校验与归一化规则同 index.js loadPending()。

    persist=True 时执行 loadPending 的两处写盘：坏文件改名 .corrupt、非重试失败的
    failed 记录复活为 pending；persist=False（干跑）只在内存里模拟同样的归一化。
    指定 session_filter 时只对该会话做复活/写盘，坏文件也不改名，避免越过 --session 改动别的会话。
    返回 (records, corrupt 描述列表, stats)；records 保持按文件名排序的插入顺序。
    """
    records: dict[str, dict] = {}
    corrupt: list[str] = []
    stats = {
        "files": 0,
        "valid": 0,
        "corrupt": 0,
        "revived": 0,
        "renamed_corrupt": 0,
        "normalized_state": 0,
    }
    try:
        names = sorted(os.listdir(pending_dir))
    except FileNotFoundError:
        return records, corrupt, stats
    except OSError as exc:
        print(f"警告：无法读取 pending 目录 {pending_dir}: {exc}", file=sys.stderr)
        return records, corrupt, stats

    for fname in names:
        if not fname.endswith(".json"):
            continue
        stats["files"] += 1
        path = pending_dir / fname
        try:
            with path.open("r", encoding="utf-8") as fh:
                rec = json.load(fh)
            if not isinstance(rec, dict):
                raise ValueError("invalid pending record shape")
            schema = rec.get("schema")
            if isinstance(schema, bool) or schema != 1:
                raise ValueError("invalid pending record shape")
            if (
                not isinstance(rec.get("id"), str)
                or not isinstance(rec.get("session_id"), str)
                or not _is_number(rec.get("turn"))
                or not isinstance(rec.get("user_text"), str)
                or not isinstance(rec.get("assistant_text"), str)
            ):
                raise ValueError("invalid pending record shape")
        except Exception as exc:
            stats["corrupt"] += 1
            msg = str(exc)[:400] or type(exc).__name__
            corrupt.append(f"{fname}: {msg}")
            # --session 只处理指定会话：不碰无法判断归属的坏文件（留给全量运行）
            if persist and session_filter is None:
                if audit_fn is not None:
                    audit_fn(
                        {
                            "kind": "ingest",
                            "event": "corrupt_pending",
                            "file": fname,
                            "message": msg,
                        }
                    )
                try:
                    os.replace(path, str(path) + ".corrupt")
                    stats["renamed_corrupt"] += 1
                except OSError:
                    pass
            continue

        stats["valid"] += 1
        # 同 JS：id 以文件名为准
        rec["id"] = fname[:-5]
        if rec.get("state") not in ("pending", "failed"):
            rec["state"] = "pending"
            stats["normalized_state"] += 1
        # 同 JS loadPending：非重试失败（next_retry_at 为 null/缺失）在新进程启动时复活一次
        if rec.get("state") == "failed" and rec.get("next_retry_at") is None:
            if session_filter is not None and rec["session_id"] != session_filter:
                records[rec["id"]] = rec
                continue
            rec["state"] = "pending"
            stats["revived"] += 1
            if persist:
                try:
                    write_pending(pending_dir, rec)
                except OSError:
                    pass  # 同 JS：写回失败也保留在内存 pending 中
                if audit_fn is not None:
                    audit_fn(
                        {
                            "kind": "ingest",
                            "event": "revived_failed",
                            "id": rec["id"],
                            "sessionId": rec["session_id"],
                        }
                    )
        records[rec["id"]] = rec
    return records, corrupt, stats


def select_next_batch(
    records: dict[str, dict],
    *,
    now_ms: int,
    batch_turns: int,
    session_id: str | None = None,
    exclude_ids: set[str] | None = None,
) -> tuple[str, list[dict]] | None:
    """按 index.js rescheduleAll/dueDecision 的会话顺序选下一批。

    会话顺序 = pending Map 的插入顺序（这里按文件名排序读入）。
    每个会话内：先取 failed 且 next_retry_at<=now 的（按 next_retry_at 排，最多 batchTurns）；
    否则取 pending（按 turn、completed_at 排，最多 batchTurns）。CLI 为一次性排空，
    不足 batchTurns 的 pending 也直接到期，不再检查 idleSeconds。
    exclude_ids：本次运行里已遇 busy 跳过的记录（pending 保留，但不再重复选它）。
    """
    session_order: list[str] = []
    seen: set[str] = set()
    for rec in records.values():
        sid = rec["session_id"]
        if session_id is not None and sid != session_id:
            continue
        if sid not in seen:
            seen.add(sid)
            session_order.append(sid)

    for sid in session_order:
        recs = [
            r
            for r in records.values()
            if r["session_id"] == sid
            and (exclude_ids is None or r["id"] not in exclude_ids)
        ]
        failed_due = [
            r
            for r in recs
            if r.get("state") == "failed"
            and _is_number(r.get("next_retry_at"))
            and r["next_retry_at"] <= now_ms
        ]
        if failed_due:
            failed_due.sort(key=lambda r: r["next_retry_at"])
            return sid, failed_due[:batch_turns]
        fresh = [r for r in recs if r.get("state") == "pending"]
        if fresh:
            fresh.sort(key=lambda r: (r["turn"], str(r.get("completed_at") or "")))
            return sid, fresh[:batch_turns]
    return None


def build_plan(
    records: dict[str, dict],
    *,
    batch_turns: int,
    max_items: int,
    limit: int | None = None,
    session_id: str | None = None,
    now_ms: int | None = None,
) -> list[dict]:
    """干跑/执行前预览用：在副本上按与执行相同的选批规则排出批次（按成功清出模拟）。"""
    sim = copy.deepcopy(records)
    plan: list[dict] = []
    at_ms = js_now_ms() if now_ms is None else now_ms
    while limit is None or len(plan) < limit:
        picked = select_next_batch(
            sim,
            now_ms=at_ms,
            batch_turns=batch_turns,
            session_id=session_id,
        )
        if picked is None:
            break
        sid, batch = picked
        turns = [
            {
                "session_id": r["session_id"],
                "turn": r["turn"],
                "user": r["user_text"],
                "assistant": r["assistant_text"],
            }
            for r in batch
        ]
        messages = build_messages(turns, max_items)
        prompt_chars = sum(len(str(m.get("content") or "")) for m in messages)
        plan.append(
            {
                "session_id": sid,
                "ids": [r["id"] for r in batch],
                "turns": [r["turn"] for r in batch],
                "records": len(batch),
                "from_failed": all(r.get("state") == "failed" for r in batch),
                "prompt_chars": prompt_chars,
                "transcript_chars": sum(
                    len(r["user_text"]) + len(r["assistant_text"]) for r in batch
                ),
            }
        )
        for r in batch:
            sim.pop(r["id"], None)
    return plan


def mark_failed(
    records: dict[str, dict],
    ids: list[str],
    batch_id: str,
    error: dict,
    delay_ms: int,
    *,
    pending_dir: Path,
    audit_fn: Callable[[dict], None],
) -> None:
    """同 index.js markFailed()：原地改记录并逐条写回 pending JSON。"""
    now_ms = js_now_ms()
    retryable = error.get("retryable") is not False
    for rid in ids:
        rec = records.get(rid)
        if rec is None:
            continue
        rec["state"] = "failed"
        prev_attempts = rec.get("attempts")
        rec["attempts"] = (
            prev_attempts if _is_number(prev_attempts) else 0
        ) + 1
        rec["batch_id"] = batch_id
        rec["last_error"] = {
            "code": error.get("code") or "distill_failed",
            "message": str(error.get("message") or "")[:400],
            "retryable": retryable,
        }
        rec["failed_at"] = js_now_iso()
        rec["next_retry_at"] = now_ms + delay_ms if retryable else None
        try:
            write_pending(pending_dir, rec)
        except OSError as exc:
            audit_fn(
                {
                    "kind": "ingest",
                    "event": "persist_failed",
                    "id": rid,
                    "message": str(exc)[:400],
                }
            )


def remove_records(records: dict[str, dict], ids: list[str], pending_dir: Path) -> None:
    """同 index.js removeRecord()：从内存表移除并 unlink 对应 pending 文件。"""
    for rid in ids:
        records.pop(rid, None)
        try:
            (pending_dir / f"{rid}.json").unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            print(f"警告：删除 pending 文件失败 {rid}.json（重放会由写闸去重）：{exc}", file=sys.stderr)


def print_plan(
    plan: list[dict],
    records: dict[str, dict],
    stats: dict,
    corrupt: list[str],
    args: argparse.Namespace,
    *,
    dry_run: bool,
) -> None:
    sessions = {p["session_id"] for p in plan}
    total_records = sum(p["records"] for p in plan)
    calls = len(plan)
    prompt_chars = sum(p["prompt_chars"] for p in plan)
    transcript_chars = sum(p["transcript_chars"] for p in plan)
    per_call_cap = max_output_tokens(args.max_items)
    output_cap = per_call_cap * calls
    planned_ids = {rid for p in plan for rid in p["ids"]}
    left = [
        r
        for r in records.values()
        if (args.session is None or r["session_id"] == args.session)
        and r["id"] not in planned_ids
    ]

    print(f"模式: {'干跑（只读；不调用 LLM、不写库、不改 pending、不写审计）' if dry_run else '执行（--apply）'}", flush=True)
    print(
        f"pending 目录: {args.pending_dir}（扫描 {stats['files']} 个 .json，有效 {stats['valid']}，损坏 {stats['corrupt']}）"
    )
    print(f"筛选: {'session=' + args.session if args.session else '全部会话'}")
    print(
        "配置: "
        f"batchTurns={args.batch_turns} maxDistillItems={args.max_items} "
        f"llmModel={args.llm_model} llmTimeoutSec={args.llm_timeout:g} "
        f"retryFailedMs={args.retry_failed_ms} deferMs={args.defer_ms}"
    )
    print(
        f"将处理: {len(sessions)} 个会话 / {calls} 批 / {total_records} 条；"
        f"预计 LLM 调用 {calls} 次"
    )
    print(
        f"提示词字符合计: {prompt_chars}（对话正文 {transcript_chars}）；"
        f"每次 max_tokens 上限 {per_call_cap}，输出上限合计 {output_cap} tokens"
    )
    if stats["revived"]:
        where = "已写回 pending 并审计 revived_failed" if not dry_run else "--apply 时写回并审计 revived_failed"
        print(f"说明: 非重试失败的 failed 记录 {stats['revived']} 条按 loadPending 语义复活为 pending（{where}）")
    if stats["normalized_state"]:
        print(f"说明: state 非 pending/failed 的记录 {stats['normalized_state']} 条按 loadPending 语义视为 pending")
    if corrupt:
        for line in corrupt[:5]:
            print(f"损坏 pending: {line}" + ("（--apply 时改名 .corrupt 并审计）" if dry_run else ""))
        if len(corrupt) > 5:
            print(f"... 其余 {len(corrupt) - 5} 个损坏文件略")
    if left:
        counts: dict[str, int] = {}
        for r in left:
            key = str(r.get("state"))
            counts[key] = counts.get(key, 0) + 1
        detail = "，".join(f"{k}={v}" for k, v in sorted(counts.items()))
        tail = "；含 --limit 截断后留待下次的批次" if args.limit is not None else ""
        print(f"未纳入本次计划: {len(left)} 条（{detail}）{tail}")
    if plan:
        print(f"批次预览（最多前 {PLAN_PREVIEW_BATCHES} 批）:")
        for idx, p in enumerate(plan[:PLAN_PREVIEW_BATCHES], 1):
            flag = " [failed 到期]" if p["from_failed"] else ""
            print(
                f"  #{idx} {p['session_id']} turns={p['turns']} "
                f"records={p['records']} prompt_chars={p['prompt_chars']}{flag}"
            )
        if calls > PLAN_PREVIEW_BATCHES:
            print(f"  ... 其余 {calls - PLAN_PREVIEW_BATCHES} 批略")
    else:
        print("没有到期可处理的批次。")
    if dry_run:
        print("干跑结束：未调用 LLM、未写 memory.db、未改 pending、未写审计。真正执行请加 --apply（可配 --limit N 先试一小批）。", flush=True)


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("必须是整数") from None
    if number < 1:
        raise argparse.ArgumentTypeError("必须 >= 1")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="一次性把 memory/pending 的轮次经 dsh_memory 的 distill 提炼进 memory.db（默认干跑）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "说明：\n"
            "  - 分批与失败语义对齐 index.js 的后台提炼：按 session 分批，每批最多 batchTurns 条，\n"
            "    failed 到期优先，done 才删除 pending 文件，failed/partial/异常写回 failed 状态与 last_error。\n"
            "  - 一次性排空把 pending 视为立即到期，不等待 idleSeconds=180s；next_retry_at 以启动时刻判断。\n"
            "  - --limit 限制的是批数，不是条数；每批最多 batchTurns 条。\n"
            "  - 可与 autoWrite:true 的运行中插件并存：同一 batch_id 由 memory.db 的 distill_leases 租约互斥；\n"
            "    遇 busy（另一进程正在提炼该批）只打印提示并跳过，pending 保留、不计失败、不写 last_error。\n"
            "  - 退出码：0=干跑或没有失败批次（全部成功，或仅遇 busy 跳过）；1=有批次失败；2=预检未通过（缺凭据/模型未就绪等）。"
        ),
    )
    parser.add_argument("--apply", action="store_true", help="真正调用 LLM、写 memory.db、更新 pending 与审计（默认不执行）")
    parser.add_argument("--dry-run", action="store_true", help="只读打印计划（默认行为）")
    parser.add_argument("--limit", type=_positive_int, default=None, metavar="N", help="最多处理 N 批（不是 N 条）")
    parser.add_argument("--session", default=None, metavar="ID", help="只处理该 session_id（精确匹配）")
    parser.add_argument("--pending-dir", default=str(DEFAULT_PENDING_DIR), help="pending JSON 目录")
    parser.add_argument("--audit-path", default=str(DEFAULT_AUDIT_PATH), help="运行期审计 JSONL 路径")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="memory.db 路径")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="本地嵌入模型")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="torch device（同 worker）")
    parser.add_argument("--hf-home", default=str(DEFAULT_HF_HOME), help="本地 HF 缓存目录")
    parser.add_argument("--batch-turns", type=int, default=DEFAULT_BATCH_TURNS, help="每批最多轮数（index.js DEFAULTS.batchTurns=6）")
    parser.add_argument("--max-items", type=int, default=DEFAULT_LLM_MAX_ITEMS, help="每次提炼最多输出条数（index.js DEFAULTS.maxDistillItems=12）")
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL, help="提炼模型")
    parser.add_argument("--llm-base-url", default=DEFAULT_LLM_BASE_URL, help="chat/completions 地址")
    parser.add_argument("--llm-timeout", type=float, default=DEFAULT_LLM_TIMEOUT, help="单次 LLM HTTP 超时（秒，默认 60）")
    parser.add_argument("--retry-failed-ms", type=int, default=DEFAULT_RETRY_FAILED_MS, help="可重试失败的下次重试延迟（毫秒，默认 300000）")
    parser.add_argument("--defer-ms", type=int, default=DEFAULT_DEFER_MS, help="model_loading 等场景的延迟（毫秒，默认 10000）")
    return parser


def run_apply(
    args: argparse.Namespace,
    records: dict[str, dict],
    plan: list[dict],
    *,
    audit_fn: Callable[[dict], None],
    run_started_ms: int,
) -> int:
    """顺序执行 plan 中的批次；直接调用 MemoryService.distill（不经 worker/HTTP 协议）。"""
    pending_dir = Path(args.pending_dir)
    store: Store | None = None
    try:
        configure_offline_env(args.hf_home)
        try:
            store = Store(Path(args.db))
            embedder = EmbeddingService(args.model, device=args.device, hf_home=args.hf_home)
            embedder.wait_ready(timeout=MODEL_READY_TIMEOUT_SEC)
            service = MemoryService(
                store,
                embedder,
                {
                    "model": args.llm_model,
                    "base_url": args.llm_base_url,
                    "timeout": args.llm_timeout,
                    "max_items": args.max_items,
                },
            )
        except ServiceError as exc:
            print(f"预检未通过：嵌入模型未就绪（{exc.code}: {exc.message}）；未开始处理批次。", flush=True)
            return 2
        except Exception as exc:
            print(
                f"预检未通过：模型/记忆库初始化失败（{type(exc).__name__}: {str(exc)[:200]}）；未开始处理批次。",
                flush=True,
            )
            return 2

        print("预检通过：凭据可用、嵌入模型就绪、记忆库已打开。开始处理。", flush=True)
        run_t0 = time.perf_counter()
        done_batches = 0
        failed_batches = 0
        busy_batches = 0
        busy_records = 0
        skipped_ids: set[str] = set()
        removed_records = 0
        failed_records = 0
        saved_total = 0
        rejected_total = 0
        usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        for attempt in range(len(plan)):
            picked = select_next_batch(
                records,
                now_ms=run_started_ms,
                batch_turns=args.batch_turns,
                session_id=args.session,
                exclude_ids=skipped_ids,
            )
            if picked is None:
                break
            sid, batch = picked
            ids = [r["id"] for r in batch]
            turns = [
                {
                    "session_id": r["session_id"],
                    "turn": r["turn"],
                    "user": r["user_text"],
                    "assistant": r["assistant_text"],
                }
                for r in batch
            ]
            batch_id = batch_id_for_ids(ids)
            t0 = time.perf_counter()
            try:
                result = service.distill(
                    turns=turns,
                    batch_id=batch_id,
                    model=args.llm_model,
                    base_url=args.llm_base_url,
                    timeout=args.llm_timeout,
                    max_items=args.max_items,
                )
            except ServiceError as exc:
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                code = exc.code if isinstance(exc.code, str) and exc.code else "error"
                error = {
                    "code": code,
                    "message": str(exc.message or "")[:400],
                    "retryable": bool(exc.retryable),
                }
                audit_fn(
                    {
                        "kind": "distill",
                        "event": "error",
                        "batchId": batch_id,
                        "sessionId": sid,
                        "ids": ids,
                        "error": error,
                        "elapsedMs": elapsed_ms,
                    }
                )
                if code in ("worker_unavailable", "worker_exited", "timeout", "worker_io"):
                    delay_ms = min(args.retry_failed_ms, max(args.defer_ms, 15000))
                elif code == "model_loading":
                    delay_ms = args.defer_ms
                else:
                    delay_ms = args.retry_failed_ms
                mark_failed(
                    records, ids, batch_id, error, delay_ms,
                    pending_dir=pending_dir, audit_fn=audit_fn,
                )
                failed_batches += 1
                failed_records += len(ids)
                print(
                    f"[{attempt + 1}/{len(plan)}] {sid} turns={[r['turn'] for r in batch]} "
                    f"{len(ids)} 条 -> 请求异常 error={code} retryable={error['retryable']} {elapsed_ms} ms",
                    flush=True,
                )
                continue
            except Exception as exc:
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                # 同 worker._handle_line / AsyncDistiller：未预期异常映射为 internal_error(retryable=False)
                error = {
                    "code": "internal_error",
                    "message": f"internal worker error: {type(exc).__name__}",
                    "retryable": False,
                }
                audit_fn(
                    {
                        "kind": "distill",
                        "event": "error",
                        "batchId": batch_id,
                        "sessionId": sid,
                        "ids": ids,
                        "error": error,
                        "elapsedMs": elapsed_ms,
                    }
                )
                mark_failed(
                    records, ids, batch_id, error, args.retry_failed_ms,
                    pending_dir=pending_dir, audit_fn=audit_fn,
                )
                failed_batches += 1
                failed_records += len(ids)
                print(
                    f"[{attempt + 1}/{len(plan)}] {sid} turns={[r['turn'] for r in batch]} "
                    f"{len(ids)} 条 -> 请求异常 error=internal_error retryable=False {elapsed_ms} ms",
                    flush=True,
                )
                continue

            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            if not isinstance(result, dict):
                result = {"status": "failed", "error": None}
            status = result.get("status") if isinstance(result.get("status"), str) else "failed"
            if status == "busy":
                # 同一 batch_id 正由另一进程持租约提炼：不写库、不算失败、不动 pending 文件，
                # 本次运行不再重复选这批（记入 skipped_ids），退出码不因 busy 变为失败。
                retry_after = result.get("retry_after_ms")
                if isinstance(retry_after, bool) or not isinstance(retry_after, int):
                    retry_after = None
                busy_batches += 1
                busy_records += len(ids)
                skipped_ids.update(ids)
                audit_fn(
                    {
                        "kind": "distill",
                        "event": "busy",
                        "batchId": batch_id,
                        "sessionId": sid,
                        "ids": ids,
                        "status": "busy",
                        "retryAfterMs": retry_after,
                        "elapsedMs": elapsed_ms,
                    }
                )
                print(
                    f"[{attempt + 1}/{len(plan)}] {sid} turns={[r['turn'] for r in batch]} {len(ids)} 条 -> busy："
                    f"被另一个进程持有（该批次正在提炼），跳过；pending 保留、不计失败；"
                    f"retryAfterMs={retry_after} {elapsed_ms} ms",
                    flush=True,
                )
                continue
            raw_saved = result.get("saved")
            saved_list = raw_saved if isinstance(raw_saved, list) else []
            raw_rejected = result.get("rejected")
            rejected_list = raw_rejected if isinstance(raw_rejected, list) else []
            audit_saved = [
                {"index": s.get("index"), "id": s.get("id"), "chars": s.get("chars")}
                for s in saved_list
                if isinstance(s, dict)
            ]
            audit_rejected: list[dict] = []
            for item in rejected_list:
                if not isinstance(item, dict):
                    continue
                entry = {"index": item.get("index"), "reason": item.get("reason")}
                if item.get("match"):
                    entry["match"] = item["match"]
                audit_rejected.append(entry)

            audit_fn(
                {
                    "kind": "distill",
                    "event": "result",
                    "batchId": batch_id,
                    "sessionId": sid,
                    "ids": ids,
                    "status": status,
                    "extracted": result.get("extracted"),
                    "saved": audit_saved,
                    "rejected": audit_rejected,
                    "droppedOverLimit": result.get("dropped_over_limit"),
                    "error": result.get("error"),
                    "llmMs": result.get("llm_ms"),
                    "usage": result.get("usage"),
                    "elapsedMs": elapsed_ms,
                }
            )
            saved_total += len(saved_list)
            rejected_total += len(rejected_list)
            usage = result.get("usage")
            if isinstance(usage, dict):
                for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    val = usage.get(key)
                    if isinstance(val, int) and not isinstance(val, bool):
                        usage_total[key] += val

            turns_text = [r["turn"] for r in batch]
            if status == "done":
                # 同 JS onDistillResult：只有 done 才 removeRecord（unlink）
                remove_records(records, ids, pending_dir)
                removed_records += len(ids)
                done_batches += 1
                print(
                    f"[{attempt + 1}/{len(plan)}] {sid} turns={turns_text} {len(ids)} 条 -> done "
                    f"saved={len(saved_list)} rejected={len(rejected_list)} "
                    f"extracted={result.get('extracted')} usage={result.get('usage') or {}} {elapsed_ms} ms",
                    flush=True,
                )
            else:
                raw_error = result.get("error")
                if isinstance(raw_error, dict):
                    error = raw_error
                else:
                    error = {
                        "code": "partial_failure" if status == "partial" else "distill_failed",
                        "message": f"distill returned {status}",
                        "retryable": True,
                    }
                retryable = error.get("retryable") is not False
                if not retryable:
                    delay_ms = 0
                elif error.get("code") == "model_loading":
                    delay_ms = args.defer_ms
                else:
                    delay_ms = args.retry_failed_ms
                mark_failed(
                    records, ids, batch_id, error, delay_ms,
                    pending_dir=pending_dir, audit_fn=audit_fn,
                )
                failed_batches += 1
                failed_records += len(ids)
                print(
                    f"[{attempt + 1}/{len(plan)}] {sid} turns={turns_text} {len(ids)} 条 -> {status} "
                    f"saved={len(saved_list)} rejected={len(rejected_list)} "
                    f"error={error.get('code')} retryable={retryable} {elapsed_ms} ms",
                    flush=True,
                )

        print(
            f"完成：尝试 {done_batches + failed_batches} 批（done {done_batches} / failed {failed_batches}），"
            f"busy 跳过 {busy_batches} 批（{busy_records} 条，pending 原样保留，不计失败）；"
            f"done 清出 pending {removed_records} 条，failed 写回 {failed_records} 条；"
            f"保存记忆 {saved_total} 条，闸门拒绝/超限 {rejected_total} 条；"
            f"usage 合计 {json.dumps(usage_total, ensure_ascii=False)}；"
            f"耗时 {(time.perf_counter() - run_t0):.1f}s。",
            flush=True,
        )
        return 1 if failed_batches else 0
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.apply and args.dry_run:
        parser.error("--apply 与 --dry-run 不能同时使用")
    if not (1 <= args.batch_turns <= 200):
        parser.error("--batch-turns 必须在 1..200（service.distill 单批上限 200 轮）")
    if not (1 <= args.max_items <= 50):
        parser.error("--max-items 必须在 1..50（service.distill 限制）")
    if not (args.llm_timeout > 0):
        parser.error("--llm-timeout 必须为正数")
    if args.retry_failed_ms < 0 or args.defer_ms < 0:
        parser.error("--retry-failed-ms / --defer-ms 不能为负")

    dry_run = not args.apply
    pending_dir = Path(args.pending_dir)
    audit_path = Path(args.audit_path)

    if dry_run:
        records, corrupt, stats = load_pending(
            pending_dir, persist=False, session_filter=args.session
        )
        run_started_ms = js_now_ms()
        plan = build_plan(
            records,
            batch_turns=args.batch_turns,
            max_items=args.max_items,
            limit=args.limit,
            session_id=args.session,
            now_ms=run_started_ms,
        )
        print_plan(plan, records, stats, corrupt, args, dry_run=True)
        return 0

    # ---- --apply：先做不花钱的凭据预检，再按 loadPending 语义载入并写盘 ----
    if not credential_available():
        print(
            "预检未通过：未找到可用 DeepSeek 凭据（DEEPSEEK_API_KEY 或候选凭据文件）；"
            "未调用 LLM、未写库、未改 pending。",
            flush=True,
        )
        return 2

    def audit_fn(record: dict) -> None:
        audit_path_append(audit_path, record)

    records, corrupt, stats = load_pending(
        pending_dir,
        persist=True,
        audit_fn=audit_fn,
        session_filter=args.session,
    )
    run_started_ms = js_now_ms()
    plan = build_plan(
        records,
        batch_turns=args.batch_turns,
        max_items=args.max_items,
        limit=args.limit,
        session_id=args.session,
        now_ms=run_started_ms,
    )
    print_plan(plan, records, stats, corrupt, args, dry_run=False)
    if not plan:
        print("没有到期可处理的批次；未调用 LLM、未写库。", flush=True)
        return 0
    return run_apply(args, records, plan, audit_fn=audit_fn, run_started_ms=run_started_ms)


if __name__ == "__main__":
    raise SystemExit(main())
