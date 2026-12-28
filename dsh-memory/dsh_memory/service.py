"""Memory operations: cosine recall, keyword search, save, forget."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import sqlite3
import time
import uuid
from datetime import datetime, timezone

import numpy as np

from .config import (
    DEFAULT_BUDGET_CHARS,
    DEFAULT_MIN_SCORE,
    DEFAULT_TOP_K,
    DIMENSION,
    MAX_EMBED_BATCH,
    MAX_EMBED_CHARS,
    MAX_TOP_K,
)
from .embedder import EmbeddingService, validate_blob, vector_to_blob
from .errors import ServiceError
from .gate import DUP_THRESHOLD, RULE_DETAILS, exact_hash, max_active_similarity, rule_check
from .storage import DistillLeaseLost, Store

log = logging.getLogger("dsh_memory.service")

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_TERM_RE = re.compile(r"[A-Za-z0-9_]+|[\u3400-\u4dbf\u4e00-\u9fff]+")
_CJK_RE = re.compile(r"^[\u3400-\u4dbf\u4e00-\u9fff]+$")
_KINDS = {"work", "life", "mixed"}
_STATUSES = {"active", "test", "deleted"}
_MAX_CONTENT_CHARS = 1_000_000
_UNSET = object()


class _DistillLeaseError(Exception):
    """Internal signal: the batch lease is no longer ours; stop before writing."""

    def __init__(self, code: str, message: str, retryable: bool = True) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _compact_json(value) -> str:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ServiceError("invalid_params", f"value is not valid JSON: {exc}") from exc


def _parse_json(text: str | None, default):
    if text is None:
        return default
    try:
        return json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return default


def _require_str(value, name: str, *, allow_empty: bool = False, max_len: int = 10000) -> str:
    if not isinstance(value, str):
        raise ServiceError("invalid_params", f"{name} must be a string")
    if not allow_empty and not value.strip():
        raise ServiceError("invalid_params", f"{name} must not be empty")
    if len(value) > max_len:
        raise ServiceError("invalid_params", f"{name} exceeds {max_len} characters")
    return value


def _require_int(value, name: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ServiceError("invalid_params", f"{name} must be an integer")
    if value < minimum or value > maximum:
        raise ServiceError("invalid_params", f"{name} must be between {minimum} and {maximum}")
    return value


def _require_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ServiceError("invalid_params", f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ServiceError("invalid_params", f"{name} must be finite")
    return number


def _validate_id(value) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise ServiceError(
            "invalid_params",
            "id must match [A-Za-z0-9][A-Za-z0-9_.:-]{0,127}",
        )
    return value


def query_terms(query: str) -> list[str]:
    """Latin words and CJK runs; long CJK runs also get overlapping bigrams."""
    terms: list[str] = []
    seen: set[str] = set()

    def add(term: str) -> None:
        if term and term not in seen:
            seen.add(term)
            terms.append(term)

    for match in _TERM_RE.finditer(query.lower()):
        token = match.group(0)
        add(token)
        if _CJK_RE.fullmatch(token) and len(token) > 2:
            for idx in range(len(token) - 1):
                add(token[idx : idx + 2])
    return terms


def _tags_of(row) -> list[str]:
    tags = _parse_json(row["tags_json"], [])
    return [tag for tag in tags if isinstance(tag, str)] if isinstance(tags, list) else []


def _summary(row, score: float | None = None) -> dict:
    data = {
        "id": row["id"],
        "content": row["content"],
        "kind": row["kind"],
        "tags": _tags_of(row),
        "mtype": row["mtype"],
        "principle": row["principle"],
        "status": row["status"],
        "content_hash": row["content_hash"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }
    if score is not None:
        data["score"] = round(float(score), 6)
    return data


class MemoryService:
    def __init__(self, store: Store, embedder: EmbeddingService, llm_config: dict | None = None) -> None:
        self.store = store
        self.embedder = embedder
        self._started = time.perf_counter()
        cfg = llm_config or {}
        self.llm = {
            "model": cfg.get("model") or "deepseek-chat",
            "base_url": cfg.get("base_url") or "https://api.deepseek.com/chat/completions",
            "timeout": float(cfg.get("timeout") or 60.0),
            "max_items": int(cfg.get("max_items") or 12),
            # Optional override of the cross-process lease TTL (seconds). None means
            # derive it from the LLM timeout; tests may pass a small value.
            "lease_ttl": cfg.get("lease_ttl"),
        }

    # ---- status --------------------------------------------------------
    def status(self) -> dict:
        from .distill import credential_available

        model = self.embedder.status()
        return {
            "status": model["status"],
            "model": model,
            "storage": {
                "path": str(self.store.path),
                "total": self.store.count_memories(),
                "by_status": self.store.status_counts(),
                "write_log": int(
                    self.store.conn.execute("SELECT COUNT(*) FROM write_log").fetchone()[0]
                ),
                "legacy_conflicts": int(
                    self.store.conn.execute("SELECT COUNT(*) FROM legacy_conflicts").fetchone()[0]
                ),
                "episodes": self.store.count_episodes(),
                "episodes_by_source": self.store.episode_source_counts(),
            },
            "uptime_ms": round((time.perf_counter() - self._started) * 1000.0, 1),
            "llm": {
                "model": self.llm["model"],
                "credential_available": credential_available(),
            },
        }

    # ---- embeddings ----------------------------------------------------
    def embed(self, texts: list[str]) -> dict:
        if not isinstance(texts, list):
            raise ServiceError("invalid_params", "texts must be a list of strings")
        if len(texts) > MAX_EMBED_BATCH:
            raise ServiceError("invalid_params", f"at most {MAX_EMBED_BATCH} texts per call")
        total = 0
        for idx, text in enumerate(texts):
            total += len(_require_str(text, f"texts[{idx}]", max_len=_MAX_CONTENT_CHARS))
        if total > MAX_EMBED_CHARS:
            raise ServiceError("invalid_params", f"total text length exceeds {MAX_EMBED_CHARS}")
        t0 = time.perf_counter()
        vectors = self.embedder.embed_texts(texts)
        elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "vectors": vectors.astype(float).tolist(),
            "count": int(vectors.shape[0]),
            "dimension": DIMENSION,
            "encoding": "normalized-float32",
            "encode_ms": elapsed,
        }

    # ---- vector recall -------------------------------------------------
    def recall(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SCORE,
        budget_chars: int | None = DEFAULT_BUDGET_CHARS,
    ) -> dict:
        t0 = time.perf_counter()
        query = _require_str(query, "query", max_len=10000)
        top_k = _require_int(top_k, "top_k", minimum=1, maximum=MAX_TOP_K)
        min_score = _require_number(min_score, "min_score")
        if min_score < -1.0 or min_score > 1.0:
            raise ServiceError("invalid_params", "min_score must be within [-1, 1]")
        if budget_chars is not None:
            budget_chars = _require_int(
                budget_chars, "budget_chars", minimum=0, maximum=100_000_000
            )
        self.embedder.ensure_ready()
        encode_start = time.perf_counter()
        query_vec = self.embedder.embed_query(query).astype(np.float32)
        encode_ms = (time.perf_counter() - encode_start) * 1000.0
        q_norm = float(np.linalg.norm(query_vec.astype(np.float64)))
        if not math.isfinite(q_norm) or q_norm <= 0:
            raise ServiceError("embedding_failed", "query embedding has invalid norm", status="ready")

        rows = self.store.recall_rows()
        invalid = 0
        usable: list[sqlite3.Row] = []
        vecs: list[np.ndarray] = []
        norms: list[float] = []
        for row in rows:
            try:
                vec, norm = validate_blob(row["vec"])
            except ValueError:
                invalid += 1
                continue
            usable.append(row)
            vecs.append(vec)
            norms.append(norm)

        scored: list[tuple[float, int]] = []
        if usable:
            matrix = np.vstack(vecs).astype(np.float32)
            dots = matrix @ query_vec
            scores = dots.astype(np.float64) / (np.asarray(norms) * q_norm)
            for idx, score in enumerate(scores):
                if float(score) >= min_score:
                    scored.append((float(score), idx))
        scored.sort(key=lambda pair: (-pair[0], usable[pair[1]]["id"]))

        items: list[dict] = []
        used_chars = 0
        budget_skipped = 0
        for score, idx in scored:
            if len(items) >= top_k:
                break
            row = usable[idx]
            length = len(row["content"])
            if budget_chars is not None and used_chars + length > budget_chars:
                budget_skipped += 1
                continue
            items.append(_summary(row, score))
            used_chars += length
        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "items": items,
            "count": len(items),
            "used_chars": used_chars,
            "budget_chars": budget_chars,
            "top_k": top_k,
            "min_score": min_score,
            "scanned": len(rows),
            "invalid_vectors": invalid,
            "budget_skipped": budget_skipped,
            "encode_ms": round(encode_ms, 3),
            "query_ms": total_ms,
        }

    # ---- keyword search ------------------------------------------------
    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        include_test: bool = False,
    ) -> dict:
        t0 = time.perf_counter()
        query = _require_str(query, "query", max_len=10000)
        top_k = _require_int(top_k, "top_k", minimum=1, maximum=MAX_TOP_K)
        if not isinstance(include_test, bool):
            raise ServiceError("invalid_params", "include_test must be a boolean")
        terms = query_terms(query)
        if not terms:
            raise ServiceError("invalid_params", "query has no searchable tokens")
        rows = self.store.keyword_candidates(terms, include_test)
        ranked: list[tuple[float, str, int, list[str]]] = []
        for idx, row in enumerate(rows):
            content = row["content"].lower()
            principle = (row["principle"] or "").lower()
            tags = " ".join(_tags_of(row)).lower()
            mtype = (row["mtype"] or "").lower()
            kind = (row["kind"] or "").lower()
            matched: list[str] = []
            content_hits = 0
            tag_hits = 0
            for term in terms:
                if (
                    term in content
                    or term in principle
                    or term in tags
                    or term in mtype
                    or term in kind
                ):
                    matched.append(term)
                    content_hits += content.count(term)
                    tag_hits += tags.count(term)
            distinct = len(matched)
            score = distinct + min(content_hits, 99) * 0.01 + min(tag_hits, 20) * 0.005
            updated = row["updated_at"] or ""
            ranked.append((score, updated, idx, matched))
        ranked.sort(key=lambda item: (-item[0], item[1], rows[item[2]]["id"]))
        items: list[dict] = []
        for score, _updated, idx, matched in ranked[:top_k]:
            item = _summary(rows[idx], score)
            item["matched_terms"] = matched
            items.append(item)
        return {
            "items": items,
            "count": len(items),
            "total_matched": len(rows),
            "terms": terms,
            "top_k": top_k,
            "include_test": include_test,
            "query_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "mode": "keyword",
        }

    # ---- writes --------------------------------------------------------
    def _valid_kind(self, value) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or value not in _KINDS:
            raise ServiceError("invalid_params", "kind must be one of work, life, mixed, or null")
        return value

    def _valid_tags(self, value) -> list[str]:
        if not isinstance(value, list):
            raise ServiceError("invalid_params", "tags must be a list of strings")
        if len(value) > 512:
            raise ServiceError("invalid_params", "at most 512 tags")
        out: list[str] = []
        seen: set[str] = set()
        for idx, tag in enumerate(value):
            if not isinstance(tag, str) or not tag.strip() or len(tag) > 1000:
                raise ServiceError("invalid_params", f"tags[{idx}] must be a non-empty string")
            if tag not in seen:
                seen.add(tag)
                out.append(tag)
        return out

    def _valid_optional_text(self, value, name: str, max_len: int) -> str | None:
        if value is None:
            return None
        return _require_str(value, name, allow_empty=True, max_len=max_len)

    def _valid_mtype(self, value) -> str:
        text = self._valid_optional_text(value, "mtype", 200)
        if text is None or not text.strip():
            raise ServiceError("invalid_params", "mtype must be a non-empty string")
        return text

    def _valid_source(self, value) -> dict:
        if not isinstance(value, dict):
            raise ServiceError("invalid_params", "source must be a JSON object")
        _compact_json(value)
        return value

    def _record_response(self, values: dict) -> dict:
        return {
            "id": values["id"],
            "status": values["status"],
            "kind": values["kind"],
            "tags": _parse_json(values["tags_json"], []),
            "mtype": values["mtype"],
            "principle": values["principle"],
            "content_hash": values["content_hash"],
            "created_at": values["created_at"],
            "updated_at": values["updated_at"],
        }

    def save(
        self,
        *,
        content=_UNSET,
        id=_UNSET,
        kind=_UNSET,
        tags=_UNSET,
        mtype=_UNSET,
        principle=_UNSET,
        source=_UNSET,
        status=_UNSET,
        _tx_hook=None,
    ) -> dict:
        # Validate caller-supplied values before touching the database/model.
        memory_id = None if id is _UNSET or id is None else _validate_id(id)
        provided: dict = {}
        if content is not _UNSET:
            content = _require_str(content, "content", max_len=_MAX_CONTENT_CHARS)
            if not content.strip():
                raise ServiceError("invalid_params", "content must not be blank")
            provided["content"] = content
        if kind is not _UNSET:
            provided["kind"] = self._valid_kind(kind)
        if tags is not _UNSET:
            provided["tags_json"] = _compact_json(self._valid_tags(tags))
        if mtype is not _UNSET:
            provided["mtype"] = self._valid_optional_text(mtype, "mtype", 200)
        if principle is not _UNSET:
            provided["principle"] = self._valid_optional_text(principle, "principle", 20000)
        if source is not _UNSET:
            provided["source_json"] = _compact_json(self._valid_source(source))
        if status is not _UNSET:
            if not isinstance(status, str) or status not in _STATUSES:
                raise ServiceError("invalid_params", "status must be active, test, or deleted")
            provided["status"] = status

        existing = self.store.get_memory(memory_id) if memory_id is not None else None
        now = utc_now()
        if memory_id is None:
            memory_id = "mem_" + uuid.uuid4().hex

        if existing is not None:
            current = dict(existing)
            changed_fields: list[str] = []
            for key in ("content", "kind", "tags_json", "mtype", "principle", "source_json", "status"):
                if key not in provided:
                    continue
                if key == "source_json":
                    old_val = _parse_json(current[key], {})
                    new_val = _parse_json(provided[key], {})
                    different = old_val != new_val
                else:
                    different = current[key] != provided[key]
                if different:
                    changed_fields.append(key)
                    current[key] = provided[key]
            if not changed_fields:
                return {
                    "created": False,
                    "changed": False,
                    "embedded": False,
                    "memory": self._record_response(current),
                }
            embedded = False
            if "content" in changed_fields:
                vec = self.embedder.embed_texts([current["content"]])[0]
                current["vec"] = vector_to_blob(vec)
                current["content_hash"] = content_hash(current["content"])
                embedded = True
            current["updated_at"] = now
            update_cols = set(changed_fields) | {"updated_at"}
            if embedded:
                update_cols |= {"vec", "content_hash"}
            update_values = {key: current[key] for key in update_cols}
            with self.store.transaction():
                self.store.update_memory_columns(memory_id, update_values)
                self.store.log_write(
                    now,
                    "save",
                    memory_id,
                    {
                        "op": "update",
                        "changed_fields": changed_fields,
                        "content_hash": current["content_hash"],
                        "embedded": embedded,
                    },
                )
                if _tx_hook is not None:
                    _tx_hook(self._record_response(current))
            return {
                "created": False,
                "changed": True,
                "embedded": embedded,
                "memory": self._record_response(current),
            }

        # New record.
        if "content" not in provided:
            raise ServiceError("invalid_params", "content is required for a new memory")
        tags_json = provided.get("tags_json", "[]")
        source_json = provided.get("source_json", "{}")
        vec = self.embedder.embed_texts([provided["content"]])[0]
        values = {
            "id": memory_id,
            "content": provided["content"],
            "kind": provided.get("kind"),
            "tags_json": tags_json,
            "mtype": provided.get("mtype", "note"),
            "principle": provided.get("principle"),
            "source_json": source_json,
            "status": provided.get("status", "active"),
            "content_hash": content_hash(provided["content"]),
            "vec": vector_to_blob(vec),
            "created_at": now,
            "updated_at": now,
        }
        changed = [
            key
            for key in ("content", "kind", "tags_json", "mtype", "principle", "source_json", "status")
            if key in provided
        ]
        with self.store.transaction():
            self.store.insert_memory(values)
            self.store.log_write(
                now,
                "save",
                memory_id,
                {
                    "op": "insert",
                    "changed_fields": changed,
                    "content_hash": values["content_hash"],
                    "embedded": True,
                },
            )
            if _tx_hook is not None:
                _tx_hook(self._record_response(values))
        return {
            "created": True,
            "changed": True,
            "embedded": True,
            "memory": self._record_response(values),
        }

    def forget(self, id: str) -> dict:
        memory_id = _validate_id(id)
        existing = self.store.get_memory(memory_id)
        if existing is None or existing["status"] == "deleted":
            return {"id": memory_id, "deleted": False}
        now = utc_now()
        with self.store.transaction():
            deleted = self.store.soft_delete_memory(memory_id, now)
            if deleted:
                self.store.log_write(
                    now,
                    "forget",
                    memory_id,
                    {
                        "mode": "soft",
                        "prev_status": existing["status"],
                        "content_hash": existing["content_hash"],
                    },
                )
        return {"id": memory_id, "deleted": bool(deleted)}

    # ---- write gate (manual + auto share it) ---------------------------
    def gate_save(
        self,
        *,
        content: str,
        kind=None,
        tags=None,
        mtype=None,
        principle=None,
        source=None,
        _batch_item: dict | None = None,
    ) -> dict:
        """Rule -> exact hash -> vector near-duplicate -> save.

        Returns ``{"saved": True, id, ...}`` or ``{"saved": False, reason, ...}``.
        Invalid parameter types still raise ``ServiceError``.
        """
        content = _require_str(content, "content", max_len=_MAX_CONTENT_CHARS)
        if kind is not None:
            self._valid_kind(kind)
        tags_list = self._valid_tags(tags) if tags is not None else None
        if mtype is not None:
            self._valid_mtype(mtype)
        if principle is not None:
            self._valid_optional_text(principle, "principle", 20000)
        source_obj = self._valid_source(source) if source is not None else {"via": "manual"}

        text = content.strip()
        reason = rule_check(text)
        if reason is not None:
            return {
                "saved": False,
                "gate": "rule",
                "reason": reason,
                "detail": RULE_DETAILS.get(reason, reason),
                "chars": len(text),
            }

        rows = self.store.recall_rows()
        want_hash = exact_hash(text)
        for row in rows:
            if exact_hash(row["content"]) == want_hash:
                return {
                    "saved": False,
                    "gate": "exact_hash",
                    "reason": "duplicate_exact",
                    "detail": "库内已有完全相同的记忆（忽略空白差异）",
                    "match": {"id": row["id"], "score": 1.0},
                    "chars": len(text),
                }

        vec = self.embedder.embed_texts([text])[0]
        best_id, best_score, _invalid = max_active_similarity(vec, rows)
        if best_id is not None and best_score >= DUP_THRESHOLD:
            return {
                "saved": False,
                "gate": "vector",
                "reason": "duplicate_near",
                "detail": f"与已有记忆相似度 {best_score:.3f} ≥ {DUP_THRESHOLD}",
                "match": {"id": best_id, "score": round(best_score, 4)},
                "chars": len(text),
            }

        tx_hook = None
        item_entry = None
        if _batch_item is not None:
            batch_id = _batch_item["batch_id"]
            item_index = _batch_item["index"]

            def tx_hook(_memory: dict) -> None:
                nonlocal item_entry
                item_entry = {
                    "index": item_index,
                    "id": _memory["id"],
                    "content_hash": _memory["content_hash"],
                    "chars": len(text),
                    "kind": _batch_item.get("kind"),
                    "tags": _batch_item.get("tags"),
                    "mtype": _batch_item.get("mtype"),
                }
                self.store.insert_distill_batch_item(
                    batch_id, item_index, "saved", _memory["id"], item_entry, utc_now()
                )

        kwargs = {"content": text, "source": source_obj, "mtype": mtype if mtype is not None else "note"}
        if kind is not None:
            kwargs["kind"] = kind
        if tags_list is not None:
            kwargs["tags"] = tags_list
        if principle is not None:
            kwargs["principle"] = principle
        saved = self.save(**kwargs, _tx_hook=tx_hook)
        memory = saved["memory"]
        response = {
            "saved": True,
            "id": memory["id"],
            "created": saved["created"],
            "changed": saved["changed"],
            "embedded": saved["embedded"],
            "content_hash": memory["content_hash"],
            "chars": len(text),
            "nearest": {"id": best_id, "score": round(best_score, 4)} if best_id is not None else None,
            "memory": memory,
        }
        if item_entry is not None:
            response["_batch_item"] = item_entry
        return response

    # ---- auto distillation ---------------------------------------------
    def distill(
        self,
        turns: list,
        batch_id: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_items: int | None = None,
    ) -> dict:
        """Distill a batch of completed turns into atomic memories through the gate.

        ``batch_id`` is the idempotency key. A done batch returns its stored
        result without calling the LLM or touching memories. A running batch
        reuses its persisted LLM candidates and skips candidate indexes already
        recorded in distill_batch_items, so a retry resumes rather than repeats.
        Provider/credential/parse failures are reported in ``result.status``
        (``failed``/``partial``/``done``) with a structured ``error``; the batch
        ledger stays 'running' on every failure and only becomes 'done' after all
        candidates are processed and result_json is stored. Only bad parameters
        raise ``ServiceError``.

        Cross-process mutual exclusion: the batch is guarded by a lease row in
        ``distill_leases`` inside the same SQLite file (see Store). A done batch
        returns its cached result without taking the lease. If another live
        attempt owns the batch, this call returns immediately with
        ``{"status": "busy", "batch_id", "retry_after_ms", ...}`` and performs no
        LLM call, no ledger write and no lease change. The lease is renewed before
        the paid LLM call, around candidate persistence and around every ledger
        write; losing it aborts the attempt with ``status="failed"`` and
        ``error.code`` in {``distill_lease_lost``, ``distill_lease_error``}.
        The lease is released when the attempt finalizes, fails or raises; a
        hard-crashed owner's expired lease is taken over by the next attempt.
        """
        from .distill import DistillError, build_messages, chat_completion, find_api_key, parse_candidates

        t0 = time.perf_counter()
        if not isinstance(turns, list) or not turns:
            raise ServiceError("invalid_params", "turns must be a non-empty list")
        if len(turns) > 200:
            raise ServiceError("invalid_params", "at most 200 turns per batch")
        total_chars = 0
        clean_turns: list[dict] = []
        for idx, item in enumerate(turns):
            if not isinstance(item, dict):
                raise ServiceError("invalid_params", f"turns[{idx}] must be an object")
            sid = item.get("session_id")
            turn = item.get("turn")
            user = item.get("user")
            assistant = item.get("assistant")
            if not isinstance(sid, str) or not sid.strip():
                raise ServiceError("invalid_params", f"turns[{idx}].session_id must be a non-empty string")
            if isinstance(turn, bool) or not isinstance(turn, int) or turn < 0:
                raise ServiceError("invalid_params", f"turns[{idx}].turn must be a non-negative integer")
            if not isinstance(user, str) or not isinstance(assistant, str):
                raise ServiceError("invalid_params", f"turns[{idx}].user/assistant must be strings")
            total_chars += len(user) + len(assistant)
            clean_turns.append({"session_id": sid, "turn": turn, "user": user, "assistant": assistant})
        if total_chars > 200_000:
            raise ServiceError("invalid_params", "batch transcript exceeds 200000 characters")
        if batch_id is None:
            batch_id = "bat_" + uuid.uuid4().hex[:16]
        if not isinstance(batch_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,79}", batch_id):
            raise ServiceError("invalid_params", "batch_id must be 1-80 chars of [A-Za-z0-9_.:-]")
        model = model or self.llm["model"]
        base_url = base_url or self.llm["base_url"]
        timeout = float(timeout if timeout is not None else self.llm["timeout"])
        max_items = int(max_items if max_items is not None else self.llm["max_items"])
        if max_items < 1 or max_items > 50:
            raise ServiceError("invalid_params", "max_items must be within [1, 50]")

        result: dict = {
            "status": "failed",
            "batch_id": batch_id,
            "model": model,
            "extracted": 0,
            "dropped_over_limit": 0,
            "saved": [],
            "rejected": [],
            "error": None,
            "llm_ms": None,
            "usage": {},
            "total_ms": None,
        }

        def finish(status: str, error: dict | None = None) -> dict:
            result["status"] = status
            result["error"] = error
            result["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            return result

        def busy_result(retry_after_ms) -> dict:
            # Another process owns this batch: no LLM call, no ledger write, no lease change.
            return {
                "status": "busy",
                "batch_id": batch_id,
                "model": model,
                "retry_after_ms": max(1, int(retry_after_ms)),
                "extracted": 0,
                "dropped_over_limit": 0,
                "saved": [],
                "rejected": [],
                "error": None,
                "llm_ms": None,
                "usage": {},
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        # ---- cross-process batch lease ----------------------------------
        # TTL covers one full LLM call plus the writes that follow it. An explicit
        # positive lease_ttl (llm config) overrides the timeout-derived default.
        default_ttl = max(timeout, 60.0) + 60.0
        configured_ttl = self.llm.get("lease_ttl")
        if configured_ttl is None:
            lease_ttl = default_ttl
        else:
            lease_ttl = float(configured_ttl)
            if not math.isfinite(lease_ttl) or lease_ttl <= 0:
                raise ServiceError("invalid_params", "lease_ttl must be a positive number")
        lease_owner = uuid.uuid4().hex
        lease_held = False

        def ensure_lease() -> None:
            """Renew our lease; abort the attempt when it is no longer ours."""
            try:
                renewed = self.store.renew_distill_lease(batch_id, lease_owner, lease_ttl)
            except sqlite3.OperationalError as exc:
                raise _DistillLeaseError(
                    "distill_lease_error", f"distill lease renew failed: {type(exc).__name__}"
                ) from exc
            if not renewed:
                raise _DistillLeaseError(
                    "distill_lease_lost",
                    f"distill lease for batch {batch_id} is no longer held by this attempt",
                )

        try:
            try:
                lease = self.store.acquire_distill_lease(batch_id, lease_owner, lease_ttl)
            except sqlite3.OperationalError as exc:
                message = str(exc).lower()
                if "locked" in message or "busy" in message:
                    # SQLite's writer lock outlived busy_timeout: someone is writing
                    # to the shared database right now; report busy instead of failing.
                    log.warning("distill acquire for %s hit a locked database: %s", batch_id, exc)
                    return busy_result(1000)
                raise
            if lease["status"] == "done":
                cached = _parse_json(lease["result_json"], None)
                if not isinstance(cached, dict):
                    raise ServiceError(
                        "batch_ledger_corrupt",
                        f"batch {batch_id} is done but result_json is missing or invalid",
                        retryable=False,
                    )
                return cached
            if lease["status"] == "busy":
                return busy_result(lease["retry_after_ms"])
            lease_held = True

            try:
                ledger = self.store.begin_distill_batch(batch_id, utc_now())
                if ledger["state"] == "done":
                    cached = _parse_json(ledger["result_json"], None)
                    if not isinstance(cached, dict):
                        raise ServiceError(
                            "batch_ledger_corrupt",
                            f"batch {batch_id} is done but result_json is missing or invalid",
                            retryable=False,
                        )
                    return cached

                candidates = None
                dropped = 0
                context: dict = {}
                if ledger["candidates_json"] is not None:
                    # The LLM already returned for this batch: resume without spending tokens again.
                    try:
                        candidates = json.loads(ledger["candidates_json"])
                        context = json.loads(ledger["context_json"] or "{}")
                    except (TypeError, ValueError) as exc:
                        raise ServiceError(
                            "batch_ledger_corrupt",
                            f"batch {batch_id} candidates are unreadable",
                            retryable=False,
                        ) from exc
                    if (
                        not isinstance(candidates, list)
                        or not isinstance(context, dict)
                        or not all(
                            isinstance(cand, dict)
                            and isinstance(cand.get("index"), int)
                            and not isinstance(cand.get("index"), bool)
                            for cand in candidates
                        )
                    ):
                        raise ServiceError(
                            "batch_ledger_corrupt",
                            f"batch {batch_id} ledger has an invalid shape",
                            retryable=False,
                        )
                    dropped = int(ledger["dropped_over_limit"] or 0)
                    result["model"] = context.get("model") if isinstance(context.get("model"), str) else model
                    result["llm_ms"] = context.get("llm_ms")
                    result["usage"] = context.get("usage") if isinstance(context.get("usage"), dict) else {}
                    result["extracted"] = len(candidates)
                    result["dropped_over_limit"] = dropped
                    # The vector gate needs the local model before resuming writes.
                    try:
                        self.embedder.ensure_ready()
                    except ServiceError as exc:
                        return finish("failed", {"code": exc.code, "message": exc.message, "retryable": bool(exc.retryable)})
                else:
                    try:
                        api_key, _source = find_api_key()
                    except DistillError as exc:
                        return finish("failed", exc.as_dict())
                    # The vector gate needs the local model; do not spend LLM tokens before it is ready.
                    try:
                        self.embedder.ensure_ready()
                    except ServiceError as exc:
                        return finish("failed", {"code": exc.code, "message": exc.message, "retryable": bool(exc.retryable)})

                    messages = build_messages(clean_turns, max_items)
                    # Renew right before the paid call: a slow local model start above
                    # may have eaten into the TTL acquired at entry.
                    ensure_lease()
                    t_llm = time.perf_counter()
                    try:
                        raw_text, usage = chat_completion(
                            api_key=api_key,
                            base_url=base_url,
                            model=model,
                            messages=messages,
                            timeout=timeout,
                            max_tokens=min(4000, max(800, max_items * 220)),
                        )
                    except DistillError as exc:
                        result["llm_ms"] = round((time.perf_counter() - t_llm) * 1000.0, 1)
                        return finish("failed", exc.as_dict())
                    result["llm_ms"] = round((time.perf_counter() - t_llm) * 1000.0, 1)
                    result["usage"] = usage
                    try:
                        candidates, dropped = parse_candidates(raw_text, max_items)
                    except DistillError as exc:
                        return finish("failed", exc.as_dict())
                    result["extracted"] = len(candidates)
                    result["dropped_over_limit"] = dropped
                    context = {
                        "model": model,
                        "llm_ms": result["llm_ms"],
                        "usage": usage,
                        "source_at": utc_now(),
                        "max_items": max_items,
                    }
                    # Persist the LLM result before the first memory write. A crash during the
                    # HTTP call or before this commit is the only case that may call the LLM again.
                    ensure_lease()
                    self.store.save_distill_candidates(batch_id, candidates, dropped, context, utc_now())
                    ensure_lease()

                first_sid = clean_turns[0]["session_id"]
                source = {
                    "schema": 1,
                    "via": "auto",
                    "session_id": first_sid,
                    "turns": [item["turn"] for item in clean_turns],
                    "at": context.get("source_at") or utc_now(),
                    "batch_id": batch_id,
                    "model": result["model"],
                }
                sids = sorted({item["session_id"] for item in clean_turns})
                if len(sids) > 1:
                    source["session_ids"] = sids

                try:
                    recorded = self.store.get_distill_batch_items(batch_id)
                except (TypeError, ValueError) as exc:
                    raise ServiceError(
                        "batch_ledger_corrupt",
                        f"batch {batch_id} items are unreadable",
                        retryable=False,
                    ) from exc

                for pos, cand in enumerate(candidates):
                    index = cand["index"]
                    existing = recorded.get(index)
                    if existing is not None:
                        # Already decided in an earlier attempt: do not call gate_save again.
                        if existing["outcome"] == "saved":
                            result["saved"].append(existing["item"])
                        else:
                            result["rejected"].append(existing["item"])
                        continue
                    if cand.get("invalid"):
                        rejected = {
                            "index": index,
                            "reason": "invalid_candidate",
                            "detail": "模型输出的条目不是带 content 的对象",
                        }
                        ensure_lease()
                        self.store.insert_distill_batch_item(
                            batch_id, index, "rejected", None, rejected, utc_now()
                        )
                        result["rejected"].append(rejected)
                        ensure_lease()
                        continue
                    ensure_lease()
                    try:
                        gate = self.gate_save(
                            content=cand["content"],
                            kind=cand["kind"],
                            tags=cand["tags"],
                            mtype=cand["mtype"],
                            source=source,
                            _batch_item={
                                "batch_id": batch_id,
                                "index": index,
                                "kind": cand["kind"],
                                "tags": cand["tags"],
                                "mtype": cand["mtype"],
                            },
                        )
                    except ServiceError as exc:
                        result["unprocessed"] = len(candidates) - pos
                        status = "partial" if result["saved"] else "failed"
                        return finish(status, {"code": exc.code, "message": exc.message, "retryable": bool(exc.retryable)})
                    except Exception as exc:  # keep the batch alive and auditable
                        log.exception("unexpected gate failure at candidate %s", index)
                        result["unprocessed"] = len(candidates) - pos
                        status = "partial" if result["saved"] else "failed"
                        return finish(status, {"code": "internal_error", "message": type(exc).__name__, "retryable": True})
                    # The gate write (memory + item, or nothing) is done; make sure we
                    # still own the batch before touching the ledger again.
                    ensure_lease()
                    if gate.get("saved"):
                        entry = gate.get("_batch_item")
                        if not isinstance(entry, dict):
                            raise ServiceError(
                                "internal_error",
                                "saved candidate is missing its ledger entry",
                                retryable=True,
                            )
                        result["saved"].append(entry)
                    else:
                        rejected = {"index": index, "reason": gate.get("reason"), "detail": gate.get("detail")}
                        if gate.get("match"):
                            rejected["match"] = gate["match"]
                        ensure_lease()
                        self.store.insert_distill_batch_item(
                            batch_id, index, "rejected", None, rejected, utc_now()
                        )
                        result["rejected"].append(rejected)
                    ensure_lease()
                effective_max_items = context.get("max_items", max_items)
                for extra in range(len(candidates), len(candidates) + dropped):
                    result["rejected"].append(
                        {"index": extra, "reason": "over_limit", "detail": f"超过 max_items={effective_max_items}"}
                    )
                finish("done", None)
                ensure_lease()
                try:
                    return self.store.finish_distill_batch(batch_id, result, utc_now(), owner=lease_owner)
                except DistillLeaseLost as exc:
                    raise _DistillLeaseError("distill_lease_lost", str(exc)) from exc
            except _DistillLeaseError as exc:
                return finish("failed", {"code": exc.code, "message": exc.message, "retryable": exc.retryable})
        finally:
            if lease_held:
                try:
                    self.store.release_distill_lease(batch_id, lease_owner)
                except Exception:
                    log.warning("failed to release distill lease for batch %s", batch_id, exc_info=True)
