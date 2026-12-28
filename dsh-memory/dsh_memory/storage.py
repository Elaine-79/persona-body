"""SQLite storage for the local memory database."""

from __future__ import annotations

import json
import math
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA_VERSION = 2


class DistillLeaseLost(RuntimeError):
    """Raised when a batch write needs the lease but this owner no longer holds it."""

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL CHECK(length(trim(content)) > 0),
    kind TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    mtype TEXT,
    principle TEXT,
    source_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','test','deleted')),
    content_hash TEXT NOT NULL,
    vec BLOB NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memories_status ON memories(status);
CREATE INDEX IF NOT EXISTS idx_memories_content_hash ON memories(content_hash);

CREATE TABLE IF NOT EXISTS episodes (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    session_id TEXT NOT NULL,
    turn INTEGER NOT NULL,
    seq INTEGER,
    user_text TEXT NOT NULL DEFAULT '',
    assistant_text TEXT NOT NULL DEFAULT '',
    time_start TEXT,
    time_end TEXT,
    user_rpc_ids_json TEXT NOT NULL DEFAULT '[]',
    meta_json TEXT NOT NULL DEFAULT '{}',
    vec BLOB,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_episodes_session_turn ON episodes(session_id, turn);
CREATE INDEX IF NOT EXISTS idx_episodes_source ON episodes(source);

CREATE TABLE IF NOT EXISTS write_log (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    action TEXT NOT NULL,
    memory_id TEXT,
    details_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_write_log_memory ON write_log(memory_id, seq);

CREATE TABLE IF NOT EXISTS legacy_conflicts (
    memory_id TEXT PRIMARY KEY,
    graph_id TEXT NOT NULL,
    v8_memory_id TEXT NOT NULL,
    v8_content TEXT NOT NULL,
    v8_content_hash TEXT NOT NULL,
    graph_content_hash TEXT NOT NULL,
    v8_chars INTEGER NOT NULL,
    graph_chars INTEGER NOT NULL,
    v8_record_json TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Distill idempotency ledger. New tables only; existing tables are untouched.
-- A batch is created as 'running'; the LLM candidates are persisted once, then
-- each candidate outcome is recorded in distill_batch_items before the batch is
-- marked 'done' with its final result_json. Results are never stored while failed.
CREATE TABLE IF NOT EXISTS distill_batches (
    batch_id TEXT PRIMARY KEY,
    state TEXT NOT NULL CHECK(state IN ('running','done')),
    candidates_json TEXT,
    dropped_over_limit INTEGER,
    context_json TEXT,
    result_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS distill_batch_items (
    batch_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    outcome TEXT NOT NULL CHECK(outcome IN ('saved','rejected')),
    memory_id TEXT,
    item_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (batch_id, idx)
);

-- Cross-process distill lease. One row per batch that is currently being
-- distilled; owner is a random per-attempt token, lease_until is Unix epoch
-- seconds (wall clock, shared by every process opening this database file).
-- Rows are deleted when the attempt finishes or fails; a hard-crashed owner's
-- row is simply taken over once lease_until has passed.
CREATE TABLE IF NOT EXISTS distill_leases (
    batch_id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    lease_until REAL NOT NULL
);
"""

MEMORY_COLUMNS = (
    "id",
    "content",
    "kind",
    "tags_json",
    "mtype",
    "principle",
    "source_json",
    "status",
    "content_hash",
    "vec",
    "created_at",
    "updated_at",
)


class Store:
    """One connection owned by the worker main thread (or by migration)."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(
            str(self.path),
            timeout=10.0,
            isolation_level=None,
            check_same_thread=True,
        )
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        self.conn.executescript(SCHEMA_SQL)
        self._migrate_memories_status_check()
        self.conn.execute(
            "INSERT INTO meta(key,value) VALUES('schema_version',?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (str(SCHEMA_VERSION),),
        )

    def _migrate_memories_status_check(self) -> None:
        """Upgrade older memories table CHECK constraint to allow status='deleted'."""
        row = self.conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='memories'"
        ).fetchone()
        if not row or not row[0]:
            return
        ddl = row[0]
        if "'deleted'" in ddl:
            return
        cols = ",".join(MEMORY_COLUMNS)
        with self.transaction():
            self.conn.execute(
                """
                CREATE TABLE memories_new (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL CHECK(length(trim(content)) > 0),
                    kind TEXT,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    mtype TEXT,
                    principle TEXT,
                    source_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','test','deleted')),
                    content_hash TEXT NOT NULL,
                    vec BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self.conn.execute(
                f"INSERT INTO memories_new({cols}) SELECT {cols} FROM memories"
            )
            self.conn.execute("DROP TABLE memories")
            self.conn.execute("ALTER TABLE memories_new RENAME TO memories")
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_status ON memories(status)"
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_content_hash ON memories(content_hash)"
            )

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield self.conn
        except BaseException:
            if self.conn.in_transaction:
                self.conn.execute("ROLLBACK")
            raise
        else:
            try:
                self.conn.execute("COMMIT")
            except BaseException:
                if self.conn.in_transaction:
                    self.conn.execute("ROLLBACK")
                raise

    # ---- meta / stats --------------------------------------------------
    def meta_get(self, key: str, default: str | None = None) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    def meta_set(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta(key,value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )

    def count_memories(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])

    def count_episodes(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])

    def episode_source_counts(self) -> dict[str, int]:
        return {
            str(row[0]): int(row[1])
            for row in self.conn.execute(
                "SELECT source, COUNT(*) FROM episodes GROUP BY source ORDER BY source"
            )
        }

    def status_counts(self) -> dict[str, int]:
        return {
            str(row[0]): int(row[1])
            for row in self.conn.execute(
                "SELECT status, COUNT(*) FROM memories GROUP BY status ORDER BY status"
            )
        }

    # ---- reads ---------------------------------------------------------
    def get_memory(self, memory_id: str) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM memories WHERE id=?", (memory_id,)
        ).fetchone()

    def recall_rows(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT id, content, kind, tags_json, mtype, principle, status, "
            "content_hash, vec, created_at, updated_at "
            "FROM memories WHERE status = 'active' AND vec IS NOT NULL"
        ).fetchall()

    def keyword_candidates(self, terms: list[str], include_test: bool) -> list[sqlite3.Row]:
        if not terms:
            return []
        clauses: list[str] = []
        params: list[str] = []
        fields = (
            "content",
            "COALESCE(principle,'')",
            "tags_json",
            "COALESCE(mtype,'')",
            "COALESCE(kind,'')",
        )
        for term in terms:
            escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            pattern = f"%{escaped}%"
            clauses.append(
                "(" + " OR ".join(f"{field} LIKE ? ESCAPE '\\'" for field in fields) + ")"
            )
            params.extend([pattern] * len(fields))
        where = "(" + " OR ".join(clauses) + ")"
        if include_test:
            where = f"({where}) AND status IN ('active','test')"
        else:
            where = f"({where}) AND status = 'active'"
        sql = (
            "SELECT id, content, kind, tags_json, mtype, principle, status, "
            "content_hash, created_at, updated_at FROM memories WHERE " + where
        )
        return self.conn.execute(sql, params).fetchall()

    # ---- writes (caller owns the transaction when composing writes) ----
    def insert_memory(self, values: dict) -> None:
        cols = ",".join(MEMORY_COLUMNS)
        marks = ",".join("?" for _ in MEMORY_COLUMNS)
        self.conn.execute(
            f"INSERT INTO memories({cols}) VALUES({marks})",
            tuple(values[c] for c in MEMORY_COLUMNS),
        )

    def update_memory_columns(self, memory_id: str, fields: dict) -> None:
        allowed = set(MEMORY_COLUMNS) - {"id"}
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"unexpected memory columns: {sorted(bad)}")
        if not fields:
            return
        assignments = ", ".join(f"{name}=?" for name in fields)
        self.conn.execute(
            f"UPDATE memories SET {assignments} WHERE id=?",
            (*fields.values(), memory_id),
        )

    def delete_memory(self, memory_id: str) -> bool:
        cur = self.conn.execute("DELETE FROM memories WHERE id=?", (memory_id,))
        return cur.rowcount > 0

    def soft_delete_memory(self, memory_id: str, updated_at: str) -> bool:
        cur = self.conn.execute(
            "UPDATE memories SET status='deleted', updated_at=? WHERE id=? AND status <> 'deleted'",
            (updated_at, memory_id),
        )
        return cur.rowcount > 0

    def log_write(self, at: str, action: str, memory_id: str | None, details: dict) -> None:
        self.conn.execute(
            "INSERT INTO write_log(at,action,memory_id,details_json) VALUES(?,?,?,?)",
            (
                at,
                action,
                memory_id,
                json.dumps(details, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
            ),
        )

    # ---- distill idempotency ledger -------------------------------------
    def begin_distill_batch(self, batch_id: str, now: str) -> sqlite3.Row:
        """Return the batch row, inserting a 'running' row when it is new."""
        with self.transaction():
            self.conn.execute(
                "INSERT OR IGNORE INTO distill_batches(batch_id,state,created_at,updated_at) "
                "VALUES(?,'running',?,?)",
                (batch_id, now, now),
            )
            return self.conn.execute(
                "SELECT * FROM distill_batches WHERE batch_id=?", (batch_id,)
            ).fetchone()

    def get_distill_batch(self, batch_id: str) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM distill_batches WHERE batch_id=?", (batch_id,)
        ).fetchone()

    # ---- cross-process distill lease -------------------------------------
    def acquire_distill_lease(
        self,
        batch_id: str,
        owner: str,
        ttl_seconds: float,
        now: float | None = None,
    ) -> dict:
        """Atomically check the ledger and take the batch lease if it is free.

        The whole check-and-take runs inside one BEGIN IMMEDIATE transaction, so
        two connections (any process) cannot both win. Returns one of:
          {"status": "acquired", "owner", "lease_until"}
          {"status": "done", "result_json"}            (batch already finished)
          {"status": "busy", "owner", "lease_until", "retry_after_ms"}
        A lease held by another owner is only respected while lease_until is in
        the future; an expired row is overwritten (crashed owner takeover).
        """
        now_ts = time.time() if now is None else float(now)
        with self.transaction():
            batch = self.conn.execute(
                "SELECT state,result_json FROM distill_batches WHERE batch_id=?",
                (batch_id,),
            ).fetchone()
            if batch is not None and batch["state"] == "done":
                return {"status": "done", "result_json": batch["result_json"]}
            row = self.conn.execute(
                "SELECT owner,lease_until FROM distill_leases WHERE batch_id=?",
                (batch_id,),
            ).fetchone()
            if row is not None and row["owner"] != owner and float(row["lease_until"]) > now_ts:
                remaining_ms = (float(row["lease_until"]) - now_ts) * 1000.0
                return {
                    "status": "busy",
                    "owner": str(row["owner"]),
                    "lease_until": float(row["lease_until"]),
                    "retry_after_ms": max(1, int(math.ceil(remaining_ms))),
                }
            lease_until = now_ts + float(ttl_seconds)
            self.conn.execute(
                "INSERT INTO distill_leases(batch_id,owner,lease_until) VALUES(?,?,?) "
                "ON CONFLICT(batch_id) DO UPDATE SET owner=excluded.owner, lease_until=excluded.lease_until",
                (batch_id, owner, lease_until),
            )
            return {"status": "acquired", "owner": owner, "lease_until": lease_until}

    def renew_distill_lease(
        self,
        batch_id: str,
        owner: str,
        ttl_seconds: float,
        now: float | None = None,
    ) -> bool:
        """Extend the lease only if this owner still holds an unexpired one."""
        now_ts = time.time() if now is None else float(now)
        with self.transaction():
            cur = self.conn.execute(
                "UPDATE distill_leases SET lease_until=? "
                "WHERE batch_id=? AND owner=? AND lease_until > ?",
                (now_ts + float(ttl_seconds), batch_id, owner, now_ts),
            )
            return cur.rowcount == 1

    def release_distill_lease(self, batch_id: str, owner: str) -> bool:
        """Delete the lease row only when it still belongs to this owner."""
        with self.transaction():
            cur = self.conn.execute(
                "DELETE FROM distill_leases WHERE batch_id=? AND owner=?",
                (batch_id, owner),
            )
            return cur.rowcount > 0

    def save_distill_candidates(
        self, batch_id: str, candidates: list, dropped: int, context: dict, now: str
    ) -> None:
        """Persist the first LLM result for a running batch (never overwrite it)."""
        with self.transaction():
            cur = self.conn.execute(
                "UPDATE distill_batches SET candidates_json=?, dropped_over_limit=?, "
                "context_json=?, updated_at=? "
                "WHERE batch_id=? AND state='running' AND candidates_json IS NULL",
                (
                    json.dumps(candidates, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
                    int(dropped),
                    json.dumps(context, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
                    now,
                    batch_id,
                ),
            )
            if cur.rowcount != 1:
                raise RuntimeError("distill batch is not open for candidates")

    def get_distill_batch_items(self, batch_id: str) -> dict[int, dict]:
        out: dict[int, dict] = {}
        rows = self.conn.execute(
            "SELECT idx,outcome,memory_id,item_json FROM distill_batch_items "
            "WHERE batch_id=? ORDER BY idx",
            (batch_id,),
        ).fetchall()
        for row in rows:
            out[int(row["idx"])] = {
                "outcome": row["outcome"],
                "memory_id": row["memory_id"],
                "item": json.loads(row["item_json"]),
            }
        return out

    def insert_distill_batch_item(
        self,
        batch_id: str,
        idx: int,
        outcome: str,
        memory_id: str | None,
        item: dict,
        now: str,
    ) -> None:
        """Insert exactly one outcome per (batch_id, idx); the PK rejects duplicates.

        When called from save()'s transaction hook this is atomic with the memory
        insert and write_log row, so a crash cannot leave an unrecorded write.
        """
        self.conn.execute(
            "INSERT INTO distill_batch_items(batch_id,idx,outcome,memory_id,item_json,created_at) "
            "VALUES(?,?,?,?,?,?)",
            (
                batch_id,
                int(idx),
                outcome,
                memory_id,
                json.dumps(item, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
                now,
            ),
        )

    def finish_distill_batch(
        self, batch_id: str, result: dict, now: str, owner: str | None = None
    ) -> dict:
        """Atomically mark done + store result (+ drop our lease); return the stored result.

        With ``owner`` the finalize doubles as a fencing check: if the lease is
        gone or now belongs to someone else, nothing is written and
        ``DistillLeaseLost`` is raised.
        """
        payload = json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        with self.transaction():
            if owner is not None:
                lease = self.conn.execute(
                    "SELECT owner FROM distill_leases WHERE batch_id=?", (batch_id,)
                ).fetchone()
                if lease is None or lease["owner"] != owner:
                    raise DistillLeaseLost(
                        f"distill lease for batch {batch_id} is not held by this owner"
                    )
            self.conn.execute(
                "UPDATE distill_batches SET state='done', result_json=?, updated_at=? "
                "WHERE batch_id=? AND state='running'",
                (payload, now, batch_id),
            )
            if owner is not None:
                self.conn.execute(
                    "DELETE FROM distill_leases WHERE batch_id=? AND owner=?",
                    (batch_id, owner),
                )
            row = self.conn.execute(
                "SELECT state,result_json FROM distill_batches WHERE batch_id=?", (batch_id,)
            ).fetchone()
        if row is None or row["state"] != "done" or not row["result_json"]:
            raise RuntimeError("distill batch could not be finalized")
        return json.loads(row["result_json"])

    def close(self) -> None:
        self.conn.close()
