"""Offline tests for the cross-process distill lease (distill_leases table).

Two independent Store connections (separate SQLite connections, one per thread)
simulate the CLI and the worker; a real multi-process test drives the same
acquire primitive from several OS processes. Fake embedder + local mock HTTP
LLM only: no network, no GPU, no production DB.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_gate_distill import DUMMY_KEY, FakeEmbedder, MockLLM  # noqa: E402
import dsh_memory.distill as distill_mod  # noqa: E402
from dsh_memory.service import MemoryService  # noqa: E402
from dsh_memory.storage import DistillLeaseLost, Store  # noqa: E402
import tools.distill_pending as dp  # noqa: E402

C0 = "项目代号蓝鲸，交付目标是离线记忆插件。"
C1 = "交付报告需要附上完整的离线测试结果。"
C2 = "管理员要求把发布说明压缩成一页纸。"

# Child process for the real-OS-process contention test: wait for a common
# start instant, try to take the lease once, report the outcome as one JSON line.
# The winner does NOT release: it exits holding the lease (hard-crash analogue).
_CHILD = r"""
import json, sys, time
sys.path.insert(0, sys.argv[1])
from dsh_memory.storage import Store
db, bid, owner, start_at, ttl = sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]), float(sys.argv[6])
store = Store(db)
while time.time() < start_at:
    time.sleep(0.002)
res = store.acquire_distill_lease(bid, owner, ttl)
print(json.dumps({"owner": owner, "status": res.get("status"), "lease_until": res.get("lease_until")}), flush=True)
store.close()
"""


class DistillLeaseBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="dsh-memory-lease-")
        self.db_path = Path(self.tmp.name) / "memory.db"
        self.store = Store(self.db_path)
        self._stores: list[Store] = [self.store]
        self.embedder = FakeEmbedder()
        self.llm = MockLLM()
        self.env_patch = mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": DUMMY_KEY})
        self.env_patch.start()

    def tearDown(self) -> None:
        self.env_patch.stop()
        self.llm.close()
        for store in self._stores:
            try:
                store.close()
            except Exception:
                pass
        self.tmp.cleanup()

    def _turns(self):
        return [
            {"session_id": "sess-lease", "turn": 1, "user": "用户原文：这个项目以后叫蓝鲸，交付离线插件。", "assistant": "好的，记下了。"},
            {"session_id": "sess-lease", "turn": 2, "user": "用户原文：测试报告要短一点。", "assistant": "明白。"},
        ]

    def _memories(self, *items):
        return [
            {"content": content, "kind": kind, "tags": tags, "mtype": "fact"}
            for content, kind, tags in items
        ]

    def _service(self, embedder=None, **llm_overrides) -> MemoryService:
        """A second, independent connection + service (the other process)."""
        store = Store(self.db_path)
        self._stores.append(store)
        cfg = {"model": "deepseek-chat", "base_url": self.llm.url, "timeout": 3, "max_items": 10}
        cfg.update(llm_overrides)
        return MemoryService(store, embedder or FakeEmbedder(), cfg)

    def _count(self, sql: str, params=()) -> int:
        return int(self.store.conn.execute(sql, params).fetchone()[0])

    def _lease_row(self, batch_id: str):
        return self.store.conn.execute(
            "SELECT owner, lease_until FROM distill_leases WHERE batch_id=?", (batch_id,)
        ).fetchone()

    def _seed_running_batch(self, bid: str, candidates: list, ctx: dict) -> None:
        with self.store.transaction():
            self.store.conn.execute(
                "INSERT INTO distill_batches(batch_id,state,candidates_json,dropped_over_limit,"
                "context_json,result_json,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
                (
                    bid,
                    "running",
                    json.dumps(candidates, ensure_ascii=False, separators=(",", ":")),
                    0,
                    json.dumps(ctx, ensure_ascii=False, separators=(",", ":")),
                    None,
                    "2026-12-26T00:00:00.000+00:00",
                    "2026-12-26T00:00:00.000+00:00",
                ),
            )


class DistillCrossProcessLockTests(DistillLeaseBase):
    # ---- A holds the lease in flight, B gets busy, then B hits the done cache
    def test_busy_while_other_connection_is_in_llm_then_done_cache(self) -> None:
        bid = "bat_lease_busy_done"
        self.llm.memories = self._memories((C0, "work", ["a"]))
        entered = threading.Event()
        release = threading.Event()
        real = distill_mod.chat_completion
        state = {"n": 0}
        lock = threading.Lock()

        def gated(**kwargs):
            with lock:
                state["n"] += 1
                first = state["n"] == 1
            if first:
                entered.set()
                if not release.wait(15):
                    raise RuntimeError("test never released the first LLM call")
            return real(**kwargs)

        a_result: dict = {}
        a_error: dict = {}

        def run_a() -> None:
            store_a = Store(self.db_path)
            try:
                svc_a = MemoryService(
                    store_a,
                    FakeEmbedder(),
                    {"model": "deepseek-chat", "base_url": self.llm.url, "timeout": 3, "max_items": 10},
                )
                result = svc_a.distill(self._turns(), batch_id=bid)
                a_result.update(result)
            except BaseException as exc:  # pragma: no cover - surfaced by assertions
                a_error["exc"] = exc
            finally:
                store_a.close()

        with mock.patch.object(distill_mod, "chat_completion", side_effect=gated):
            thread = threading.Thread(target=run_a, name="distill-A")
            thread.start()
            self.assertTrue(entered.wait(15), "A never reached the LLM call")
            # A is inside the paid HTTP call, holding the lease.
            lease = self._lease_row(bid)
            self.assertIsNotNone(lease, "A must hold a lease while calling the LLM")
            owner_a = lease["owner"]
            self.assertGreater(lease["lease_until"], time.time())
            self.assertEqual(state["n"], 1, "A is inside its LLM call")
            self.addCleanup(release.set)

            svc_b = self._service()
            started = time.perf_counter()
            busy = svc_b.distill(self._turns(), batch_id=bid)
            elapsed = time.perf_counter() - started

            self.assertEqual(busy["status"], "busy", busy)
            self.assertEqual(busy["batch_id"], bid)
            self.assertEqual(busy["error"], None)
            self.assertEqual(busy["saved"], [])
            self.assertEqual(busy["rejected"], [])
            self.assertIsInstance(busy["retry_after_ms"], int)
            self.assertGreater(busy["retry_after_ms"], 0)
            self.assertLess(elapsed, 2.0, "busy must return immediately, not wait for A")
            self.assertEqual(state["n"], 1, "busy must not call the LLM")
            # B wrote nothing and did not disturb A's lease or the ledger.
            lease2 = self._lease_row(bid)
            self.assertEqual(lease2["owner"], owner_a)
            self.assertEqual(lease2["lease_until"], lease["lease_until"])
            row = self.store.get_distill_batch(bid)
            self.assertEqual(row["state"], "running")
            self.assertIsNone(row["candidates_json"])
            self.assertIsNone(row["result_json"])
            self.assertEqual(self._count("SELECT COUNT(*) FROM distill_batch_items"), 0)
            self.assertEqual(self._count("SELECT COUNT(*) FROM memories"), 0)
            self.assertEqual(self._count("SELECT COUNT(*) FROM write_log"), 0)

            release.set()
            thread.join(15)
            self.assertFalse(thread.is_alive())
            self.assertNotIn("exc", a_error)
            self.assertEqual(a_result.get("status"), "done", a_result)
            self.assertEqual(len(a_result["saved"]), 1)
            self.assertEqual(len(self.llm.requests), 1)
            self.assertIsNone(self._lease_row(bid), "finish must release the lease in its transaction")
            self.assertEqual(self.store.get_distill_batch(bid)["state"], "done")

        # B retries after A finished: cached done result, no LLM, no new lease.
        cached = svc_b.distill(self._turns(), batch_id=bid)
        self.assertEqual(cached, a_result)
        self.assertEqual(len(self.llm.requests), 1, "done cache must not call the LLM")
        self.assertEqual(self._count("SELECT COUNT(*) FROM memories"), 1)
        self.assertIsNone(self._lease_row(bid))

        # Even with a foreign live lease row sitting on a done batch, the done
        # cache wins and that row is left untouched (done never takes the lock).
        with self.store.transaction():
            self.store.conn.execute(
                "INSERT INTO distill_leases(batch_id,owner,lease_until) VALUES(?,?,?)",
                (bid, "foreign-owner", time.time() + 999.0),
            )
        cached2 = self._service().distill(self._turns(), batch_id=bid)
        self.assertEqual(cached2, a_result)
        self.assertEqual(len(self.llm.requests), 1)
        self.assertEqual(self._lease_row(bid)["owner"], "foreign-owner")
        with self.store.transaction():
            self.store.conn.execute("DELETE FROM distill_leases WHERE batch_id=?", (bid,))

    # ---- expired lease of a crashed owner is taken over; stored candidates reused
    def test_expired_lease_is_taken_over_and_resumes_without_llm(self) -> None:
        bid = "bat_lease_expired_resume"
        candidates = [
            {"index": 0, "invalid": False, "content": C0, "kind": "work", "tags": ["seed0"], "mtype": "fact"},
            {"index": 1, "invalid": False, "content": C1, "kind": "work", "tags": ["seed1"], "mtype": "fact"},
            {"index": 2, "invalid": False, "content": C2, "kind": "mixed", "tags": ["seed2"], "mtype": "note"},
        ]
        ctx = {
            "model": "deepseek-chat",
            "llm_ms": 12.5,
            "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
            "source_at": "2026-12-26T00:00:00.000+00:00",
            "max_items": 10,
        }
        self._seed_running_batch(bid, candidates, ctx)
        item0 = {"index": 0, "reason": "seed_rejected", "detail": "decided before the crash"}
        self.store.insert_distill_batch_item(bid, 0, "rejected", None, item0, "t")
        with self.store.transaction():
            self.store.conn.execute(
                "INSERT INTO distill_leases(batch_id,owner,lease_until) VALUES(?,?,?)",
                (bid, "dead-owner", time.time() - 5.0),
            )

        svc = self._service()
        result = svc.distill(self._turns(), batch_id=bid)

        self.assertEqual(result["status"], "done", result)
        self.assertEqual(len(self.llm.requests), 0, "persisted candidates must be reused, no LLM call")
        self.assertEqual([r["index"] for r in result["rejected"]], [0])
        self.assertEqual([s["index"] for s in result["saved"]], [1, 2])
        self.assertEqual(self._count("SELECT COUNT(*) FROM memories"), 2)
        self.assertEqual(self._count("SELECT COUNT(*) FROM distill_batch_items"), 3)
        self.assertIsNone(self._lease_row(bid), "takeover owner releases on finish")
        ledger = self.store.get_distill_batch(bid)
        self.assertEqual(ledger["state"], "done")
        self.assertEqual(json.loads(ledger["result_json"]), result)

        # A live foreign lease on the same (running) batch is respected instead.
        bid2 = "bat_lease_live_foreign"
        self._seed_running_batch(bid2, candidates[:1], ctx)
        with self.store.transaction():
            self.store.conn.execute(
                "INSERT INTO distill_leases(batch_id,owner,lease_until) VALUES(?,?,?)",
                (bid2, "live-owner", time.time() + 60.0),
            )
        busy = self._service().distill(self._turns(), batch_id=bid2)
        self.assertEqual(busy["status"], "busy", busy)
        self.assertEqual(len(self.llm.requests), 0)
        self.assertEqual(self._lease_row(bid2)["owner"], "live-owner")
        self.assertEqual(self.store.get_distill_batch(bid2)["state"], "running")
        self.assertEqual(self._count("SELECT COUNT(*) FROM memories"), 2)

    # ---- TTL really expires during a stalled LLM call; stale owner aborts
    def test_stalled_owner_loses_expired_lease_and_aborts_without_writing(self) -> None:
        bid = "bat_lease_ttl_takeover"
        self.llm.memories = self._memories((C0, "work", ["a"]))
        entered = threading.Event()
        release = threading.Event()
        real = distill_mod.chat_completion
        state = {"n": 0}
        lock = threading.Lock()

        def gated(**kwargs):
            with lock:
                state["n"] += 1
                first = state["n"] == 1
            if first:
                entered.set()
                if not release.wait(20):
                    raise RuntimeError("test never released A's LLM call")
            return real(**kwargs)

        a_result: dict = {}
        a_error: dict = {}

        def run_a() -> None:
            store_a = Store(self.db_path)
            try:
                svc_a = MemoryService(
                    store_a,
                    FakeEmbedder(),
                    {
                        "model": "deepseek-chat",
                        "base_url": self.llm.url,
                        "timeout": 2,
                        "max_items": 10,
                        "lease_ttl": 0.3,
                    },
                )
                a_result.update(svc_a.distill(self._turns(), batch_id=bid))
            except BaseException as exc:  # pragma: no cover
                a_error["exc"] = exc
            finally:
                store_a.close()

        with mock.patch.object(distill_mod, "chat_completion", side_effect=gated):
            thread = threading.Thread(target=run_a, name="distill-A-stalled")
            thread.start()
            self.assertTrue(entered.wait(15), "A never reached the LLM call")
            lease = self._lease_row(bid)
            self.assertIsNotNone(lease)
            self.assertLess(lease["lease_until"] - time.time(), 0.3)
            # Let A's short TTL run out while it is stuck inside the HTTP call.
            deadline = lease["lease_until"] + 0.08
            while time.time() < deadline:
                time.sleep(0.01)

            svc_b = self._service()  # default TTL (timeout-derived)
            b_result = svc_b.distill(self._turns(), batch_id=bid)
            self.assertEqual(b_result["status"], "done", b_result)
            self.assertEqual(state["n"], 2, "B had to call the LLM for itself after taking over")
            self.assertEqual(self._count("SELECT COUNT(*) FROM memories"), 1)
            self.assertEqual(self._lease_row(bid), None, "B finished and released its lease")

            release.set()
            thread.join(20)
            self.assertFalse(thread.is_alive())
            self.assertNotIn("exc", a_error)
            self.assertEqual(a_result.get("status"), "failed", a_result)
            self.assertEqual(a_result["error"]["code"], "distill_lease_lost")
            self.assertTrue(a_result["error"]["retryable"])
            # A wrote nothing after losing the lease: B's result stands untouched.
            self.assertEqual(self._count("SELECT COUNT(*) FROM memories"), 1)
            self.assertEqual(self._count("SELECT COUNT(*) FROM distill_batch_items"), 1)
            self.assertEqual(self._count("SELECT COUNT(*) FROM write_log"), 1)
            ledger = self.store.get_distill_batch(bid)
            self.assertEqual(ledger["state"], "done")
            self.assertEqual(json.loads(ledger["result_json"]), b_result)
            self.assertIsNone(self._lease_row(bid))

    # ---- any exception releases the lease in finally
    def test_unexpected_exception_releases_lease(self) -> None:
        bid = "bat_lease_exception"
        svc = self._service()
        with mock.patch.object(distill_mod, "chat_completion", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                svc.distill(self._turns(), batch_id=bid)
        self.assertIsNone(self._lease_row(bid), "lease must be released on unexpected exception")
        self.assertEqual(self.store.get_distill_batch(bid)["state"], "running")
        self.assertEqual(self._count("SELECT COUNT(*) FROM memories"), 0)

        # Another connection is not blocked and can retry right away.
        self.llm.memories = self._memories((C0, "work", ["a"]))
        retried = self._service().distill(self._turns(), batch_id=bid)
        self.assertEqual(retried["status"], "done", retried)
        self.assertEqual(len(self.llm.requests), 1)
        self.assertEqual(self._count("SELECT COUNT(*) FROM memories"), 1)
        self.assertIsNone(self._lease_row(bid))

    def test_handled_failure_result_also_releases_lease(self) -> None:
        bid = "bat_lease_handled_failure"
        self.llm.mode = "http500"
        svc = self._service()
        failed = svc.distill(self._turns(), batch_id=bid)
        self.assertEqual(failed["status"], "failed", failed)
        self.assertEqual(failed["error"]["code"], "llm_http_error")
        self.assertEqual(len(self.llm.requests), 1)
        self.assertIsNone(self._lease_row(bid), "failed result path must release the lease")
        ledger = self.store.get_distill_batch(bid)
        self.assertEqual(ledger["state"], "running")
        self.assertIsNone(ledger["candidates_json"])

        # Mid-batch failure (gate raises) releases too; the retry resumes without a second LLM call.
        bid2 = "bat_lease_midbatch_failure"
        self.llm.mode = "ok"
        self.llm.memories = self._memories((C0, "work", []), (C1, "work", []))
        svc2 = self._service()
        original_gate = svc2.gate_save
        calls = {"n": 0}

        def flaky_gate(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("simulated crash between candidates")
            return original_gate(*args, **kwargs)

        svc2.gate_save = flaky_gate
        partial = svc2.distill(self._turns(), batch_id=bid2)
        self.assertEqual(partial["status"], "partial", partial)
        self.assertIsNone(self._lease_row(bid2), "partial failure path must release the lease")
        done = self._service().distill(self._turns(), batch_id=bid2)
        self.assertEqual(done["status"], "done", done)
        self.assertEqual(len(self.llm.requests), 2, "one LLM call for bid2; resume reuses candidates")
        self.assertIsNone(self._lease_row(bid2))

    # ---- ownership checks on renew / release / finalize
    def test_only_owner_can_renew_release_or_finalize(self) -> None:
        bid = "bat_lease_owner_check"
        with self.store.transaction():
            self.store.conn.execute(
                "INSERT INTO distill_batches(batch_id,state,created_at,updated_at) VALUES(?,'running','t','t')",
                (bid,),
            )
        got = self.store.acquire_distill_lease(bid, "owner-A", 30.0)
        self.assertEqual(got["status"], "acquired")
        until0 = got["lease_until"]
        self.assertGreater(until0, time.time() + 20.0)

        # Non-owner cannot renew, release, or finalize; nothing changes.
        self.assertFalse(self.store.renew_distill_lease(bid, "owner-B", 99.0))
        self.assertFalse(self.store.release_distill_lease(bid, "owner-B"))
        row = self._lease_row(bid)
        self.assertEqual(row["owner"], "owner-A")
        self.assertEqual(row["lease_until"], until0)
        with self.assertRaises(DistillLeaseLost):
            self.store.finish_distill_batch(bid, {"status": "done"}, "t", owner="owner-B")
        self.assertEqual(self.store.get_distill_batch(bid)["state"], "running")
        self.assertIsNone(self.store.get_distill_batch(bid)["result_json"])
        self.assertEqual(self._lease_row(bid)["owner"], "owner-A")

        # Another owner is refused (busy) while the lease is live.
        again = self.store.acquire_distill_lease(bid, "owner-B", 30.0)
        self.assertEqual(again["status"], "busy")
        self.assertGreater(again["retry_after_ms"], 0)
        self.assertLessEqual(again["retry_after_ms"], 30000)
        self.assertEqual(self._lease_row(bid)["owner"], "owner-A")

        # The owner can renew; expiry moves forward.
        self.assertTrue(self.store.renew_distill_lease(bid, "owner-A", 45.0))
        row = self._lease_row(bid)
        self.assertEqual(row["owner"], "owner-A")
        self.assertGreater(row["lease_until"], time.time() + 40.0)

        # Past expiry the old owner can no longer renew; another owner takes over.
        future = time.time() + 100.0
        self.assertFalse(self.store.renew_distill_lease(bid, "owner-A", 45.0, now=future))
        taken = self.store.acquire_distill_lease(bid, "owner-B", 30.0, now=future)
        self.assertEqual(taken["status"], "acquired")
        self.assertEqual(self._lease_row(bid)["owner"], "owner-B")

        # Stale owner cannot finalize, and its release must not delete B's lease.
        with self.assertRaises(DistillLeaseLost):
            self.store.finish_distill_batch(bid, {"status": "stale"}, "t", owner="owner-A")
        self.assertFalse(self.store.release_distill_lease(bid, "owner-A"))
        self.assertEqual(self._lease_row(bid)["owner"], "owner-B")
        self.assertEqual(self.store.get_distill_batch(bid)["state"], "running")

        self.assertTrue(self.store.release_distill_lease(bid, "owner-B"))
        self.assertIsNone(self._lease_row(bid))

        # Fresh lease by B, then B finalizes: done + lease deleted in one transaction.
        self.assertEqual(self.store.acquire_distill_lease(bid, "owner-B", 30.0)["status"], "acquired")
        done = self.store.finish_distill_batch(bid, {"status": "done"}, "t", owner="owner-B")
        self.assertEqual(done, {"status": "done"})
        self.assertEqual(self.store.get_distill_batch(bid)["state"], "done")
        self.assertIsNone(self._lease_row(bid))

    # ---- leases are per batch_id; holding another batch does not block this one
    def test_leases_are_per_batch_and_busy_is_only_for_the_same_batch(self) -> None:
        self.llm.memories = self._memories((C0, "work", []))
        self.assertEqual(
            self.store.acquire_distill_lease("bat_other_held", "someone-else", 60.0)["status"], "acquired"
        )
        result = self._service().distill(self._turns(), batch_id="bat_lease_free_batch")
        self.assertEqual(result["status"], "done", result)
        self.assertEqual(len(self.llm.requests), 1)
        self.assertIsNone(self._lease_row("bat_lease_free_batch"))
        self.assertEqual(self._lease_row("bat_other_held")["owner"], "someone-else")
        busy = self._service().distill(self._turns(), batch_id="bat_other_held")
        self.assertEqual(busy["status"], "busy", busy)
        self.assertEqual(len(self.llm.requests), 1)
        self.assertEqual(self._count("SELECT COUNT(*) FROM memories"), 1)

    # ---- TTL derivation: default covers LLM timeout + writes; explicit override accepted
    def test_lease_ttl_default_is_timeout_plus_safety_margin(self) -> None:
        svc = self._service(timeout=3)
        self.assertEqual(svc.llm["timeout"], 3.0)
        self.assertIsNone(svc.llm["lease_ttl"])
        got = self.store.acquire_distill_lease("bat_ttl_probe", "owner-A", max(3.0, 60.0) + 60.0)
        self.assertEqual(got["status"], "acquired")
        self.assertAlmostEqual(got["lease_until"] - time.time(), 120.0, delta=2.0)
        self.assertTrue(self.store.release_distill_lease("bat_ttl_probe", "owner-A"))

    # ---- real OS processes racing on the same batch lease
    def test_real_processes_race_for_the_same_batch_only_one_wins_and_crash_lease_expires(self) -> None:
        bid = "bat_lease_multiprocess"
        owners = [f"proc-{i}" for i in range(5)]
        start_at = time.time() + 2.0
        ttl = 5.0
        procs = []
        for owner in owners:
            procs.append(
                (
                    owner,
                    subprocess.Popen(
                        [sys.executable, "-c", _CHILD, str(ROOT), str(self.db_path), bid, owner, repr(start_at), repr(ttl)],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        encoding="utf-8",
                    ),
                )
            )
        outcomes = []
        for owner, proc in procs:
            out, err = proc.communicate(timeout=40)
            self.assertEqual(proc.returncode, 0, f"child {owner} failed: {err}")
            lines = [line for line in out.splitlines() if line.strip()]
            self.assertEqual(len(lines), 1, f"unexpected child output: {out!r} / {err}")
            outcomes.append(json.loads(lines[0]))

        winners = [o for o in outcomes if o["status"] == "acquired"]
        losers = [o for o in outcomes if o["status"] == "busy"]
        self.assertEqual(len(winners), 1, outcomes)
        self.assertEqual(len(losers), 4, outcomes)
        self.assertEqual(sorted(o["owner"] for o in outcomes), sorted(owners))

        # The winner exited without releasing: the row survives as a crash leftover.
        row = self._lease_row(bid)
        self.assertIsNotNone(row)
        self.assertEqual(row["owner"], winners[0]["owner"])
        self.assertAlmostEqual(row["lease_until"], winners[0]["lease_until"], places=6)
        self.assertGreater(row["lease_until"], time.time(), "cleanup not yet due")

        # While unexpired the crashed lease still blocks; past TTL it is taken over.
        self.assertEqual(self.store.acquire_distill_lease(bid, "late-owner", 30.0)["status"], "busy")
        taken = self.store.acquire_distill_lease(bid, "takeover-owner", 30.0, now=row["lease_until"] + 0.01)
        self.assertEqual(taken["status"], "acquired")
        self.assertEqual(self._lease_row(bid)["owner"], "takeover-owner")
        self.assertTrue(self.store.release_distill_lease(bid, "takeover-owner"))
        self.assertIsNone(self._lease_row(bid))

    # ---- CLI: busy prints a hint, keeps pending untouched, does not count as failure
    def test_cli_apply_busy_keeps_pending_then_done_cache_clears_it(self) -> None:
        pending_dir = Path(self.tmp.name) / "pending"
        audit_path = Path(self.tmp.name) / "audit.jsonl"
        pending_dir.mkdir()
        rec = {
            "schema": 1,
            "id": "sess-cli-1",
            "session_id": "sess-cli",
            "turn": 1,
            "completed_at": "2026-12-26T00:00:00.000Z",
            "user_text": "用户原文：这个项目叫蓝鲸。",
            "assistant_text": "好的，记下了。",
            "state": "pending",
            "attempts": 0,
            "batch_id": None,
            "last_error": None,
            "next_retry_at": None,
        }
        rec_path = pending_dir / (rec["id"] + ".json")
        rec_path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        original_text = rec_path.read_text(encoding="utf-8")
        bid = dp.batch_id_for_ids([rec["id"]])
        args = dp.build_parser().parse_args(
            [
                "--apply",
                "--pending-dir", str(pending_dir),
                "--audit-path", str(audit_path),
                "--db", str(self.db_path),
                "--llm-base-url", self.llm.url,
                "--llm-model", "deepseek-chat",
                "--batch-turns", "1",
            ]
        )

        class _Embedder(FakeEmbedder):
            def __init__(self, *a, **k):
                super().__init__()

            def wait_ready(self, timeout=None):
                return True

        real_service = MemoryService

        def run_cli():
            records, _corrupt, _stats = dp.load_pending(pending_dir, persist=False)
            started = dp.js_now_ms()
            plan = dp.build_plan(records, batch_turns=1, max_items=12, now_ms=started)
            buf = io.StringIO()
            with mock.patch.object(dp, "configure_offline_env", lambda *a, **k: None), \
                    mock.patch.object(dp, "EmbeddingService", _Embedder), \
                    mock.patch.object(dp, "MemoryService", real_service):
                with contextlib.redirect_stdout(buf):
                    code = dp.run_apply(
                        args, records, plan,
                        audit_fn=lambda r: dp.audit_path_append(audit_path, r),
                        run_started_ms=started,
                    )
            return code, buf.getvalue(), records

        # Another process (the worker) holds the lease for this batch.
        self.assertEqual(self.store.acquire_distill_lease(bid, "worker-process", 60.0)["status"], "acquired")
        code, out, records = run_cli()
        self.assertEqual(code, 0, "busy is not a failure: " + out)
        self.assertIn("busy", out)
        self.assertIn("被另一个进程持有", out)
        self.assertIn("pending 保留、不计失败", out)
        self.assertEqual(self.llm.requests, [], "busy CLI must not call the LLM")
        self.assertEqual(self._count("SELECT COUNT(*) FROM memories"), 0)
        self.assertEqual(self._lease_row(bid)["owner"], "worker-process", "busy CLI leaves the lease alone")
        self.assertEqual(rec_path.read_text(encoding="utf-8"), original_text, "pending file untouched on busy")
        self.assertEqual(records[rec["id"]]["state"], "pending")
        self.assertEqual(records[rec["id"]]["attempts"], 0)
        self.assertIsNone(records[rec["id"]].get("last_error"))
        audit = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual([(a["kind"], a["event"]) for a in audit], [("distill", "busy")])
        self.assertEqual(audit[0]["batchId"], bid)
        self.assertGreater(audit[0]["retryAfterMs"], 59000)
        self.assertLessEqual(audit[0]["retryAfterMs"], 60000)

        # The holder finishes the batch; a later CLI run hits the done cache and only clears pending.
        self.llm.memories = self._memories((C0, "work", []))
        turns = [{"session_id": "sess-cli", "turn": 1, "user": "用户原文：这个项目叫蓝鲸。", "assistant": "好的，记下了。"}]
        holder = self.store.conn.execute("DELETE FROM distill_leases WHERE batch_id=? AND owner=?", (bid, "worker-process"))
        self.assertEqual(holder.rowcount, 1)
        holder_result = self._service().distill(turns, batch_id=bid)
        self.assertEqual(holder_result["status"], "done", holder_result)
        self.assertEqual(len(self.llm.requests), 1)
        code2, out2, records2 = run_cli()
        self.assertEqual(code2, 0, out2)
        self.assertEqual(len(self.llm.requests), 1, "done cache: no second LLM call")
        self.assertEqual(self._count("SELECT COUNT(*) FROM memories"), 1)
        self.assertEqual(records2, {}, "done removed the pending record from memory")
        self.assertFalse(rec_path.exists(), "done removed the pending file")
        self.assertIsNone(self._lease_row(bid))
        audit2 = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual([(a["event"], a.get("status")) for a in audit2], [("busy", "busy"), ("result", "done")])

    def test_cli_apply_does_not_retry_a_busy_batch_in_the_same_run(self) -> None:
        pending_dir = Path(self.tmp.name) / "pending"
        audit_path = Path(self.tmp.name) / "audit.jsonl"
        pending_dir.mkdir()
        for turn in (1, 2):
            rid = f"sess-cli-b{turn}"
            (pending_dir / (rid + ".json")).write_text(
                json.dumps(
                    {
                        "schema": 1, "id": rid, "session_id": "sess-cli-b", "turn": turn,
                        "completed_at": f"2026-12-26T00:00:0{turn}.000Z",
                        "user_text": "用户原文：随便聊聊。", "assistant_text": "好的。",
                        "state": "pending", "attempts": 0, "batch_id": None,
                        "last_error": None, "next_retry_at": None,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        args = dp.build_parser().parse_args(
            [
                "--apply", "--pending-dir", str(pending_dir), "--audit-path", str(audit_path),
                "--db", str(self.db_path), "--batch-turns", "1",
            ]
        )
        calls: list[str] = []

        class _Embedder(FakeEmbedder):
            def __init__(self, *a, **k):
                super().__init__()

            def wait_ready(self, timeout=None):
                return True

        class _BusyService:
            def __init__(self, store, embedder, cfg):
                pass

            def distill(self, **kwargs):
                calls.append(kwargs["batch_id"])
                return {"status": "busy", "batch_id": kwargs["batch_id"], "retry_after_ms": 250}

        records, _corrupt, _stats = dp.load_pending(pending_dir, persist=False)
        started = dp.js_now_ms()
        plan = dp.build_plan(records, batch_turns=1, max_items=12, now_ms=started)
        self.assertEqual(len(plan), 2)
        buf = io.StringIO()
        with mock.patch.object(dp, "configure_offline_env", lambda *a, **k: None), \
                mock.patch.object(dp, "EmbeddingService", _Embedder), \
                mock.patch.object(dp, "MemoryService", _BusyService):
            with contextlib.redirect_stdout(buf):
                code = dp.run_apply(
                    args, records, plan,
                    audit_fn=lambda r: dp.audit_path_append(audit_path, r),
                    run_started_ms=started,
                )
        out = buf.getvalue()
        self.assertEqual(code, 0, out)
        # Each busy batch is tried once per run (no immediate re-selection), with its own batch_id.
        self.assertEqual(len(calls), 2, out)
        self.assertEqual(len(set(calls)), 2)
        self.assertEqual(set(calls), {dp.batch_id_for_ids(["sess-cli-b1"]), dp.batch_id_for_ids(["sess-cli-b2"])})
        for turn in (1, 2):
            on_disk = json.loads((pending_dir / f"sess-cli-b{turn}.json").read_text(encoding="utf-8"))
            self.assertEqual(on_disk["state"], "pending")
            self.assertEqual(on_disk["attempts"], 0)
            self.assertIsNone(on_disk["last_error"])
            self.assertIsNone(on_disk["next_retry_at"])
        self.assertIn("busy 跳过 2 批", out)
        self.assertIn("failed 0", out)
        audit = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual([(a["event"], a["retryAfterMs"]) for a in audit], [("busy", 250), ("busy", 250)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
