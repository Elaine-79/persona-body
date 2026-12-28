"""Offline tests for distill batch idempotency (persistent ledger + resume).

Uses the fake embedder and local mock HTTP LLM from test_gate_distill; no
network, no GPU, no production DB.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_gate_distill import DUMMY_KEY, FakeEmbedder, MockLLM  # noqa: E402
from tools.distill_pending import batch_id_for_ids  # noqa: E402
from dsh_memory.service import MemoryService  # noqa: E402
from dsh_memory.storage import Store  # noqa: E402

C0 = "项目代号蓝鲸，交付目标是离线记忆插件。"
C1 = "交付报告需要附上完整的离线测试结果。"
C2 = "管理员要求把发布说明压缩成一页纸。"


class DistillIdempotencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="dsh-memory-idem-")
        self.db_path = Path(self.tmp.name) / "memory.db"
        self.store = Store(self.db_path)
        self.embedder = FakeEmbedder()
        self.llm = MockLLM()
        self.service = MemoryService(
            self.store,
            self.embedder,
            {"model": "deepseek-chat", "base_url": self.llm.url, "timeout": 3, "max_items": 10},
        )
        self.env_patch = mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": DUMMY_KEY})
        self.env_patch.start()

    def tearDown(self) -> None:
        self.env_patch.stop()
        self.llm.close()
        self.store.close()
        self.tmp.cleanup()

    def _turns(self):
        return [
            {"session_id": "sess-idem", "turn": 1, "user": "用户原文：这个项目以后叫蓝鲸，交付离线插件。", "assistant": "好的，记下了。"},
            {"session_id": "sess-idem", "turn": 2, "user": "用户原文：测试报告要短一点。", "assistant": "明白。"},
        ]

    def _memories(self, *items):
        return [
            {"content": content, "kind": kind, "tags": tags, "mtype": "fact"}
            for content, kind, tags in items
        ]

    def _ledger(self, batch_id: str):
        return self.store.get_distill_batch(batch_id)

    def _write_log_count(self) -> int:
        return int(self.store.conn.execute("SELECT COUNT(*) FROM write_log").fetchone()[0])

    def _item_count(self, batch_id: str) -> int:
        return int(
            self.store.conn.execute(
                "SELECT COUNT(*) FROM distill_batch_items WHERE batch_id=?", (batch_id,)
            ).fetchone()[0]
        )

    # ---- done cache -----------------------------------------------------
    def test_done_batch_replayed_without_llm_writes_or_embeddings(self) -> None:
        bid = "bat_test_done_1"
        self.llm.memories = self._memories((C0, "work", ["项目"]), (C1, "work", ["测试"]))

        first = self.service.distill(self._turns(), batch_id=bid)
        self.assertEqual(first["status"], "done", first)
        self.assertEqual(len(first["saved"]), 2, first)
        self.assertEqual(len(self.llm.requests), 1)
        memories_after_first = self.store.count_memories()
        write_log_after_first = self._write_log_count()
        embed_calls = self.embedder.calls
        items_after_first = self._item_count(bid)
        self.assertEqual(memories_after_first, 2)
        self.assertEqual(write_log_after_first, 2)
        self.assertEqual(items_after_first, 2)
        self.assertEqual(self._ledger(bid)["state"], "done")

        # Same batch again (even with turns reversed): exact cached result, no side effects.
        second = self.service.distill(list(reversed(self._turns())), batch_id=bid)
        self.assertEqual(second, first)
        self.assertEqual(len(self.llm.requests), 1, "no second LLM call")
        self.assertEqual(self.embedder.calls, embed_calls, "no re-embedding")
        self.assertEqual(self.store.count_memories(), memories_after_first, "no rows added")
        self.assertEqual(self._write_log_count(), write_log_after_first, "no write_log rows added")
        self.assertEqual(self._item_count(bid), items_after_first)
        self.assertEqual(self._ledger(bid)["state"], "done")

    # ---- failure semantics ---------------------------------------------
    def test_llm_failure_keeps_running_and_retry_may_call_llm_again(self) -> None:
        bid = "bat_test_fail_retry"
        self.llm.mode = "http500"
        failed = self.service.distill(self._turns(), batch_id=bid)
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["error"]["code"], "llm_http_error")
        self.assertEqual(len(self.llm.requests), 1)
        ledger = self._ledger(bid)
        self.assertEqual(ledger["state"], "running")
        self.assertIsNone(ledger["result_json"])
        self.assertIsNone(ledger["candidates_json"])
        self.assertEqual(self._item_count(bid), 0)
        self.assertEqual(self.store.count_memories(), 0)

        self.llm.mode = "ok"
        self.llm.memories = self._memories((C0, "work", ["项目"]))
        retried = self.service.distill(self._turns(), batch_id=bid)
        self.assertEqual(retried["status"], "done", retried)
        self.assertEqual(len(retried["saved"]), 1)
        self.assertEqual(len(self.llm.requests), 2, "no cached LLM result existed yet")
        self.assertEqual(self._ledger(bid)["state"], "done")
        self.assertEqual(self.store.count_memories(), 1)

        cached = self.service.distill(self._turns(), batch_id=bid)
        self.assertEqual(cached, retried)
        self.assertEqual(len(self.llm.requests), 2, "done batch never calls the LLM again")
        self.assertEqual(self.store.count_memories(), 1)

    # ---- running resume -------------------------------------------------
    def test_running_with_preseeded_item_resumes_only_missing_indexes(self) -> None:
        bid = "bat_test_seed_partial"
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
        # Simulate a previous attempt that crashed after saving candidate 0.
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
        saved0 = self.service.gate_save(
            content=C0, kind="work", tags=["seed0"], mtype="fact", source={"via": "auto", "batch_id": bid}
        )
        self.assertTrue(saved0["saved"])
        item0 = {
            "index": 0,
            "id": saved0["id"],
            "content_hash": saved0["content_hash"],
            "chars": saved0["chars"],
            "kind": "work",
            "tags": ["seed0"],
            "mtype": "fact",
        }
        self.store.insert_distill_batch_item(bid, 0, "saved", saved0["id"], item0, "t")
        self.assertEqual(self._item_count(bid), 1)

        gated: list[int] = []
        original_gate = self.service.gate_save

        def spy_gate(*args, **kwargs):
            gated.append(kwargs["_batch_item"]["index"])
            return original_gate(*args, **kwargs)

        self.service.gate_save = spy_gate
        result = self.service.distill(self._turns(), batch_id=bid)
        self.service.gate_save = original_gate

        self.assertEqual(result["status"], "done", result)
        self.assertEqual(gated, [1, 2], "index 0 must not go through gate_save again")
        self.assertEqual(len(self.llm.requests), 0, "stored candidates need no LLM call")
        self.assertEqual([s["index"] for s in result["saved"]], [0, 1, 2])
        self.assertEqual(result["saved"][0]["id"], saved0["id"], "index 0 reuses its memory id")
        self.assertEqual(result["saved"][0], item0)
        self.assertEqual(self.store.count_memories(), 3, "only indexes 1 and 2 were added")
        self.assertEqual(self._item_count(bid), 3)
        self.assertEqual(self._ledger(bid)["state"], "done")

        cached = self.service.distill(self._turns(), batch_id=bid)
        self.assertEqual(cached, result)
        self.assertEqual(self.store.count_memories(), 3)
        self.assertEqual(len(self.llm.requests), 0)

    def test_real_mid_batch_failure_resumes_without_second_llm_call(self) -> None:
        bid = "bat_test_interrupt"
        self.llm.memories = self._memories((C0, "work", []), (C1, "work", []), (C2, "mixed", []))
        original_gate = self.service.gate_save
        calls = {"n": 0}

        def flaky_gate(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("simulated crash between candidates")
            return original_gate(*args, **kwargs)

        self.service.gate_save = flaky_gate
        first = self.service.distill(self._turns(), batch_id=bid)
        self.assertEqual(first["status"], "partial", first)
        self.assertEqual(first["error"]["code"], "internal_error")
        self.assertTrue(first["error"]["retryable"])
        self.assertEqual(first["unprocessed"], 2)
        self.assertEqual([s["index"] for s in first["saved"]], [0])
        self.assertEqual(len(self.llm.requests), 1)
        ledger = self._ledger(bid)
        self.assertEqual(ledger["state"], "running")
        self.assertIsNone(ledger["result_json"])
        self.assertIsNotNone(ledger["candidates_json"])
        self.assertEqual(self._item_count(bid), 1)
        self.assertEqual(self.store.count_memories(), 1)
        self.assertEqual(self._write_log_count(), 1)

        retry_gated: list[int] = []

        def spy_gate(*args, **kwargs):
            retry_gated.append(kwargs["_batch_item"]["index"])
            return original_gate(*args, **kwargs)

        self.service.gate_save = spy_gate
        second = self.service.distill(self._turns(), batch_id=bid)
        self.service.gate_save = original_gate

        self.assertEqual(second["status"], "done", second)
        self.assertEqual(second["error"], None)
        self.assertEqual(retry_gated, [1, 2], "saved index 0 is skipped; only 1 and 2 are gated")
        self.assertEqual(len(self.llm.requests), 1, "persisted candidates avoid a second LLM call")
        self.assertEqual([s["index"] for s in second["saved"]], [0, 1, 2])
        self.assertEqual(self.store.count_memories(), 3)
        self.assertEqual(self._write_log_count(), 3)
        self.assertEqual(self._item_count(bid), 3)
        self.assertEqual(self._ledger(bid)["state"], "done")
        self.assertIsNotNone(self._ledger(bid)["result_json"])

    def test_ledger_item_failure_rolls_back_the_memory_write_atomically(self) -> None:
        bid = "bat_test_atomic"
        self.llm.memories = self._memories((C0, "work", []))
        original_insert = self.store.insert_distill_batch_item

        def broken_insert(*args, **kwargs):
            raise RuntimeError("simulated ledger insert failure")

        self.store.insert_distill_batch_item = broken_insert
        first = self.service.distill(self._turns(), batch_id=bid)
        self.store.insert_distill_batch_item = original_insert

        self.assertEqual(first["status"], "failed", first)
        self.assertEqual(first["error"]["code"], "internal_error")
        self.assertTrue(first["error"]["retryable"])
        self.assertEqual(self.store.count_memories(), 0, "memory insert rolled back with its ledger item")
        self.assertEqual(self._write_log_count(), 0, "write_log rolled back too")
        self.assertEqual(self._item_count(bid), 0)
        ledger = self._ledger(bid)
        self.assertEqual(ledger["state"], "running")
        self.assertIsNone(ledger["result_json"])
        self.assertIsNotNone(ledger["candidates_json"])
        self.assertEqual(len(self.llm.requests), 1)

        retried = self.service.distill(self._turns(), batch_id=bid)
        self.assertEqual(retried["status"], "done", retried)
        self.assertEqual(len(retried["saved"]), 1)
        self.assertEqual(len(self.llm.requests), 1, "resume reuses the stored candidates")
        self.assertEqual(self.store.count_memories(), 1)
        self.assertEqual(self._item_count(bid), 1)
        self.assertEqual(self._ledger(bid)["state"], "done")

    # ---- isolation + batch_id algorithm ---------------------------------
    def test_different_batch_ids_are_independent(self) -> None:
        bid_a = "bat_test_independent_a"
        bid_b = "bat_test_independent_b"
        self.llm.memories = self._memories((C0, "work", []))
        a = self.service.distill(self._turns(), batch_id=bid_a)
        self.assertEqual(a["status"], "done")
        self.assertEqual(len(a["saved"]), 1)

        self.llm.memories = self._memories((C1, "work", []))
        b = self.service.distill(self._turns(), batch_id=bid_b)
        self.assertEqual(b["status"], "done")
        self.assertEqual(len(b["saved"]), 1)
        self.assertNotEqual(a["saved"][0]["id"], b["saved"][0]["id"])
        self.assertEqual(len(self.llm.requests), 2, "a different batch_id is a different idempotency key")
        self.assertEqual(self.store.count_memories(), 2)
        self.assertEqual(self._ledger(bid_a)["state"], "done")
        self.assertEqual(self._ledger(bid_b)["state"], "done")
        self.assertEqual(json.loads(self._ledger(bid_a)["result_json"])["batch_id"], bid_a)
        self.assertEqual(json.loads(self._ledger(bid_b)["result_json"])["batch_id"], bid_b)

        again_a = self.service.distill(self._turns(), batch_id=bid_a)
        self.assertEqual(again_a, a)
        self.assertEqual(len(self.llm.requests), 2)
        self.assertEqual(self.store.count_memories(), 2)

    def test_batch_id_for_ids_is_deterministic_and_order_independent(self) -> None:
        expected = "bat_fa1844c2988ad15ab7b49e0ece096845"
        self.assertEqual(batch_id_for_ids(["c", "a", "b"]), expected)
        self.assertEqual(batch_id_for_ids(["b", "c", "a"]), expected)
        self.assertEqual(batch_id_for_ids(["a", "b", "c"]), expected)
        self.assertNotEqual(batch_id_for_ids(["a", "b"]), expected)
        self.assertNotEqual(batch_id_for_ids(["a", "b", "d"]), expected)
        self.assertRegex(expected, r"^bat_[0-9a-f]{32}$")


if __name__ == "__main__":
    unittest.main(verbosity=2)
