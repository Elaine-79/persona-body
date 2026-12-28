"""Offline unit tests for the write gate and the distill pipeline.

Uses a fake embedder (deterministic topic vectors) and a local mock HTTP server
standing in for the DeepSeek chat/completions endpoint. No network, no GPU, no
touching the production memory DB.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dsh_memory.distill import DistillError, find_api_key, parse_candidates  # noqa: E402
from dsh_memory.errors import ServiceError  # noqa: E402
from dsh_memory.gate import DUP_THRESHOLD, exact_hash, rule_check  # noqa: E402
from dsh_memory.service import MemoryService  # noqa: E402
from dsh_memory.storage import Store  # noqa: E402

DUMMY_KEY = "sk-test-dummy-key-1234567890"


class FakeEmbedder:
    """Topic vectors: 蓝鲸 -> e0, 静音 -> e1, 摘要 -> e2, everything else a stable unique axis."""

    def __init__(self) -> None:
        self.ready = True
        self.calls = 0

    def ensure_ready(self) -> None:
        if not self.ready:
            raise ServiceError("model_loading", "embedding model is still loading", retryable=True, status="loading")

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        self.ensure_ready()
        self.calls += 1
        rows = []
        for text in texts:
            v = np.zeros(1024, dtype=np.float32)
            if "蓝鲸" in text:
                v[0] = 1.0
            elif "静音" in text:
                v[1] = 1.0
            elif "摘要" in text:
                v[2] = 1.0
            else:
                digest = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
                v[10 + digest % 1000] = 1.0
            rows.append(v)
        return np.vstack(rows).astype(np.float32)


class MockLLM:
    def __init__(self) -> None:
        self.mode = "ok"
        self.memories: list = []
        self.requests: list[dict] = []
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._handler_class())
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}/chat/completions"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def _handler_class(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # silence test output
                pass

            def _send(self, status: int, payload: dict) -> None:
                raw = json.dumps(payload).encode("utf-8")
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except OSError:
                    pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                outer.requests.append(
                    {
                        "path": self.path,
                        "auth_scheme": (self.headers.get("Authorization") or "").split(" ")[0],
                        "auth_matches": self.headers.get("Authorization") == "Bearer " + DUMMY_KEY,
                        "model": body.get("model"),
                        "stream": body.get("stream"),
                        "response_format": body.get("response_format"),
                        "temperature": body.get("temperature"),
                        "message_roles": [m.get("role") for m in body.get("messages", [])],
                        "system_has_json_word": "JSON" in body["messages"][0]["content"],
                        "user_has_transcript": "用户原文" in body["messages"][1]["content"],
                    }
                )
                mode = outer.mode
                if mode == "hang":
                    time.sleep(1.0)
                    self._send(200, {"choices": [{"message": {"content": "{}"}}]})
                    return
                if mode == "http500":
                    self._send(500, {"error": {"message": "mock upstream exploded"}})
                    return
                if mode == "http401":
                    self._send(401, {"error": {"message": "mock auth rejected"}})
                    return
                if mode == "ok":
                    content = json.dumps({"memories": outer.memories}, ensure_ascii=False)
                elif mode == "fenced":
                    content = "```json\n" + json.dumps({"memories": outer.memories}, ensure_ascii=False) + "\n```"
                elif mode == "invalid_json":
                    content = "这不是 JSON"
                elif mode == "bad_shape":
                    content = json.dumps({"items": []})
                else:
                    content = "{}"
                self._send(200, {"choices": [{"message": {"role": "assistant", "content": content}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})

        return Handler


class GateDistillTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="dsh-memory-pytest-")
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

    # ---- rules ----------------------------------------------------------
    def test_rule_check(self) -> None:
        self.assertEqual(rule_check(""), "empty")
        self.assertEqual(rule_check("   \n\t"), "empty")
        self.assertEqual(rule_check(None), "empty")
        self.assertEqual(rule_check("嗯"), "too_short")
        self.assertEqual(rule_check("好的好的好的"), "smalltalk")
        self.assertEqual(rule_check("收到，谢谢！"), "smalltalk")
        self.assertEqual(rule_check("############"), "smalltalk")
        self.assertEqual(rule_check("长" * 2001), "too_long")
        self.assertIsNone(rule_check("静音门槛校准最终取 0.0015。"))
        self.assertIsNone(rule_check("用户偏好把测试报告写成短摘要。"))
        self.assertIsNone(rule_check("好的，记住这个约定：每次交付都要跑测试。"))

    def test_exact_hash_ignores_whitespace_only(self) -> None:
        self.assertEqual(exact_hash("a  b\n c"), exact_hash("a b c"))
        self.assertNotEqual(exact_hash("a b c"), exact_hash("a b c."))

    # ---- manual gate ----------------------------------------------------
    def test_gate_save_rule_exact_vector_and_save(self) -> None:
        short = self.service.gate_save(content="嗯", source={"via": "manual"})
        self.assertFalse(short["saved"])
        self.assertEqual(short["reason"], "too_short")

        first = self.service.gate_save(content="  项目代号蓝鲸，交付目标是离线记忆插件。  ", kind="work", tags=["项目"], source={"via": "manual", "tool": "memory_save"})
        self.assertTrue(first["saved"], first)
        self.assertTrue(first["created"])
        self.assertRegex(first["id"], r"^mem_[0-9a-f]{32}$")
        row = self.store.get_memory(first["id"])
        self.assertEqual(row["content"], "项目代号蓝鲸，交付目标是离线记忆插件。")
        self.assertEqual(row["kind"], "work")
        self.assertEqual(json.loads(row["tags_json"]), ["项目"])
        self.assertEqual(row["mtype"], "note")
        self.assertEqual(json.loads(row["source_json"])["via"], "manual")
        self.assertEqual(row["status"], "active")

        dup = self.service.gate_save(content="项目代号蓝鲸，交付目标是离线记忆插件。", source={"via": "manual"})
        self.assertFalse(dup["saved"])
        self.assertEqual(dup["reason"], "duplicate_exact")
        self.assertEqual(dup["match"], {"id": first["id"], "score": 1.0})
        spaced = self.service.gate_save(content="项目代号蓝鲸，交付目标是离线记忆插件。  ", source={"via": "manual"})
        self.assertEqual(spaced["reason"], "duplicate_exact")
        self.assertEqual(self.store.count_memories(), 1, "rejected candidates never write")

        near = self.service.gate_save(content="项目代号蓝鲸交付目标是离线记忆插件", source={"via": "manual"})
        self.assertFalse(near["saved"])
        self.assertEqual(near["reason"], "duplicate_near")
        self.assertEqual(near["match"]["id"], first["id"])
        self.assertGreaterEqual(near["match"]["score"], DUP_THRESHOLD)

        other = self.service.gate_save(content="静音门槛校准最终取 0.0015。", source={"via": "manual"})
        self.assertTrue(other["saved"], other)
        self.assertEqual(self.store.count_memories(), 2)

        # bad types still raise
        with self.assertRaises(ServiceError):
            self.service.gate_save(content="x" * 20, tags="not-a-list")

    # ---- distill --------------------------------------------------------
    def _turns(self):
        return [
            {"session_id": "sess-1", "turn": 3, "user": "用户原文：这个项目以后叫蓝鲸，交付离线插件。", "assistant": "好的，记下了。"},
            {"session_id": "sess-1", "turn": 4, "user": "用户原文：测试报告要短一点。", "assistant": "明白。"},
        ]

    def test_distill_done_with_gate_rejections_and_source(self) -> None:
        self.llm.memories = [
            {"content": "项目代号蓝鲸，交付目标是离线记忆插件。", "kind": "work", "tags": ["项目代号"], "mtype": "fact"},
            {"content": "项目代号蓝鲸，交付目标是离线记忆插件。", "kind": "work", "tags": [], "mtype": "fact"},
            {"content": "项目代号蓝鲸交付目标是离线记忆插件", "kind": "work", "tags": [], "mtype": "fact"},
            {"content": "收到，谢谢！", "kind": "life", "tags": [], "mtype": "note"},
            {"content": "嗯", "kind": "life", "tags": [], "mtype": "note"},
            {"content": "管理员偏好把测试报告写成短摘要。", "kind": "nonsense", "tags": ["偏好", "偏好", "", 7], "mtype": ""},
            "not-an-object",
        ]
        result = self.service.distill(self._turns(), batch_id="bat_unit_1")
        self.assertEqual(result["status"], "done", result)
        self.assertIsNone(result["error"])
        self.assertEqual(result["extracted"], 7)
        self.assertEqual(result["dropped_over_limit"], 0)
        self.assertEqual(len(result["saved"]), 2, result["saved"])
        self.assertEqual(result["saved"][0]["index"], 0)
        self.assertEqual(result["saved"][0]["kind"], "work")
        self.assertEqual(result["saved"][0]["tags"], ["项目代号"])
        self.assertEqual(result["saved"][1]["index"], 5)
        self.assertEqual(result["saved"][1]["kind"], "mixed", "unknown kind normalized")
        self.assertEqual(result["saved"][1]["tags"], ["偏好"])
        self.assertEqual(result["saved"][1]["mtype"], "note")
        reasons = {r["index"]: r["reason"] for r in result["rejected"]}
        self.assertEqual(reasons[1], "duplicate_exact")
        self.assertEqual(reasons[2], "duplicate_near")
        self.assertEqual(reasons[3], "smalltalk")
        self.assertEqual(reasons[4], "too_short")
        self.assertEqual(reasons[6], "invalid_candidate")
        self.assertEqual(self.store.count_memories(), 2)

        for saved in result["saved"]:
            row = self.store.get_memory(saved["id"])
            source = json.loads(row["source_json"])
            self.assertEqual(source["via"], "auto")
            self.assertEqual(source["session_id"], "sess-1")
            self.assertEqual(source["turns"], [3, 4])
            self.assertEqual(source["batch_id"], "bat_unit_1")
            self.assertEqual(source["model"], "deepseek-chat")
            self.assertIn("at", source)
        saved_rows = self.store.conn.execute("SELECT action, memory_id FROM write_log ORDER BY seq").fetchall()
        self.assertEqual([(r["action"], r["memory_id"]) for r in saved_rows], [("save", result["saved"][0]["id"]), ("save", result["saved"][1]["id"])])

        req = self.llm.requests[-1]
        self.assertEqual(req["model"], "deepseek-chat")
        self.assertEqual(req["stream"], False)
        self.assertEqual(req["response_format"], {"type": "json_object"})
        self.assertTrue(req["auth_matches"])
        self.assertEqual(req["message_roles"], ["system", "user"])
        self.assertTrue(req["system_has_json_word"])
        self.assertTrue(req["user_has_transcript"])
        self.assertNotIn("sk-test", json.dumps(result, ensure_ascii=False))
        self.assertEqual(result["usage"], {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
        self.assertEqual(result["total_ms"] is not None, True)

    def test_distill_over_limit_and_fenced_json(self) -> None:
        self.llm.mode = "fenced"
        self.llm.memories = [
            {"content": f"集成测试独立结论第 {i} 条，编号 {i}。", "kind": "work", "tags": [], "mtype": "fact"} for i in range(4)
        ]
        result = self.service.distill(self._turns(), max_items=2)
        self.assertEqual(result["status"], "done")
        self.assertEqual(result["extracted"], 2)
        self.assertEqual(result["dropped_over_limit"], 2)
        self.assertEqual(len(result["saved"]), 2)
        self.assertEqual([r["reason"] for r in result["rejected"]], ["over_limit", "over_limit"])

    def test_distill_llm_failures_are_structured_and_keep_db_clean(self) -> None:
        self.llm.mode = "http500"
        r = self.service.distill(self._turns())
        self.assertEqual(r["status"], "failed")
        self.assertEqual(r["error"]["code"], "llm_http_error")
        self.assertTrue(r["error"]["retryable"])
        self.assertIn("500", r["error"]["message"])
        self.assertEqual(r["saved"], [])

        self.llm.mode = "http401"
        r = self.service.distill(self._turns())
        self.assertEqual(r["error"]["code"], "llm_http_error")
        self.assertFalse(r["error"]["retryable"])
        self.assertEqual(self.store.count_memories(), 0)

        self.llm.mode = "invalid_json"
        r = self.service.distill(self._turns())
        self.assertEqual(r["status"], "failed")
        self.assertEqual(r["error"]["code"], "llm_invalid_json")
        self.assertTrue(r["error"]["retryable"])

        self.llm.mode = "bad_shape"
        r = self.service.distill(self._turns())
        self.assertEqual(r["status"], "failed")
        self.assertEqual(r["error"]["code"], "llm_bad_shape")

        self.llm.mode = "hang"
        self.service.llm["timeout"] = 0.3
        r = self.service.distill(self._turns())
        self.assertEqual(r["status"], "failed")
        self.assertEqual(r["error"]["code"], "llm_timeout")
        self.assertTrue(r["error"]["retryable"])
        self.assertEqual(self.store.count_memories(), 0)

    def test_distill_model_loading_does_not_call_llm(self) -> None:
        self.embedder.ready = False
        before = len(self.llm.requests)
        r = self.service.distill(self._turns())
        self.assertEqual(r["status"], "failed")
        self.assertEqual(r["error"]["code"], "model_loading")
        self.assertTrue(r["error"]["retryable"])
        self.assertEqual(len(self.llm.requests), before)

    def test_distill_no_credentials(self) -> None:
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}), mock.patch("dsh_memory.distill.CRED_CANDIDATES", ()):
            with self.assertRaises(DistillError) as ctx:
                find_api_key()
            self.assertEqual(ctx.exception.code, "no_credentials")
            self.assertFalse(ctx.exception.retryable)
            r = self.service.distill(self._turns())
            self.assertEqual(r["status"], "failed")
            self.assertEqual(r["error"]["code"], "no_credentials")
            self.assertFalse(r["error"]["retryable"])
            self.assertEqual(r["saved"], [])

    def test_parse_candidates_shapes(self) -> None:
        items, dropped = parse_candidates('```json\n{"memories":[{"content":"  hello world  ","kind":"life","tags":["a"],"mtype":"preference"}]}\n```', 5)
        self.assertEqual(dropped, 0)
        self.assertEqual(items[0]["content"], "hello world")
        self.assertEqual(items[0]["kind"], "life")
        with self.assertRaises(DistillError) as ctx:
            parse_candidates('["a"]', 5)
        self.assertEqual(ctx.exception.code, "llm_bad_shape")

    def test_bad_params_raise_service_error(self) -> None:
        with self.assertRaises(ServiceError):
            self.service.distill([])
        with self.assertRaises(ServiceError):
            self.service.distill([{"session_id": "", "turn": 1, "user": "u", "assistant": "a"}])
        with self.assertRaises(ServiceError):
            self.service.distill(self._turns(), batch_id="bad id with spaces!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
