"""Line-delimited JSON worker. stdout is reserved for protocol frames."""

from __future__ import annotations

import argparse
import json
import logging
import os
import queue
import sys
import threading
import time
from typing import TextIO

from .config import (
    DEFAULT_DB,
    DEFAULT_DEVICE,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MAX_ITEMS,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_TIMEOUT,
    DEFAULT_MODEL,
    configure_offline_env,
)
from .embedder import EmbeddingService
from .errors import ServiceError
from .service import MemoryService
from .storage import Store

log = logging.getLogger("dsh_memory.worker")

_METHODS: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "status": ("status", (), ()),
    "recall": ("recall", ("query",), ("top_k", "min_score", "budget_chars")),
    "search": ("search", ("query",), ("top_k", "include_test")),
    "embed": ("embed", ("texts",), ()),
    "save": (
        "save",
        (),
        ("content", "id", "kind", "tags", "mtype", "principle", "source", "status"),
    ),
    "forget": ("forget", ("id",), ()),
    "gate_save": (
        "gate_save",
        ("content",),
        ("kind", "tags", "mtype", "principle", "source"),
    ),
    "distill": (
        "distill",
        ("turns",),
        ("batch_id", "model", "base_url", "timeout", "max_items"),
    ),
}


def _url_host(url: str) -> str:
    try:
        from urllib.parse import urlsplit

        return urlsplit(url).netloc or "?"
    except Exception:
        return "?"


class ProtocolOutput:
    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._lock = threading.Lock()

    def send(self, payload: dict) -> None:
        line = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        with self._lock:
            self._stream.write(line + "\n")
            self._stream.flush()


def _isolate_protocol_stdout() -> TextIO:
    """Keep fd 1 as pure protocol JSON; native library chatter goes to stderr."""
    protocol_fd = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    return os.fdopen(protocol_fd, "w", encoding="utf-8", newline="\n", buffering=1)


def _iter_stdin_lines():
    """Yield stdin lines without waiting inside a blocking pipe read.

    A blocking read on a Windows stdin pipe can keep the GIL while the embedding
    model imports on the loader thread. Polling PeekNamedPipe releases control
    between reads, so status/recall stay responsive throughout cold startup.
    """
    fd = sys.stdin.fileno()
    pending = bytearray()

    def emit_lines() -> list[bytes]:
        lines: list[bytes] = []
        while True:
            idx = pending.find(b"\n")
            if idx < 0:
                break
            line = bytes(pending[:idx])
            del pending[:idx + 1]
            if line.endswith(b"\r"):
                line = line[:-1]
            lines.append(line)
        return lines

    if os.name == "nt":
        import ctypes
        import msvcrt

        handle = msvcrt.get_osfhandle(fd)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetFileType.argtypes = [ctypes.c_void_p]
        kernel32.GetFileType.restype = ctypes.c_uint32
        if kernel32.GetFileType(handle) == 3:  # FILE_TYPE_PIPE
            kernel32.PeekNamedPipe.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_void_p,
            ]
            kernel32.PeekNamedPipe.restype = ctypes.c_int
            while True:
                available = ctypes.c_uint32(0)
                ok = kernel32.PeekNamedPipe(
                    handle,
                    None,
                    0,
                    None,
                    ctypes.byref(available),
                    None,
                )
                if not ok:
                    err = ctypes.get_last_error()
                    if err in (109, 232):  # ERROR_BROKEN_PIPE / ERROR_NO_DATA
                        break
                    raise OSError(err, "PeekNamedPipe failed on stdin")
                if available.value:
                    chunk = os.read(fd, min(int(available.value), 262144))
                    if not chunk:
                        break
                    pending.extend(chunk)
                    for line in emit_lines():
                        yield line
                else:
                    # Also lets the background loader run while the pipe is idle.
                    time.sleep(0.01)
            if pending:
                yield bytes(pending).rstrip(b"\r")
            return

    if os.name != "nt":
        import select

        while True:
            ready, _, _ = select.select([fd], [], [], 0.01)
            if not ready:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            pending.extend(chunk)
            for line in emit_lines():
                yield line
        if pending:
            yield bytes(pending).rstrip(b"\r")
        return

    # Non-pipe Windows stdin (e.g. a redirected file): ordinary blocking reads.
    while True:
        chunk = os.read(fd, 65536)
        if not chunk:
            break
        pending.extend(chunk)
        for line in emit_lines():
            yield line
    if pending:
        yield bytes(pending).rstrip(b"\r")


def _error_response(req_id, error: ServiceError) -> dict:
    response = {"id": req_id, "ok": False, "error": error.as_error()}
    if error.status is not None:
        response["status"] = error.status
    return response


def _dispatch(service: MemoryService, req_id, method: str, params: dict) -> dict:
    spec = _METHODS.get(method)
    if spec is None:
        raise ServiceError("method_not_found", f"unknown method: {method}")
    attr, required, optional = spec
    allowed = set(required) | set(optional)
    unexpected = sorted(set(params) - allowed)
    if unexpected:
        raise ServiceError("invalid_params", f"unexpected params for {method}: {unexpected}")
    missing = [name for name in required if name not in params]
    if missing:
        raise ServiceError("invalid_params", f"missing params for {method}: {missing}")
    result = getattr(service, attr)(**params)
    return {"id": req_id, "ok": True, "result": result}


def _handle_line(service: MemoryService, raw: bytes, slow: "AsyncDistiller | None" = None):
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return _error_response(
            None,
            ServiceError("invalid_json", "request line is not valid UTF-8"),
        )
    if not text.strip():
        return None
    try:
        req = json.loads(text)
    except json.JSONDecodeError as exc:
        return _error_response(
            None,
            ServiceError("invalid_json", f"invalid JSON at line {exc.lineno}, column {exc.colno}"),
        )
    if not isinstance(req, dict):
        return _error_response(
            None,
            ServiceError("invalid_request", "request must be a JSON object"),
        )
    req_id = req.get("id")
    if isinstance(req_id, bool) or not isinstance(req_id, (str, int)):
        return _error_response(
            None,
            ServiceError("invalid_request", "request id must be a string or integer"),
        )
    method = req.get("method")
    if not isinstance(method, str) or not method:
        return _error_response(
            req_id,
            ServiceError("invalid_request", "method must be a non-empty string"),
        )
    params = req.get("params", {})
    if params is None:
        params = {}
    if not isinstance(params, dict):
        return _error_response(
            req_id,
            ServiceError("invalid_params", "params must be a JSON object"),
        )
    if method == "distill" and slow is not None:
        slow.submit(req_id, params)
        return None
    try:
        return _dispatch(service, req_id, method, params)
    except ServiceError as exc:
        if exc.code not in {"model_loading", "model_error"}:
            log.warning("request %r method=%s rejected: %s (%s)", req_id, method, exc.code, exc.message)
        return _error_response(req_id, exc)
    except Exception as exc:
        log.exception("unhandled error for request %r method=%s", req_id, method)
        return _error_response(
            req_id,
            ServiceError("internal_error", f"internal worker error: {type(exc).__name__}"),
        )


class AsyncDistiller:
    """Runs ``distill`` off the main loop so recall/search/status stay responsive.

    The distill thread owns a second SQLite connection (WAL) and reuses the
    shared embedding service. Requests are processed one at a time.
    """

    def __init__(self, db_path: str, embedder, output: ProtocolOutput, llm_config: dict) -> None:
        self._db_path = db_path
        self._embedder = embedder
        self._output = output
        self._llm_config = llm_config
        self._queue: "queue.Queue[tuple | None]" = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._stopped = False

    def submit(self, req_id, params: dict) -> None:
        with self._lock:
            if self._stopped:
                self._send(_error_response(req_id, ServiceError("internal_error", "worker is shutting down")))
                return
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="dsh-memory-distill", daemon=True)
                self._thread.start()
            self._queue.put((req_id, params))

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            thread = self._thread
        if thread is not None:
            self._queue.put(None)

    def _send(self, payload: dict) -> None:
        try:
            self._output.send(payload)
        except Exception:
            log.exception("failed to write distill response")

    def _run(self) -> None:
        store: Store | None = None
        service: MemoryService | None = None
        init_error: ServiceError | None = None
        try:
            store = Store(self._db_path)
            service = MemoryService(store, self._embedder, self._llm_config)
        except Exception as exc:
            log.exception("distiller init failed")
            init_error = ServiceError("internal_error", f"distiller init failed: {type(exc).__name__}")
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    return
                req_id, params = item
                if init_error is not None or service is None:
                    self._send(_error_response(req_id, init_error or ServiceError("internal_error", "distiller unavailable")))
                    continue
                try:
                    result = service.distill(**params)
                    self._send({"id": req_id, "ok": True, "result": result})
                except ServiceError as exc:
                    if exc.code not in {"model_loading", "model_error"}:
                        log.warning("distill %r rejected: %s (%s)", req_id, exc.code, exc.message)
                    self._send(_error_response(req_id, exc))
                except Exception as exc:
                    log.exception("unhandled error in distill %r", req_id)
                    self._send(
                        _error_response(
                            req_id,
                            ServiceError("internal_error", f"internal worker error: {type(exc).__name__}"),
                        )
                    )
        finally:
            if store is not None:
                try:
                    store.close()
                except Exception:
                    log.exception("failed to close distiller database")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local DSH memory worker (JSON lines on stdio)")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="SQLite database path")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="local embedding model name")
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        help="torch device; cuda falls back to CPU only when unavailable",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL, help="distillation chat model")
    parser.add_argument("--llm-base-url", default=DEFAULT_LLM_BASE_URL, help="chat/completions endpoint")
    parser.add_argument("--llm-timeout", type=float, default=DEFAULT_LLM_TIMEOUT, help="LLM request timeout (s)")
    parser.add_argument("--llm-max-items", type=int, default=DEFAULT_LLM_MAX_ITEMS, help="max memories per batch")
    return parser


def main(argv: list[str] | None = None) -> int:
    # Claim stdout before creating any model/library objects.
    protocol_stream = _isolate_protocol_stdout()
    output = ProtocolOutput(protocol_stream)
    started = time.perf_counter()

    args = build_parser().parse_args(argv)
    logging.basicConfig(
        stream=sys.stderr,
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    configure_offline_env()
    store: Store | None = None
    try:
        store = Store(args.db)
        embedder = EmbeddingService(
            args.model,
            device=args.device,
            notify=output.send,
        )
        llm_config = {
            "model": args.llm_model,
            "base_url": args.llm_base_url,
            "timeout": args.llm_timeout,
            "max_items": args.llm_max_items,
        }
        service = MemoryService(store, embedder, llm_config)
        distiller = AsyncDistiller(args.db, embedder, output, llm_config)
        log.info("worker pid=%s db=%s", os.getpid(), args.db)
        log.info("distill llm model=%s endpoint_host=%s", args.llm_model, _url_host(args.llm_base_url))
        # Non-blocking: model import/load happens on a daemon thread.
        embedder.start()

        for raw in _iter_stdin_lines():
            response = _handle_line(service, raw, distiller)
            if response is not None:
                output.send(response)
        distiller.stop()
        log.info("stdin closed; worker exiting after %.1f ms", (time.perf_counter() - started) * 1000.0)
        return 0
    except Exception:
        log.exception("worker failed to start or stopped unexpectedly")
        return 1
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:
                log.exception("failed to close database")
        try:
            protocol_stream.close()
        except Exception:
            pass
