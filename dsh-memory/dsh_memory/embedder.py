"""Offline Harrier embedding service with a non-blocking background loader."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Callable

import numpy as np

from .config import DIMENSION, configure_offline_env
from .errors import ServiceError

log = logging.getLogger("dsh_memory.embedder")


class EmbeddingService:
    """Owns one model instance. encode() is only called from the ready state."""

    def __init__(
        self,
        model_name: str,
        *,
        device: str = "cuda",
        dimension: int = DIMENSION,
        notify: Callable[[dict], None] | None = None,
        hf_home: os.PathLike[str] | str | None = None,
    ) -> None:
        self.model_name = model_name
        self.requested_device = device
        self.dimension = dimension
        self._notify = notify
        self._hf_home = hf_home
        self._lock = threading.Lock()
        self._encode_lock = threading.Lock()
        self._state = "loading"
        self._model = None
        self._device: str | None = None
        self._error: str | None = None
        self._load_ms: float | None = None
        self._t0: float | None = None
        self._ready_event = threading.Event()
        self._thread: threading.Thread | None = None

    # ---- lifecycle -----------------------------------------------------
    def start(self) -> None:
        with self._lock:
            if self._thread is not None:
                return
            self._t0 = time.perf_counter()
            self._thread = threading.Thread(
                target=self._load_worker,
                name="dsh-memory-model-loader",
                daemon=True,
            )
            self._thread.start()

    def _pick_device(self) -> str:
        want = (self.requested_device or "cpu").strip()
        if not want.lower().startswith("cuda"):
            return want
        try:
            import torch

            if torch.cuda.is_available():
                return want
            reason = f"torch={torch.__version__}, cuda.is_available()=False"
        except Exception as exc:  # pragma: no cover - depends on host install
            reason = f"{type(exc).__name__}: {exc}"
        log.warning("%s unavailable (%s); falling back to CPU", want, reason)
        return "cpu"

    def _load_worker(self) -> None:
        t0 = self._t0 or time.perf_counter()
        result: dict
        try:
            configure_offline_env(self._hf_home)
            device = self._pick_device()
            with self._lock:
                self._device = device
            log.info("loading embedding model %s on %s (offline)", self.model_name, device)
            log.info("model load stage: importing sentence_transformers")
            from sentence_transformers import SentenceTransformer

            log.info("model load stage: constructing SentenceTransformer")
            model = SentenceTransformer(
                self.model_name,
                model_kwargs={"dtype": "auto"},
                device=device,
            )
            # Ready means the kernels are already hot, not merely that weights loaded.
            log.info("model load stage: warmup encode")
            warm = model.encode(
                "warmup",
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            log.info("model load stage: warmup done")
            arr = np.asarray(warm, dtype=np.float32)
            if arr.shape != (self.dimension,) or not np.isfinite(arr).all():
                raise RuntimeError(
                    f"warmup returned unexpected shape/dtype: {arr.shape}, {arr.dtype}"
                )
            load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            with self._lock:
                self._model = model
                self._load_ms = load_ms
                self._state = "ready"
            self._ready_event.set()
            log.info("embedding model ready in %.1f ms on %s", load_ms, device)
            result = {
                "id": None,
                "event": "model_ready",
                "result": self.status(),
            }
        except BaseException as exc:
            load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            message = f"{type(exc).__name__}: {exc}"[:600]
            with self._lock:
                self._error = message
                self._load_ms = load_ms
                self._state = "error"
            self._ready_event.set()
            log.exception("embedding model failed to load after %.1f ms", load_ms)
            result = {
                "id": None,
                "event": "model_error",
                "status": "error",
                "error": {
                    "code": "model_error",
                    "message": message,
                    "retryable": False,
                },
                "result": self.status(),
            }
        if self._notify is not None:
            try:
                self._notify(result)
            except Exception:  # a closed stdout during shutdown must not kill the loader
                log.exception("failed to write model notification")

    def wait_ready(self, timeout: float | None = None) -> None:
        self.start()
        if not self._ready_event.wait(timeout):
            raise ServiceError(
                "model_timeout",
                f"embedding model did not become ready within {timeout}s",
                retryable=True,
                status=self.state,
            )
        self.ensure_ready()

    # ---- observation ---------------------------------------------------
    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    def status(self) -> dict:
        with self._lock:
            state = self._state
            device = self._device
            error = self._error
            load_ms = self._load_ms
            t0 = self._t0
        elapsed_ms = None
        if t0 is not None:
            elapsed_ms = round(
                (load_ms if load_ms is not None else (time.perf_counter() - t0) * 1000.0),
                1,
            )
        return {
            "status": state,
            "model": self.model_name,
            "device": device,
            "dimension": self.dimension,
            "load_ms": load_ms,
            "elapsed_ms": elapsed_ms,
            "error": error,
        }

    def ensure_ready(self) -> None:
        with self._lock:
            state = self._state
            error = self._error
        if state == "ready":
            return
        if state == "loading":
            raise ServiceError(
                "model_loading",
                "embedding model is still loading; retry after status becomes ready",
                retryable=True,
                status="loading",
            )
        raise ServiceError(
            "model_error",
            error or "embedding model failed to load",
            retryable=False,
            status="error",
        )

    # ---- encoding ------------------------------------------------------
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        self.ensure_ready()
        if not isinstance(texts, list) or any(not isinstance(t, str) for t in texts):
            raise ServiceError("invalid_params", "texts must be a list of strings")
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        with self._encode_lock:
            with self._lock:
                model = self._model
            if model is None:
                self.ensure_ready()
                raise ServiceError("model_loading", "model is not available", retryable=True, status="loading")
            try:
                raw = model.encode(
                    texts,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                )
            except Exception as exc:
                log.exception("model.encode failed")
                raise ServiceError(
                    "embedding_failed",
                    f"embedding failed: {type(exc).__name__}: {exc}"[:600],
                    retryable=True,
                    status="ready",
                ) from exc
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape != (len(texts), self.dimension):
            raise ServiceError(
                "embedding_failed",
                f"unexpected embedding shape {arr.shape}, expected ({len(texts)}, {self.dimension})",
                retryable=False,
                status="ready",
            )
        if not np.isfinite(arr).all():
            raise ServiceError(
                "embedding_failed",
                "embedding contains non-finite values",
                retryable=False,
                status="ready",
            )
        arr64 = arr.astype(np.float64)
        norms = np.linalg.norm(arr64, axis=1)
        if np.any(norms <= 0):
            raise ServiceError(
                "embedding_failed",
                "embedding has a zero vector",
                retryable=False,
                status="ready",
            )
        arr64 = arr64 / norms[:, None]
        out = arr64.astype(np.float32)
        if not np.isfinite(out).all():
            raise ServiceError(
                "embedding_failed",
                "normalized embedding contains non-finite values",
                retryable=False,
                status="ready",
            )
        return out

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_texts([text])[0]


def vector_to_blob(vector: np.ndarray) -> bytes:
    arr = np.asarray(vector, dtype="<f4")
    if arr.ndim != 1 or arr.shape[0] != DIMENSION:
        raise ValueError(f"expected a {DIMENSION}-d vector, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("vector contains non-finite values")
    if float(np.linalg.norm(arr.astype(np.float64))) <= 0:
        raise ValueError("vector has zero norm")
    return arr.tobytes()


def validate_blob(blob: bytes | memoryview | None) -> tuple[np.ndarray, float]:
    """Validate a stored float32 LE blob and return (vector, L2 norm)."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise ValueError("vector is missing or not bytes")
    expected = DIMENSION * 4
    if len(blob) != expected:
        raise ValueError(f"vector byte length {len(blob)} != {expected}")
    arr = np.frombuffer(blob, dtype="<f4")
    if arr.shape[0] != DIMENSION:
        raise ValueError("vector dimension mismatch")
    if not np.isfinite(arr).all():
        raise ValueError("vector contains non-finite values")
    norm = float(np.linalg.norm(arr.astype(np.float64)))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("vector norm is zero or non-finite")
    return arr, norm
