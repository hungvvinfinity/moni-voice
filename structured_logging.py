"""Structured JSONL logging for cache-release events and service errors.

Modified for OmniVoice worker.
"""
from __future__ import annotations

import json
import logging
import logging.handlers
import os
import queue
import sys
import threading
import traceback
import uuid
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, List, Optional, Tuple, Any

_internal_logger = logging.getLogger("omnivoice.json_log")


def _env_bool(name: str, default: Any = "0") -> bool:
    val = os.getenv(name)
    if val is None:
        if isinstance(default, bool):
            return default
        val = default
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


def _resolve_timezone(name: Optional[str]) -> timezone:
    if not name or name.strip().upper() == "UTC":
        return timezone.utc
    raw = name.strip()
    sign = 1
    if raw.startswith(("+", "-")):
        sign = 1 if raw[0] == "+" else -1
        raw = raw[1:]
    try:
        hh, _, mm = raw.partition(":")
        offset = timedelta(hours=int(hh), minutes=int(mm or 0))
        return timezone(sign * offset)
    except Exception:
        _internal_logger.warning(
            "[json-log] invalid timezone=%r, falling back to UTC", name
        )
        return timezone.utc


_TZ = _resolve_timezone(os.getenv("OMNIVOICE_LOG_TIMEZONE", os.getenv("TTS_LOG_TIMEZONE")))


def _now_iso() -> str:
    return datetime.now(_TZ).isoformat()


def _qualified_exception_name(exc: BaseException) -> str:
    cls = type(exc)
    module = getattr(cls, "__module__", "") or ""
    name = getattr(cls, "__qualname__", cls.__name__)
    if not module or module in {"builtins", "__main__"}:
        return name
    return f"{module}.{name}"


@dataclass
class RequestEntry:
    request_id: str
    lang_code: str
    text: str
    text_truncated: bool
    received_at: str
    vram_mb: Optional[int]
    vram_scope: str

    def to_dict(self) -> dict:
        return asdict(self)


class RequestRingBuffer:
    def __init__(self, capacity: int):
        self._capacity = max(1, capacity)
        self._lock = threading.Lock()
        self._items: "deque[RequestEntry]" = deque(maxlen=self._capacity)

    @property
    def capacity(self) -> int:
        return self._capacity

    def add(self, entry: RequestEntry) -> None:
        with self._lock:
            self._items.append(entry)

    def snapshot(self) -> List[dict]:
        with self._lock:
            return [item.to_dict() for item in self._items]


class _JsonLineLogger:
    def __init__(
        self,
        name: str,
        file_path: Optional[str],
        to_stdout: bool,
        max_bytes: int,
        backup_count: int,
        enabled: bool,
    ):
        self.name = name
        self.enabled = enabled
        self._logger = logging.getLogger(f"omnivoice.json.{name}")
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        for h in list(self._logger.handlers):
            self._logger.removeHandler(h)

        targets: List[logging.Handler] = []

        if file_path:
            try:
                Path(file_path).parent.mkdir(parents=True, exist_ok=True)
                if max_bytes > 0 and backup_count > 0:
                    fh: logging.Handler = logging.handlers.RotatingFileHandler(
                        file_path,
                        maxBytes=max_bytes,
                        backupCount=backup_count,
                        encoding="utf-8",
                    )
                else:
                    fh = logging.FileHandler(file_path, encoding="utf-8")
                fh.setFormatter(logging.Formatter("%(message)s"))
                targets.append(fh)
            except Exception as exc:
                _internal_logger.warning(
                    "[json-log] %s file handler init failed for path=%s: %s",
                    name, file_path, exc,
                )

        if to_stdout:
            sh = logging.StreamHandler(sys.stdout)
            sh.setFormatter(logging.Formatter("%(message)s"))
            targets.append(sh)

        self._queue: "queue.Queue" = queue.Queue(maxsize=10_000)
        self._listener: Optional[logging.handlers.QueueListener] = None

        if enabled and targets:
            self._logger.addHandler(logging.handlers.QueueHandler(self._queue))
            self._listener = logging.handlers.QueueListener(
                self._queue, *targets, respect_handler_level=False
            )
            self._listener.start()
        elif enabled and not targets:
            _internal_logger.warning(
                "[json-log] %s enabled but no output configured; running as no-op",
                name,
            )
            self.enabled = False

    def emit(self, entry: dict) -> None:
        if not self.enabled:
            return
        try:
            line = json.dumps(entry, ensure_ascii=False, default=str)
        except Exception as exc:
            _internal_logger.warning(
                "[json-log] %s serialize failed: %s", self.name, exc
            )
            return
        try:
            self._logger.info(line)
        except Exception as exc:
            _internal_logger.warning(
                "[json-log] %s emit failed: %s", self.name, exc
            )

    def close(self) -> None:
        if self._listener:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None
        for h in list(self._logger.handlers):
            try:
                h.close()
            except Exception:
                pass
            self._logger.removeHandler(h)


class StructuredLogManager:
    CACHE_RELEASE_REASONS = {
        "force",
        "periodic",
        "limit_exceeded_request",
        "limit_exceeded_watchdog",
        "manual",
    }
    ERROR_ORIGINS = {
        "message_handler",
        "cache_release",
        "vram_watchdog",
        "rabbitmq_consume",
        "rabbitmq_publish",
        "worker_bootstrap",
        "unknown",
    }
    _WATCHDOG_REASONS = {"limit_exceeded_watchdog", "manual"}

    def __init__(
        self,
        vram_probe: Callable[[], Tuple[Optional[int], str]],
        vram_limit_mb: int,
    ):
        self._vram_probe = vram_probe
        self._vram_limit_mb = int(vram_limit_mb)

        raw_size = os.getenv("OMNIVOICE_REQUEST_LOG_BUFFER_SIZE", os.getenv("TTS_REQUEST_LOG_BUFFER_SIZE", "10")).strip()
        try:
            buffer_size = int(raw_size)
            if buffer_size <= 0:
                raise ValueError
        except ValueError:
            _internal_logger.warning(
                "[json-log] invalid buffer size=%r, falling back to 10",
                raw_size,
            )
            buffer_size = 10
        self.buffer = RequestRingBuffer(capacity=buffer_size)

        try:
            self.text_max_chars = int(os.getenv("OMNIVOICE_REQUEST_LOG_TEXT_MAX_CHARS", os.getenv("TTS_REQUEST_LOG_TEXT_MAX_CHARS", "0")))
        except ValueError:
            self.text_max_chars = 0

        try:
            max_bytes = max(0, int(os.getenv("OMNIVOICE_LOG_ROTATE_MAX_BYTES", os.getenv("TTS_LOG_ROTATE_MAX_BYTES", "0"))))
        except ValueError:
            max_bytes = 0
        try:
            backup_count = max(0, int(os.getenv("OMNIVOICE_LOG_ROTATE_BACKUP_COUNT", os.getenv("TTS_LOG_ROTATE_BACKUP_COUNT", "0"))))
        except ValueError:
            backup_count = 0

        self.cache_release_logger = _JsonLineLogger(
            name="cache_release",
            file_path=os.getenv(
                "OMNIVOICE_CACHE_RELEASE_LOG_PATH",
                os.getenv("TTS_CACHE_RELEASE_LOG_PATH", "logs/cache_release.jsonl")
            ),
            to_stdout=_env_bool("OMNIVOICE_CACHE_RELEASE_LOG_TO_STDOUT", _env_bool("TTS_CACHE_RELEASE_LOG_TO_STDOUT", "0")),
            max_bytes=max_bytes,
            backup_count=backup_count,
            enabled=_env_bool("OMNIVOICE_CACHE_RELEASE_LOG_ENABLED", _env_bool("TTS_CACHE_RELEASE_LOG_ENABLED", "1")),
        )
        self.error_logger = _JsonLineLogger(
            name="service_error",
            file_path=os.getenv(
                "OMNIVOICE_ERROR_LOG_PATH",
                os.getenv("TTS_ERROR_LOG_PATH", "logs/service_error.jsonl")
            ),
            to_stdout=_env_bool("OMNIVOICE_ERROR_LOG_TO_STDOUT", _env_bool("TTS_ERROR_LOG_TO_STDOUT", "0")),
            max_bytes=max_bytes,
            backup_count=backup_count,
            enabled=_env_bool("OMNIVOICE_ERROR_LOG_ENABLED", _env_bool("TTS_ERROR_LOG_ENABLED", "1")),
        )

    def _safe_vram(self) -> Tuple[Optional[int], str]:
        try:
            mb, scope = self._vram_probe()
        except Exception:
            return None, "unavailable"
        if mb is None:
            return None, scope or "unavailable"
        return mb, scope

    def record_request(
        self,
        request_id: Optional[str],
        lang_code: Optional[str],
        text: Optional[str],
    ) -> None:
        used_mb, scope = self._safe_vram()
        text_str = text if isinstance(text, str) else ("" if text is None else str(text))
        original_len = len(text_str)
        truncated = self.text_max_chars > 0 and original_len > self.text_max_chars
        text_to_log = text_str[: self.text_max_chars] if truncated else text_str
        entry = RequestEntry(
            request_id=str(request_id) if request_id is not None else "",
            lang_code=str(lang_code) if lang_code is not None else "",
            text=text_to_log,
            text_truncated=bool(truncated),
            received_at=_now_iso(),
            vram_mb=used_mb,
            vram_scope=scope,
        )
        self.buffer.add(entry)

    def emit_cache_release(
        self,
        *,
        release_reason: str,
        release_duration_sec: float,
        vram_before_mb: Optional[int],
        vram_before_scope: str,
        vram_after_mb: Optional[int],
        vram_after_scope: str,
        requests_before: List[dict],
        requests_after: List[dict],
        request_id: Optional[str],
    ) -> None:
        if release_reason not in self.CACHE_RELEASE_REASONS:
            release_reason = "manual"
        emitted_request_id = (
            None if release_reason in self._WATCHDOG_REASONS else request_id
        )
        entry = {
            "event_type": "cache_release",
            "event_id": str(uuid.uuid4()),
            "timestamp": _now_iso(),
            "release_reason": release_reason,
            "release_duration_sec": float(round(release_duration_sec, 6)),
            "vram_before_mb": vram_before_mb,
            "vram_before_scope": vram_before_scope,
            "vram_after_mb": vram_after_mb,
            "vram_after_scope": vram_after_scope,
            "vram_limit_mb": self._vram_limit_mb,
            "requests_before": requests_before,
            "requests_after": requests_after,
            "request_id": emitted_request_id,
        }
        self.cache_release_logger.emit(entry)

    def emit_service_error(
        self,
        *,
        exc: BaseException,
        error_origin: str,
        request_id: Optional[str],
    ) -> None:
        if error_origin not in self.ERROR_ORIGINS:
            error_origin = "unknown"
        used_mb, scope = self._safe_vram()
        try:
            tb_text = "".join(
                traceback.format_exception(type(exc), exc, exc.__traceback__)
            )
        except Exception:
            try:
                tb_text = traceback.format_exc()
            except Exception:
                tb_text = ""
        entry = {
            "event_type": "service_error",
            "event_id": str(uuid.uuid4()),
            "timestamp": _now_iso(),
            "error_origin": error_origin,
            "request_id": request_id if request_id else None,
            "exception_type": _qualified_exception_name(exc),
            "exception_message": str(exc),
            "exception_repr": repr(exc),
            "traceback": tb_text,
            "vram_at_error_mb": used_mb,
            "vram_at_error_scope": scope,
            "vram_limit_mb": self._vram_limit_mb,
            "requests_before_error": self.buffer.snapshot(),
        }
        self.error_logger.emit(entry)

    def close(self) -> None:
        self.cache_release_logger.close()
        self.error_logger.close()
