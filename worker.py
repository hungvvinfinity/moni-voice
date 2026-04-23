import asyncio
import os
import logging
import gc
import contextlib
import subprocess
import base64
import io
import re
import wave
import audioop
from pathlib import Path
from typing import Optional, Callable, Any
import psutil
from queue_handler import QueueHandler
from lang_dict import LANG_CODES
from models.kokoro_tts import KokoroTTSModel
from models.piper_tts import PiperTTSModel
from models.mms_tts import MMSTTSModel
from models.process_tts import ProcessTTS
# from minio_handler import MinioHandler  # DISABLED: MinIO upload commented out
import time
from dotenv import load_dotenv

load_dotenv()

try:
    import setproctitle  # type: ignore[reportMissingImports]
except ImportError:  # pragma: no cover
    setproctitle = None


logging.basicConfig(
    level=getattr(logging, os.getenv('LOG_LEVEL', 'INFO').upper()),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def _env_bool(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


OUTPUT_SAMPLE_RATE = int(os.getenv("TTS_OUTPUT_SAMPLE_RATE", "22050"))
TTS_DEBUG_SAVE_AUDIO = _env_bool("TTS_DEBUG_SAVE_AUDIO", "0")
KOKORO_WARMUP_LANGS = [
    item.strip()
    for item in os.getenv(
        "KOKORO_WARMUP_LANGS",
        "ja,ko",
    ).split(",")
    if item.strip()
]
MMS_WARMUP_LANGS = [
    item.strip()
    for item in os.getenv("MMS_WARMUP_LANGS", "").split(",")
    if item.strip()
]

# ── Chunking / concurrency config ─────────────────────────────────────────
MAX_CONCURRENT_TTS = int(os.getenv("MAX_CONCURRENT_TTS", "10"))
MAX_CHUNK_CHARS = int(os.getenv("TTS_MAX_CHUNK_CHARS", "300"))
CHUNK_SILENCE_MS = int(os.getenv("TTS_CHUNK_SILENCE_MS", "80"))
MMS_ENABLE_PARALLEL_CHUNKING = _env_bool("MMS_ENABLE_PARALLEL_CHUNKING", "1")
MMS_MAX_CHUNK_CHARS = int(os.getenv("MMS_MAX_CHUNK_CHARS", str(MAX_CHUNK_CHARS)))
MMS_MAX_CONCURRENT_CHUNKS = int(os.getenv("MMS_MAX_CONCURRENT_CHUNKS", "4"))
MMS_MODEL_REPLICA_PER_WORKER = _env_bool("MMS_MODEL_REPLICA_PER_WORKER", "1")
MMS_MAX_PARALLEL_GENERATIONS = int(os.getenv("MMS_MAX_PARALLEL_GENERATIONS", "0"))
MMS_CHUNK_QUEUE_COUNT = int(
    os.getenv(
        "MMS_CHUNK_QUEUE_COUNT",
        str(max(1, MMS_MAX_CONCURRENT_CHUNKS)),
    )
)
MMS_CHUNK_SILENCE_MS = int(os.getenv("MMS_CHUNK_SILENCE_MS", str(CHUNK_SILENCE_MS)))
TTS_WARMUP_KOKORO_ENABLED = _env_bool("TTS_WARMUP_KOKORO_ENABLED", "1")
TTS_WARMUP_MMS_ENABLED = _env_bool("TTS_WARMUP_MMS_ENABLED", "1")
TTS_FORCE_RELEASE_VRAM = _env_bool("TTS_FORCE_RELEASE_VRAM", "0")
TTS_RELEASE_VRAM_EVERY_N_REQUESTS = max(
    0,
    int(os.getenv("TTS_RELEASE_VRAM_EVERY_N_REQUESTS", "0")),
)
TTS_RELEASE_KEEP_LAST_PIPER_VOICE = _env_bool("TTS_RELEASE_KEEP_LAST_PIPER_VOICE", "0")
TTS_RELEASE_ALL_ENGINES = _env_bool("TTS_RELEASE_ALL_ENGINES", "1")
TTS_VRAM_LIMIT_MB = max(0, int(os.getenv("TTS_VRAM_LIMIT_MB", "20480")))
TTS_VRAM_WATCHDOG_ENABLED = _env_bool("TTS_VRAM_WATCHDOG_ENABLED", "1")
TTS_VRAM_WATCH_INTERVAL_SEC = max(0.2, float(os.getenv("TTS_VRAM_WATCH_INTERVAL_SEC", "1")))
TTS_VRAM_RELEASE_COOLDOWN_SEC = max(0.0, float(os.getenv("TTS_VRAM_RELEASE_COOLDOWN_SEC", "3")))
TTS_VRAM_FALLBACK_TO_GPU_TOTAL = _env_bool("TTS_VRAM_FALLBACK_TO_GPU_TOTAL", "1")
TTS_VRAM_SINGLE_COMPUTE_FALLBACK = _env_bool("TTS_VRAM_SINGLE_COMPUTE_FALLBACK", "1")

piper_model = PiperTTSModel()
mms_model = MMSTTSModel()
kokoro_model = KokoroTTSModel()
process_tts = ProcessTTS(
    piper_model=piper_model,
    mms_model=mms_model,
    kokoro_model=kokoro_model,
)


# ═════════════════════════════════════════════════════════════════════════════
# Text Splitting
# ═════════════════════════════════════════════════════════════════════════════

def _force_split(text: str, max_chars: int) -> list[str]:
    """Force split at word or character boundaries (last resort)."""
    words = text.split()
    if len(words) <= 1:
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]

    chunks: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}" if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = word
    if current:
        chunks.append(current)
    return chunks


def _split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    """Split a long sentence at clause boundaries (, ; : etc.)."""
    parts = re.split(r'(?<=[,;:，；：、])\s*', sentence)

    chunks: list[str] = []
    current = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        candidate = f"{current} {part}".strip() if current else part
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(part) > max_chars:
                chunks.extend(_force_split(part, max_chars))
                current = ""
            else:
                current = part
    if current:
        chunks.append(current)
    return chunks if chunks else [sentence]


def split_text_into_chunks(text: str, max_chars: int = 300) -> list[str]:
    """
    Split text into chunks ≤ max_chars at natural boundaries.

    Priority: sentence boundaries → clause boundaries → words → chars.
    """
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    sentences = re.split(r'(?<=[.!?。！？\n])\s+', text)

    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(sentence) > max_chars:
                sub_chunks = _split_long_sentence(sentence, max_chars)
                chunks.extend(sub_chunks[:-1])
                current = sub_chunks[-1]
            else:
                current = sentence
    if current:
        chunks.append(current)
    return chunks if chunks else [text]


# ═════════════════════════════════════════════════════════════════════════════
# WAV Concatenation
# ═════════════════════════════════════════════════════════════════════════════

def concatenate_wav_chunks(
    wav_list: list[bytes],
    target_rate: int = 22050,
    silence_ms: int = 80,
) -> bytes:
    """
    Concatenate multiple WAV byte arrays into one WAV file.
    Resamples to target_rate and inserts silence between chunks.
    """
    if not wav_list:
        raise ValueError("No audio chunks to concatenate")
    if len(wav_list) == 1:
        return wav_list[0]

    all_pcm = b""
    channels: Optional[int] = None
    sample_width: Optional[int] = None
    silence_pcm: Optional[bytes] = None

    for i, wav_bytes in enumerate(wav_list):
        with wave.open(io.BytesIO(wav_bytes), "rb") as w:
            ch = w.getnchannels()
            sw = w.getsampwidth()
            rate = w.getframerate()
            pcm = w.readframes(w.getnframes())

        if channels is None:
            channels = ch
            sample_width = sw
            if silence_ms > 0:
                n_frames = int(target_rate * silence_ms / 1000)
                silence_pcm = b"\x00" * (n_frames * channels * sample_width)

        if rate != target_rate:
            pcm, _ = audioop.ratecv(pcm, sw, ch, rate, target_rate, None)

        if i > 0 and silence_pcm:
            all_pcm += silence_pcm
        all_pcm += pcm

    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(sample_width)
        w.setframerate(target_rate)
        w.writeframes(all_pcm)
    return out.getvalue()


# ═════════════════════════════════════════════════════════════════════════════
# FIFO Chunk Scheduler (global, shared across all requests)
# ═════════════════════════════════════════════════════════════════════════════
#
# _submission_lock ensures all chunks from request A are queued in the
# semaphore BEFORE any chunk from a later request B.
# asyncio.Semaphore is FIFO, so A's chunks always run before B's.
#
# Example with semaphore=10:
#   Request A (12 chunks): A-0..A-9 start immediately, A-10,A-11 wait
#   Request B (3 chunks):  B-0..B-2 are queued AFTER A-10,A-11
#   → A finishes first, then B starts

_tts_semaphore = asyncio.Semaphore(MAX_CONCURRENT_TTS)
_submission_lock = asyncio.Lock()
_request_counter = 0


async def schedule_chunks(
    chunks: list[str],
    synthesize_fn: Callable[..., Any],
    request_id: str = "unknown",
    **synth_kwargs: Any,
) -> list[bytes]:
    """
    Submit text chunks for concurrent TTS with FIFO ordering.

    All chunks from this request are queued in the semaphore before
    any chunks from later requests can be queued, guaranteeing FIFO.
    """
    global _request_counter

    n = len(chunks)
    results: list[Optional[bytes]] = [None] * n
    errors: list[Optional[Exception]] = [None] * n

    async def _process_one(idx: int, text: str) -> None:
        async with _tts_semaphore:
            logger.debug(
                "[%s] chunk %d/%d start (%d chars)",
                request_id, idx + 1, n, len(text),
            )
            try:
                wav = await synthesize_fn(text=text, **synth_kwargs)
                results[idx] = wav
            except Exception as exc:
                errors[idx] = exc
                logger.error(
                    "[%s] chunk %d/%d FAILED: %s",
                    request_id, idx + 1, n, exc,
                )

    # Hold the lock while creating tasks so ALL our chunks enter the
    # semaphore queue before any later request's chunks.
    async with _submission_lock:
        _request_counter += 1
        order = _request_counter
        logger.info(
            "[%s] order #%d — %d chunk(s), semaphore=%d",
            request_id, order, n, MAX_CONCURRENT_TTS,
        )
        tasks = [
            asyncio.create_task(_process_one(i, chunk))
            for i, chunk in enumerate(chunks)
        ]
    # lock released — later requests can now queue their chunks

    await asyncio.gather(*tasks, return_exceptions=True)

    # Check for failures
    failed = [(i, e) for i, e in enumerate(errors) if e is not None]
    if failed:
        msgs = [f"chunk {i + 1}: {e}" for i, e in failed]
        raise RuntimeError(
            f"[{request_id}] {len(failed)}/{n} chunk(s) failed: "
            + "; ".join(msgs)
        )

    return results  # type: ignore[return-value]


class MMSChunkQueuePool:
    """Dispatch MMS chunks to many queues/workers and keep output ordered by chunk index."""

    def __init__(
        self,
        models: list[MMSTTSModel],
        queue_count: int,
        max_parallel_generations: int,
        fallback_to_piper: bool,
    ):
        self.models = models
        self.worker_count = max(1, len(models))
        self.queue_count = max(1, min(queue_count, self.worker_count))
        self._synthesize_semaphore = asyncio.Semaphore(max(1, max_parallel_generations))
        self._fallback_to_piper = fallback_to_piper
        self.queues: list[asyncio.Queue[dict[str, Any]]] = [
            asyncio.Queue() for _ in range(self.queue_count)
        ]
        self.workers: list[asyncio.Task] = []
        self._started = False

    async def initialize(self) -> None:
        seen_models: set[int] = set()
        for model in self.models:
            model_key = id(model)
            if model_key in seen_models:
                continue
            seen_models.add(model_key)
            await model.initialize()
        if self._started:
            return
        self.workers = [
            asyncio.create_task(self._worker_loop(worker_id=i))
            for i in range(self.worker_count)
        ]
        self._started = True

    async def _synthesize_mms_with_fallback(
        self,
        model: MMSTTSModel,
        text: str,
        mms_language: str,
        mms_voice: Optional[str],
        fallback_language: str,
        prompt_audio: Optional[str],
        prompt_text: Optional[str],
        trace_id: Optional[str],
    ) -> bytes:
        try:
            return await model.synthesize(
                text=text,
                language=mms_language,
                voice=mms_voice,
                prompt_audio=prompt_audio,
                prompt_text=prompt_text,
                trace_id=trace_id,
            )
        except Exception as exc:
            msg = str(exc).lower()
            should_fallback = (
                self._fallback_to_piper
                and (
                    "narrow(): length must be non-negative" in msg
                    or "non-roman" in msg
                    or "uroman" in msg
                )
            )
            if not should_fallback:
                raise

            logger.warning(
                "MMS chunk failed for language=%s (%s). Falling back to Piper.",
                fallback_language,
                exc,
            )
            return await piper_model.synthesize(
                text=text,
                language=fallback_language,
                voice=None,
                prompt_audio=prompt_audio,
                prompt_text=prompt_text,
            )

    async def _worker_loop(self, worker_id: int) -> None:
        queue_idx = worker_id % self.queue_count
        queue = self.queues[queue_idx]
        model = self.models[worker_id]
        while True:
            item = await queue.get()
            if item is None:
                queue.task_done()
                break
            request_id = item["request_id"]
            chunk_idx = item["chunk_idx"]
            chunk_text = item["chunk_text"]
            future: asyncio.Future = item["future"]
            synth_kwargs = item["synth_kwargs"]
            logger.info(
                "[%s] mms_worker=%d queue=%d chunk=%d start (%d chars)",
                request_id,
                worker_id,
                queue_idx,
                chunk_idx + 1,
                len(chunk_text),
            )
            try:
                async with self._synthesize_semaphore:
                    wav = await self._synthesize_mms_with_fallback(
                        model=model,
                        text=chunk_text,
                        **synth_kwargs,
                    )
                if not future.done():
                    future.set_result(wav)
            except Exception as exc:
                logger.exception(
                    "[%s] mms_worker=%d chunk=%d failed type=%s repr=%r",
                    request_id,
                    worker_id,
                    chunk_idx + 1,
                    type(exc).__name__,
                    exc,
                )
                if not future.done():
                    future.set_exception(exc)
            finally:
                queue.task_done()

    async def synthesize_chunks(
        self,
        chunks: list[str],
        request_id: str,
        **synth_kwargs: Any,
    ) -> list[bytes]:
        if not self._started:
            await self.initialize()
        loop = asyncio.get_running_loop()
        futures: list[asyncio.Future[bytes]] = []
        for i, chunk_text in enumerate(chunks):
            future: asyncio.Future[bytes] = loop.create_future()
            queue_idx = i % self.queue_count
            futures.append(future)
            await self.queues[queue_idx].put(
                {
                    "request_id": request_id,
                    "chunk_idx": i,
                    "chunk_text": chunk_text,
                    "future": future,
                    "synth_kwargs": synth_kwargs,
                }
            )

        gathered = await asyncio.gather(*futures, return_exceptions=True)
        errors: list[str] = []
        ordered_wavs: list[bytes] = []
        for idx, item in enumerate(gathered):
            if isinstance(item, Exception):
                errors.append(f"chunk={idx + 1} type={type(item).__name__} repr={item!r}")
            else:
                ordered_wavs.append(item)
        if errors:
            raise RuntimeError(f"[{request_id}] chunk failures: " + "; ".join(errors))
        return ordered_wavs

    async def close(self) -> None:
        for queue in self.queues:
            await queue.put(None)
        if self.workers:
            await asyncio.gather(*self.workers, return_exceptions=True)
        self.workers = []
        self._started = False

        seen_models: set[int] = set()
        for model in self.models:
            model_key = id(model)
            if model_key in seen_models:
                continue
            seen_models.add(model_key)
            await model.cleanup()


# ═════════════════════════════════════════════════════════════════════════════
# Worker
# ═════════════════════════════════════════════════════════════════════════════

class PiperTTSWorker:
    """Worker for routed TTS requests."""

    def __init__(self):
        self.queue = QueueHandler()
        # self.minio_handler = MinioHandler()  # DISABLED: MinIO upload commented out
        self.tmp_audio_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "tmp_tts_outputs",
        )
        os.makedirs(self.tmp_audio_dir, exist_ok=True)
        self.mms_chunk_pool: Optional[MMSChunkQueuePool] = None
        self._handled_request_count = 0
        self._vram_release_lock = asyncio.Lock()
        self._last_vram_release_ts = 0.0
        self._vram_watchdog_task: Optional[asyncio.Task] = None
        if MMS_ENABLE_PARALLEL_CHUNKING:
            worker_count = max(1, MMS_MAX_CONCURRENT_CHUNKS)
            queue_count = max(1, MMS_CHUNK_QUEUE_COUNT)
            if MMS_MODEL_REPLICA_PER_WORKER:
                mms_models = [MMSTTSModel() for _ in range(worker_count)]
            else:
                mms_models = [mms_model for _ in range(worker_count)]
            max_parallel_generations = (
                MMS_MAX_PARALLEL_GENERATIONS
                if MMS_MAX_PARALLEL_GENERATIONS > 0
                else worker_count
            )
            self.mms_chunk_pool = MMSChunkQueuePool(
                mms_models,
                queue_count=queue_count,
                max_parallel_generations=max_parallel_generations,
                fallback_to_piper=process_tts.enable_mms_fallback_to_piper,
            )

    @staticmethod
    def _parse_nvidia_smi_pid_usage(lines: str, tracked_pids: set[int]) -> int:
        total = 0
        for raw_line in lines.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = [part.strip() for part in line.split(",", 1)]
            if len(parts) != 2:
                continue
            try:
                pid = int(parts[0])
            except ValueError:
                continue
            if pid not in tracked_pids:
                continue
            token = parts[1].split()[0]
            if token.upper() == "N/A":
                continue
            try:
                total += int(token)
            except ValueError:
                continue
        return total

    @staticmethod
    def _parse_nvidia_smi_compute_usage_values(lines: str) -> list[int]:
        values: list[int] = []
        for raw_line in lines.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = [part.strip() for part in line.split(",", 1)]
            if len(parts) != 2:
                continue
            token = parts[1].split()[0]
            if token.upper() == "N/A":
                continue
            try:
                values.append(int(token))
            except ValueError:
                continue
        return values

    @staticmethod
    def _parse_nvidia_smi_gpu_usage(lines: str) -> int:
        total = 0
        for raw_line in lines.splitlines():
            token = raw_line.strip().split()[0] if raw_line.strip() else ""
            if not token or token.upper() == "N/A":
                continue
            try:
                total += int(token)
            except ValueError:
                continue
        return total

    def _tracked_container_pids(self) -> set[int]:
        current_pid = os.getpid()
        pids: set[int] = set()

        def collect_namespace_pids(pid: int) -> None:
            pids.add(pid)
            status_path = Path(f"/proc/{pid}/status")
            try:
                with status_path.open("r", encoding="utf-8") as f:
                    for raw_line in f:
                        if not raw_line.startswith("NSpid:"):
                            continue
                        for token in raw_line.split()[1:]:
                            try:
                                pids.add(int(token))
                            except ValueError:
                                continue
                        break
            except Exception:
                return

        collect_namespace_pids(current_pid)
        try:
            current = psutil.Process(current_pid)
            for child in current.children(recursive=True):
                collect_namespace_pids(child.pid)
        except Exception:
            pass
        return pids

    def _get_current_vram_mb(self) -> tuple[Optional[int], str]:
        try:
            tracked_pids = self._tracked_container_pids()
            process_query = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_gpu_memory",
                    "--format=csv,noheader,nounits",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=2,
            )
            if process_query.returncode == 0:
                used_mb = self._parse_nvidia_smi_pid_usage(process_query.stdout, tracked_pids)
                if used_mb > 0:
                    return used_mb, "container_processes"
                if TTS_VRAM_SINGLE_COMPUTE_FALLBACK:
                    values = self._parse_nvidia_smi_compute_usage_values(process_query.stdout)
                    if len(values) == 1:
                        return values[0], "single_compute_process_fallback"

            if TTS_VRAM_FALLBACK_TO_GPU_TOTAL:
                gpu_query = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
                if gpu_query.returncode == 0:
                    used_mb = self._parse_nvidia_smi_gpu_usage(gpu_query.stdout)
                    return used_mb, "gpu_total_fallback"
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return None, "unavailable"
        except Exception:
            return None, "unavailable"
        return None, "unavailable"

    async def _release_vram_now(self, request_id: str, reason: str) -> None:
        async with self._vram_release_lock:
            now = time.time()
            if (
                TTS_VRAM_RELEASE_COOLDOWN_SEC > 0
                and (now - self._last_vram_release_ts) < TTS_VRAM_RELEASE_COOLDOWN_SEC
            ):
                return
            self._last_vram_release_ts = now

            keep_voice = piper_model.voice_name if TTS_RELEASE_KEEP_LAST_PIPER_VOICE else None
            piper_evicted = await piper_model.release_voice_cache(keep_voice=keep_voice)
            mms_released = False
            kokoro_released = 0
            if TTS_RELEASE_ALL_ENGINES:
                try:
                    await mms_model.release_runtime_cache()
                    mms_released = True
                except Exception:
                    mms_released = False
                try:
                    kokoro_released = await kokoro_model.release_runtime_cache()
                except Exception:
                    kokoro_released = 0

            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            after_used_mb, after_scope = self._get_current_vram_mb()
            logger.warning(
                "[%s] VRAM release done reason=%s (piper_evicted=%d keep_last_voice=%s mms_released=%s kokoro_released=%d vram_after_mb=%s scope=%s)",
                request_id,
                reason,
                piper_evicted,
                bool(keep_voice),
                mms_released,
                kokoro_released,
                after_used_mb if after_used_mb is not None else "n/a",
                after_scope,
            )

    async def _maybe_release_vram(self, request_id: str) -> None:
        self._handled_request_count += 1
        used_mb, scope = self._get_current_vram_mb()
        over_vram_limit = TTS_VRAM_LIMIT_MB > 0 and used_mb is not None and used_mb > TTS_VRAM_LIMIT_MB
        if used_mb is not None:
            logger.info(
                "[%s] VRAM usage=%dMB scope=%s limit=%dMB",
                request_id,
                used_mb,
                scope,
                TTS_VRAM_LIMIT_MB,
            )

        should_release = TTS_FORCE_RELEASE_VRAM or over_vram_limit
        if (
            not should_release
            and TTS_RELEASE_VRAM_EVERY_N_REQUESTS > 0
            and self._handled_request_count % TTS_RELEASE_VRAM_EVERY_N_REQUESTS == 0
        ):
            should_release = True
        if not should_release:
            return

        reason = "force_or_periodic"
        if over_vram_limit:
            reason = f"limit_exceeded used={used_mb}MB limit={TTS_VRAM_LIMIT_MB}MB scope={scope}"
        await self._release_vram_now(request_id=request_id, reason=reason)

    async def _vram_watchdog_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(TTS_VRAM_WATCH_INTERVAL_SEC)
                if TTS_VRAM_LIMIT_MB <= 0:
                    continue
                used_mb, scope = self._get_current_vram_mb()
                if used_mb is None:
                    continue
                if used_mb > TTS_VRAM_LIMIT_MB:
                    await self._release_vram_now(
                        request_id="vram-watchdog",
                        reason=f"limit_exceeded used={used_mb}MB limit={TTS_VRAM_LIMIT_MB}MB scope={scope}",
                    )
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.debug("VRAM watchdog error: %s", exc)

    @staticmethod
    def _normalize_lang_code(language: Optional[str]) -> str:
        normalized = str(language or "en").strip().lower()
        return normalized.split("-", 1)[0].split("_", 1)[0]

    @staticmethod
    def _normalize_text_for_tts(text: str, lang_code: str) -> str:
        """
        Keep original text semantics; do not inject punctuation.
        """
        _ = lang_code
        normalized = (text or "").strip()
        return " ".join(normalized.split())

    @staticmethod
    def _resample_wav(wav_bytes: bytes, target_rate: int) -> tuple[bytes, int]:
        if target_rate <= 0:
            return wav_bytes, 0

        with wave.open(io.BytesIO(wav_bytes), "rb") as src_wav:
            channels = src_wav.getnchannels()
            sample_width = src_wav.getsampwidth()
            src_rate = src_wav.getframerate()
            pcm_data = src_wav.readframes(src_wav.getnframes())

        if src_rate == target_rate:
            return wav_bytes, src_rate

        converted, _ = audioop.ratecv(
            pcm_data,
            sample_width,
            channels,
            src_rate,
            target_rate,
            None,
        )

        out_buffer = io.BytesIO()
        with wave.open(out_buffer, "wb") as dst_wav:
            dst_wav.setnchannels(channels)
            dst_wav.setsampwidth(sample_width)
            dst_wav.setframerate(target_rate)
            dst_wav.writeframes(converted)
        return out_buffer.getvalue(), target_rate

    @staticmethod
    def _encode_audio_base64(audio_bytes: bytes) -> tuple[str, str, int, int]:
        """Encode WAV bytes to base64."""
        return (
            base64.b64encode(audio_bytes).decode("utf-8"),
            "identity",
            len(audio_bytes),
            len(audio_bytes),
        )

    @staticmethod
    def _get_sample_rate(wav_bytes: bytes) -> int:
        with wave.open(io.BytesIO(wav_bytes), "rb") as src_wav:
            return src_wav.getframerate()

    async def handle_request(self, message: dict):
        t0 = time.time()
        request_id = message.get("request_id", "unknown")
        language = message.get("language", message.get("lang", "en"))
        voice = message.get("voice", None)
        prompt_audio = message.get("prompt_audio", None)
        prompt_text = message.get("prompt_text", None)
        text_input = message.get("text")
        model_name = str(message.get("model", "")).strip().lower() or "auto"

        try:
            lang_code = self._normalize_lang_code(language)
            if lang_code not in LANG_CODES:
                raise ValueError(
                    f"Unsupported language '{language}'. Supported ISO 639-1: "
                    f"{', '.join(sorted(LANG_CODES.keys()))}"
                )

            required_fields = {"request_id": request_id}
            missing_fields = [
                field for field, value in required_fields.items() if not value
            ]
            if missing_fields:
                raise ValueError(f"Missing required fields: {', '.join(missing_fields)}")

            if not isinstance(text_input, str) or not text_input.strip():
                raise ValueError("Missing required field: text")
            
            #Limit 5000 characters
            if len(text_input.split()) > 5000:
                raise ValueError("Text input is too long")

            route = process_tts.resolve_route(lang_code)
            if route.engine == "piper":
                model_engine = piper_model
            elif route.engine == "mms":
                model_engine = mms_model
            else:
                model_engine = kokoro_model
            
            normalized_text = self._normalize_text_for_tts(text_input, lang_code)

            mms_voice = voice if voice else route.voice

            model_start = time.time()
            if route.engine == "kokoro":
                logger.info(
                    "[%s] text=%d chars → no chunk (%s)",
                    request_id, len(normalized_text), route.engine,
                )
                wav_chunks = [
                    await process_tts.synthesize(
                        text=normalized_text,
                        language=lang_code,
                        voice=voice,
                        prompt_audio=prompt_audio,
                        prompt_text=prompt_text,
                        trace_id=request_id,
                    )
                ]
            elif route.engine == "mms":
                chunks = split_text_into_chunks(
                    normalized_text,
                    max_chars=MMS_MAX_CHUNK_CHARS,
                )
                logger.info(
                    "[%s] text=%d chars → mms chunks=%d (parallel=%s)",
                    request_id,
                    len(normalized_text),
                    len(chunks),
                    MMS_ENABLE_PARALLEL_CHUNKING,
                )
                if len(chunks) == 1:
                    wav_chunks = [
                        await process_tts.synthesize(
                            text=chunks[0],
                            language=lang_code,
                            voice=voice,
                            prompt_audio=prompt_audio,
                            prompt_text=prompt_text,
                            trace_id=request_id,
                        )
                    ]
                elif MMS_ENABLE_PARALLEL_CHUNKING and self.mms_chunk_pool:
                    wav_chunks = await self.mms_chunk_pool.synthesize_chunks(
                        chunks=chunks,
                        request_id=request_id,
                        mms_language=route.language,
                        mms_voice=mms_voice,
                        fallback_language=lang_code,
                        prompt_audio=prompt_audio,
                        prompt_text=prompt_text,
                        trace_id=request_id,
                    )
                else:
                    wav_chunks = []
                    for chunk in chunks:
                        wav_chunks.append(
                            await process_tts.synthesize(
                                text=chunk,
                                language=lang_code,
                                voice=voice,
                                prompt_audio=prompt_audio,
                                prompt_text=prompt_text,
                                trace_id=request_id,
                            )
                        )
            else:
                # Piper keeps chunking path.
                chunks = split_text_into_chunks(
                    normalized_text, max_chars=MAX_CHUNK_CHARS
                )
                logger.info(
                    "[%s] text=%d chars → %d chunk(s)",
                    request_id, len(normalized_text), len(chunks),
                )

                if len(chunks) == 1:
                    wav_chunks = [
                        await process_tts.synthesize(
                            text=chunks[0],
                            language=lang_code,
                            voice=voice,
                            prompt_audio=prompt_audio,
                            prompt_text=prompt_text,
                            trace_id=request_id,
                        )
                    ]
                else:
                    wav_chunks = await schedule_chunks(
                        chunks=chunks,
                        synthesize_fn=process_tts.synthesize,
                        request_id=request_id,
                        language=lang_code,
                        voice=voice,
                        prompt_audio=prompt_audio,
                        prompt_text=prompt_text,
                        trace_id=request_id,
                    )

            # ── Merge chunks into a single WAV ──────────────────────
            model_time = time.time() - model_start
            if len(wav_chunks) == 1:
                wav_bytes = wav_chunks[0]
            else:
                silence_ms = MMS_CHUNK_SILENCE_MS if route.engine == "mms" else CHUNK_SILENCE_MS
                wav_bytes = concatenate_wav_chunks(
                    wav_chunks,
                    target_rate=OUTPUT_SAMPLE_RATE,
                    silence_ms=silence_ms,
                )
                logger.info(
                    "[%s] merged %d chunks → %d bytes",
                    request_id, len(wav_chunks), len(wav_bytes),
                )

            # ── Resample if needed ──────────────────────────────────
            if OUTPUT_SAMPLE_RATE > 0:
                try:
                    wav_bytes, _ = self._resample_wav(wav_bytes, OUTPUT_SAMPLE_RATE)
                except Exception as resample_error:
                    logger.warning("Resample failed (%s): %s", request_id, resample_error)
            output_rate = self._get_sample_rate(wav_bytes)
            if not output_rate:
                output_rate = model_engine.sample_rate or OUTPUT_SAMPLE_RATE

            selected_model = route.engine
            selected_voice = (
                mms_voice or route.language
                if route.engine == "mms"
                else model_engine.voice_name
            )
            audio_base64, audio_encoding, payload_size, original_size = self._encode_audio_base64(
                wav_bytes
            )
            wav_url = ""
            # DISABLED: MinIO upload commented out
            # if self.minio_handler.is_available():
            #     tmp_wav_path = os.path.join(self.tmp_audio_dir, f"{request_id}.wav")
            #     try:
            #         with open(tmp_wav_path, "wb") as wav_file:
            #             wav_file.write(wav_bytes)
            #
            #         wav_url, uploaded = await self.minio_handler.upload_async(
            #             tmp_wav_path,
            #             request_id,
            #             folder="tts_results",
            #         )
            #         if uploaded:
            #             logger.info("[%s] WAV uploaded: %s", request_id, wav_url)
            #         else:
            #             logger.warning("[%s] WAV upload failed", request_id)
            #     except Exception as upload_error:
            #         logger.error("[%s] WAV upload error: %s", request_id, upload_error)
            #     finally:
            #         try:
            #             if os.path.exists(tmp_wav_path):
            #                 os.remove(tmp_wav_path)
            #         except Exception as cleanup_error:
            #             logger.warning(
            #                 "[%s] Failed to cleanup temp WAV: %s",
            #                 request_id,
            #                 cleanup_error,
            #             )
            # else:
            #     logger.warning("[%s] MinIO is not available, skip WAV upload", request_id)

            if TTS_DEBUG_SAVE_AUDIO:
                with open("audio.wav", "wb") as f:
                    f.write(wav_bytes)

            t1 = time.time()
            result = {
                "request_id": request_id,
                "status": "success",
                "total_time": t1 - t0,
                "model_time": model_time,
                "is_success": True,
                "model": selected_model,
                "language": language,
                "voice": selected_voice,
                "text": normalized_text,
                "audio_base64": audio_base64,
                "audio_format": "wav",
                "audio_encoding": audio_encoding,
                "sample_rate": output_rate,
                "audio_size_bytes": payload_size,
                "audio_original_size_bytes": original_size,
                "audio_url": wav_url,
                "metadata": message,
            }
            await self._maybe_release_vram(request_id)
            return result
        except Exception as e:
            logger.error(f"Error processing message: {e}")
            t1 = time.time()
            result = {
                "request_id": request_id,
                "status": "error",
                "is_success": False,
                "total_time": t1 - t0,
                "model_time": 0,
                "model": model_name,
                "language": language,
                "voice": voice,
                "text": text_input,
                "error_status": str(e),
                "metadata": message,
            }
            await self._maybe_release_vram(request_id)
            return result

    async def run(self):
        """Run the worker - main entry point"""
        if setproctitle:
            setproctitle.setproctitle("TTS Worker")
        logger.info("🚀 Starting TTS Worker...")
        logger.info(
            "⚙️  Chunking config: max_concurrent=%d, max_chunk_chars=%d, silence_ms=%d",
            MAX_CONCURRENT_TTS, MAX_CHUNK_CHARS, CHUNK_SILENCE_MS,
        )
        logger.info(
            "⚙️  MMS chunk config: enabled=%s max_chunk_chars=%d workers=%d queues=%d replica_per_worker=%s max_parallel_generations=%d silence_ms=%d",
            MMS_ENABLE_PARALLEL_CHUNKING,
            MMS_MAX_CHUNK_CHARS,
            MMS_MAX_CONCURRENT_CHUNKS,
            MMS_CHUNK_QUEUE_COUNT,
            MMS_MODEL_REPLICA_PER_WORKER,
            (
                MMS_MAX_PARALLEL_GENERATIONS
                if MMS_MAX_PARALLEL_GENERATIONS > 0
                else MMS_MAX_CONCURRENT_CHUNKS
            ),
            MMS_CHUNK_SILENCE_MS,
        )
        logger.info(
            "⚙️  VRAM guard: limit_mb=%d watchdog=%s interval=%.1fs cooldown=%.1fs fallback_total=%s single_compute_fallback=%s release_all_engines=%s",
            TTS_VRAM_LIMIT_MB,
            TTS_VRAM_WATCHDOG_ENABLED,
            TTS_VRAM_WATCH_INTERVAL_SEC,
            TTS_VRAM_RELEASE_COOLDOWN_SEC,
            TTS_VRAM_FALLBACK_TO_GPU_TOTAL,
            TTS_VRAM_SINGLE_COMPUTE_FALLBACK,
            TTS_RELEASE_ALL_ENGINES,
        )

        try:
            await piper_model.initialize()
            if TTS_WARMUP_KOKORO_ENABLED:
                for warmup_lang in KOKORO_WARMUP_LANGS:
                    try:
                        t_start = time.time()
                        await kokoro_model.warmup_language(warmup_lang)
                        logger.info(
                            "✅ Kokoro warmup done for %s in %.2fs",
                            warmup_lang,
                            time.time() - t_start,
                        )
                    except Exception as warmup_error:
                        logger.warning("⚠️ Kokoro warmup failed for %s: %s", warmup_lang, warmup_error)
            else:
                logger.info("⚙️  Kokoro warmup disabled")

            if TTS_WARMUP_MMS_ENABLED:
                mms_warmup_langs = MMS_WARMUP_LANGS or [mms_model.default_language]
                for warmup_lang in mms_warmup_langs:
                    try:
                        t_start = time.time()
                        await mms_model.warmup_language(warmup_lang)
                        logger.info(
                            "✅ MMS warmup done for %s in %.2fs",
                            warmup_lang,
                            time.time() - t_start,
                        )
                    except Exception as warmup_error:
                        logger.warning("⚠️ MMS warmup failed for %s: %s", warmup_lang, warmup_error)
            else:
                logger.info("⚙️  MMS warmup disabled")
            if self.mms_chunk_pool:
                await self.mms_chunk_pool.initialize()
            if TTS_VRAM_WATCHDOG_ENABLED and TTS_VRAM_LIMIT_MB > 0:
                self._vram_watchdog_task = asyncio.create_task(self._vram_watchdog_loop())
            await self.queue.consume_messages_with_timeout_protection(self.handle_request)
            logger.info("✅ Worker ready, waiting for messages...")
            await asyncio.Event().wait()
        except KeyboardInterrupt:
            logger.info("🛑 Shutting down...")
        finally:
            if self._vram_watchdog_task:
                self._vram_watchdog_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._vram_watchdog_task
            if self.mms_chunk_pool:
                await self.mms_chunk_pool.close()
            await piper_model.cleanup()
            await mms_model.cleanup()
            await kokoro_model.cleanup()
            await self.queue.close()


async def main():
    """Main entry point"""
    worker = PiperTTSWorker()
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
