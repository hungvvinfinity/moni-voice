import asyncio
import os
import logging
import gc
import contextlib
import base64
import time
import io
import tempfile
import requests
import urllib.parse
from pathlib import Path
from typing import Optional, Tuple, Any, Dict
import psutil

import torch
import soundfile as sf
from dotenv import load_dotenv
from queue_handler import QueueHandler
from structured_logging import StructuredLogManager
from cache_db import cache_db
from minio_handler import MinioHandler
import hashlib

try:
    import setproctitle  # type: ignore[reportMissingImports]
except ImportError:  # pragma: no cover
    setproctitle = None

load_dotenv()

logging.basicConfig(
    level=getattr(logging, os.getenv('LOG_LEVEL', 'INFO').upper()),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def _env_bool_var(name: str, fallback_name: str, default: str = "0") -> bool:
    val = os.getenv(name)
    if val is None:
        val = os.getenv(fallback_name, default)
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


# Config variables
OMNIVOICE_MODEL_PATH = os.getenv("OMNIVOICE_MODEL_PATH", "k2-fsa/OmniVoice")
OMNIVOICE_DEVICE = os.getenv("OMNIVOICE_DEVICE", os.getenv("MMS_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
OMNIVOICE_DTYPE = os.getenv("OMNIVOICE_DTYPE", "float16")

OMNIVOICE_NUM_STEPS = int(os.getenv("OMNIVOICE_NUM_STEPS", "32"))
OMNIVOICE_GUIDANCE_SCALE = float(os.getenv("OMNIVOICE_GUIDANCE_SCALE", "2.0"))
OMNIVOICE_SPEED = float(os.getenv("OMNIVOICE_SPEED", "1.0"))
OMNIVOICE_DEFAULT_REF_AUDIO = os.getenv("OMNIVOICE_DEFAULT_REF_AUDIO", "")

OMNIVOICE_VRAM_LIMIT_MB = max(0, int(os.getenv("OMNIVOICE_VRAM_LIMIT_MB", os.getenv("TTS_VRAM_LIMIT_MB", "4000"))))
OMNIVOICE_VRAM_WATCHDOG_ENABLED = _env_bool_var("OMNIVOICE_VRAM_WATCHDOG_ENABLED", "TTS_VRAM_WATCHDOG_ENABLED", "1")
OMNIVOICE_VRAM_WATCH_INTERVAL_SEC = max(0.2, float(os.getenv("OMNIVOICE_VRAM_WATCH_INTERVAL_SEC", os.getenv("TTS_VRAM_WATCH_INTERVAL_SEC", "1"))))
OMNIVOICE_VRAM_RELEASE_COOLDOWN_SEC = max(0.0, float(os.getenv("OMNIVOICE_VRAM_RELEASE_COOLDOWN_SEC", os.getenv("TTS_VRAM_RELEASE_COOLDOWN_SEC", "3"))))
OMNIVOICE_VRAM_FALLBACK_TO_GPU_TOTAL = _env_bool_var("OMNIVOICE_VRAM_FALLBACK_TO_GPU_TOTAL", "TTS_VRAM_FALLBACK_TO_GPU_TOTAL", "0")
OMNIVOICE_VRAM_SINGLE_COMPUTE_FALLBACK = _env_bool_var("OMNIVOICE_VRAM_SINGLE_COMPUTE_FALLBACK", "TTS_VRAM_SINGLE_COMPUTE_FALLBACK", "0")
OMNIVOICE_FORCE_RELEASE_VRAM = _env_bool_var("OMNIVOICE_FORCE_RELEASE_VRAM", "TTS_FORCE_RELEASE_VRAM", "0")
OMNIVOICE_OUTPUT_FORMAT = "m4a"
OMNIVOICE_OUTPUT_EXT = ".m4a"

from models.omnivoice_tts import OmniVoiceTTSModel


class OmniVoiceWorker:
    """Worker for OmniVoice TTS requests."""

    def __init__(self):
        self.host_pid = self._query_registered_host_pid()
        logger.info("🐳 Docker container registered Host PID: %s", self.host_pid)

        self.queue = QueueHandler()
        self.model = None
        self._handled_request_count = 0
        self._vram_release_lock = asyncio.Lock()
        self._last_vram_release_ts = 0.0
        self._vram_watchdog_task: Optional[asyncio.Task] = None
        
        # Structured JSONL logging
        self._structured_log = StructuredLogManager(
            vram_probe=self._get_current_vram_mb,
            vram_limit_mb=OMNIVOICE_VRAM_LIMIT_MB,
        )
        self.queue.set_structured_logger(self._structured_log)
        
        self.minio = MinioHandler()

    def _query_registered_host_pid(self) -> Optional[int]:
        """Query kernel for container's registered Host PID."""
        try:
            status_path = Path("/proc/self/status")
            if status_path.exists():
                with status_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        if line.startswith("NSpid:"):
                            return int(line.split()[1])
        except Exception as e:
            logger.error("Failed to query registered Host PID: %s", e)
        return None

    def _get_current_host_pid(self, container_pid: int) -> Optional[int]:
        try:
            status_path = Path(f"/proc/{container_pid}/status")
            if status_path.exists():
                with status_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        if line.startswith("NSpid:"):
                            tokens = line.split()[1:]
                            if tokens:
                                return int(tokens[0])
                            break
        except Exception:
            pass
        return None

    def _get_all_container_host_pids(self) -> set[int]:
        host_pids = set()
        main_host_pid = self.host_pid or self._get_current_host_pid(os.getpid())
        if main_host_pid:
            host_pids.add(main_host_pid)
        try:
            current_process = psutil.Process(os.getpid())
            for child in current_process.children(recursive=True):
                child_host_pid = self._get_current_host_pid(child.pid)
                if child_host_pid:
                    host_pids.add(child_host_pid)
        except Exception:
            pass
        return host_pids

    def _get_current_vram_mb(self) -> Tuple[Optional[int], str]:
        try:
            from nvitop import Device
        except ImportError:
            logger.warning("nvitop library not available. Falling back to None.")
            return None, "nvitop_missing"

        try:
            devices = Device.all()
            if not devices:
                return None, "unavailable"

            try:
                gpu_index = int(os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
                if gpu_index >= len(devices) or gpu_index < 0:
                    gpu_index = 0
            except Exception:
                gpu_index = 0

            device = devices[gpu_index]

            if OMNIVOICE_VRAM_FALLBACK_TO_GPU_TOTAL:
                total_gpu_vram = int(device.memory_used() / (1024 * 1024))
                return total_gpu_vram, "gpu_total_nvitop"

            container_host_pids = self._get_all_container_host_pids()
            processes = device.processes()
            container_vram_bytes = 0

            for host_pid in container_host_pids:
                if host_pid in processes:
                    container_vram_bytes += processes[host_pid].gpu_memory()

            used_mb = int(container_vram_bytes / (1024 * 1024))
            
            if not OMNIVOICE_VRAM_FALLBACK_TO_GPU_TOTAL and not OMNIVOICE_VRAM_SINGLE_COMPUTE_FALLBACK:
                return used_mb, "container_processes_nvitop"

            if used_mb > 0:
                return used_mb, "container_processes_nvitop"

            if OMNIVOICE_VRAM_SINGLE_COMPUTE_FALLBACK and len(processes) == 1:
                single_pid = list(processes.keys())[0]
                single_vram = processes[single_pid].gpu_memory()
                return int(single_vram / (1024 * 1024)), "single_compute_fallback_nvitop"

            total_gpu_vram = int(device.memory_used() / (1024 * 1024))
            return total_gpu_vram, "gpu_total_fallback_nvitop"

        except Exception as exc:
            logger.error("Failed to query VRAM via nvitop: %s", exc)
            return None, "unavailable"

    async def _release_vram_now(
        self,
        request_id: str,
        reason: str,
        release_reason: str = "manual",
        force: bool = False,
    ) -> None:
        async with self._vram_release_lock:
            now = time.time()
            if not force and (
                OMNIVOICE_VRAM_RELEASE_COOLDOWN_SEC > 0
                and (now - self._last_vram_release_ts) < OMNIVOICE_VRAM_RELEASE_COOLDOWN_SEC
            ):
                return
            self._last_vram_release_ts = now

            requests_before = self._structured_log.buffer.snapshot()
            vram_before_mb, vram_before_scope = self._get_current_vram_mb()
            release_t0 = time.perf_counter()

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            after_used_mb, after_scope = self._get_current_vram_mb()
            release_duration = time.perf_counter() - release_t0
            logger.warning(
                "[%s] VRAM release done reason=%s (vram_after_mb=%s scope=%s)",
                request_id,
                reason,
                after_used_mb if after_used_mb is not None else "n/a",
                after_scope,
            )

            try:
                self._structured_log.emit_cache_release(
                    release_reason=release_reason,
                    release_duration_sec=release_duration,
                    vram_before_mb=vram_before_mb,
                    vram_before_scope=vram_before_scope,
                    vram_after_mb=after_used_mb,
                    vram_after_scope=after_scope,
                    requests_before=requests_before,
                    requests_after=self._structured_log.buffer.snapshot(),
                    request_id=request_id if request_id != "vram-watchdog" else None,
                )
            except Exception as exc:
                logger.warning("[json-log] cache_release emit failed: %s", exc)

    async def _maybe_release_vram(self, request_id: str) -> None:
        self._handled_request_count += 1
        used_mb, scope = self._get_current_vram_mb()
        over_vram_limit = OMNIVOICE_VRAM_LIMIT_MB > 0 and used_mb is not None and used_mb > OMNIVOICE_VRAM_LIMIT_MB
        if used_mb is not None:
            logger.info(
                "[%s] VRAM usage=%dMB scope=%s limit=%dMB",
                request_id,
                used_mb,
                scope,
                OMNIVOICE_VRAM_LIMIT_MB,
            )

        should_release = OMNIVOICE_FORCE_RELEASE_VRAM or over_vram_limit
        if not should_release:
            return

        if over_vram_limit:
            release_reason = "limit_exceeded_request"
            reason = f"limit_exceeded used={used_mb}MB limit={OMNIVOICE_VRAM_LIMIT_MB}MB scope={scope}"
            await self._release_vram_now(
                request_id=request_id,
                reason=reason,
                release_reason=release_reason,
                force=True,
            )
        else:
            release_reason = "force"
            reason = "force"
            await self._release_vram_now(
                request_id=request_id,
                reason=reason,
                release_reason=release_reason,
                force=False,
            )

    async def _vram_watchdog_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(OMNIVOICE_VRAM_WATCH_INTERVAL_SEC)
                if OMNIVOICE_VRAM_LIMIT_MB <= 0:
                    continue
                used_mb, scope = self._get_current_vram_mb()
                if used_mb is None:
                    continue
                if used_mb > OMNIVOICE_VRAM_LIMIT_MB:
                    await self._release_vram_now(
                        request_id="vram-watchdog",
                        reason=f"limit_exceeded used={used_mb}MB limit={OMNIVOICE_VRAM_LIMIT_MB}MB scope={scope}",
                        release_reason="limit_exceeded_watchdog",
                        force=True,
                    )
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.debug("VRAM watchdog error: %s", exc)
                try:
                    self._structured_log.emit_service_error(
                        exc=exc,
                        error_origin="vram_watchdog",
                        request_id=None,
                    )
                except Exception as inner_exc:
                    logger.warning("[json-log] service_error emit failed: %s", inner_exc)

    async def _background_cache_upload(self, audio_bytes: bytes, request_id: str, cache_key: Optional[str], language: Optional[str], text_input: str, folder: str):
        """Uploads to MinIO and saves to Postgres in the background."""
        try:
            minio_url = ""
            if self.minio.is_available():
                tmp_audio_path = os.path.join(tempfile.gettempdir(), f"{request_id}{OMNIVOICE_OUTPUT_EXT}")
                with open(tmp_audio_path, "wb") as f:
                    f.write(audio_bytes)
                filename = cache_key if cache_key else request_id
                minio_url, success = await self.minio.upload_async(tmp_audio_path, request_id, folder=folder, filename=filename)
                if os.path.exists(tmp_audio_path):
                    os.remove(tmp_audio_path)
            
            if cache_key and minio_url and isinstance(text_input, str):
                await cache_db.set_cache(cache_key, language, text_input, minio_url, audio_data=audio_bytes)
                logger.info(f"[{request_id}] Background dual-cache upload complete (MinIO + Postgres SSD): {minio_url}")
        except Exception as e:
            logger.error(f"[{request_id}] Background cache upload failed: {e}")

    def _prepare_ref_audio(self, ref_audio: Optional[str], fallback: bool = True) -> Tuple[Optional[str], bool]:
        """Prepares the reference audio file.
        Returns:
            Tuple[local_path, is_temp_file]
        """
        resolved_path = None
        is_temp = False

        if not ref_audio:
            if fallback and OMNIVOICE_DEFAULT_REF_AUDIO and Path(OMNIVOICE_DEFAULT_REF_AUDIO).exists():
                ref_audio = OMNIVOICE_DEFAULT_REF_AUDIO
                logger.info("Using default reference audio: %s", ref_audio)
            else:
                return None, False
        else:
            # Case 1: Base64 string
            if ref_audio.startswith("data:") or ";base64," in ref_audio or ref_audio.startswith("UklGR"):
                if ";base64," in ref_audio:
                    _, base64_data = ref_audio.split(";base64,", 1)
                else:
                    base64_data = ref_audio
                
                missing_padding = len(base64_data) % 4
                if missing_padding:
                    base64_data += "=" * (4 - missing_padding)

                audio_bytes = base64.b64decode(base64_data)
                
                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
                temp_file.write(audio_bytes)
                temp_file.close()
                resolved_path = temp_file.name
                is_temp = True

            # Case 2: URL
            elif urllib.parse.urlparse(ref_audio).scheme in ("http", "https"):
                parsed = urllib.parse.urlparse(ref_audio)
                logger.info(f"Downloading reference audio from URL: {ref_audio}")
                response = requests.get(ref_audio, timeout=10)
                response.raise_for_status()
                
                suffix = ".wav"
                path_suffix = Path(parsed.path).suffix
                if path_suffix in (".wav", ".mp3", ".flac", ".ogg", ".m4a"):
                    suffix = path_suffix

                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                temp_file.write(response.content)
                temp_file.close()
                resolved_path = temp_file.name
                is_temp = True

            # Case 3: Local file path
            else:
                local_path = Path(ref_audio)
                if local_path.is_absolute() and local_path.exists():
                    resolved_path = str(local_path)
                else:
                    sibling_path = Path(__file__).parent.parent / ref_audio
                    if sibling_path.exists():
                        resolved_path = str(sibling_path)
                    else:
                        cwd_path = Path.cwd() / ref_audio
                        if cwd_path.exists():
                            resolved_path = str(cwd_path)
                
                if not resolved_path:
                    raise FileNotFoundError(f"Reference audio file not found: {ref_audio}")

        # Check if the resolved file is not a WAV file (e.g. MP3)
        if resolved_path and not resolved_path.lower().endswith(".wav"):
            try:
                from pydub import AudioSegment
                logger.info(f"Converting non-WAV reference audio {resolved_path} to WAV...")
                audio = AudioSegment.from_file(resolved_path)
                
                temp_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
                audio.export(temp_wav.name, format="wav")
                temp_wav.close()
                
                # If the original resolved_path was a temporary file, delete it
                if is_temp:
                    try:
                        os.remove(resolved_path)
                    except Exception:
                        pass
                
                resolved_path = temp_wav.name
                is_temp = True
            except Exception as conv_err:
                logger.warning(f"Failed to convert {resolved_path} to WAV via pydub: {conv_err}. Attempting to pass original file.")

        return resolved_path, is_temp

    async def _wav_to_m4a(self, wav_bytes: bytes) -> bytes:
        t0 = time.perf_counter()
        try:
            process = await asyncio.create_subprocess_exec(
                'ffmpeg', '-y', '-i', 'pipe:0',
                '-f', 'ipod',
                '-movflags', 'frag_keyframe+empty_moov+default_base_moof',
                '-c:a', 'aac',
                '-b:a', '64k',
                'pipe:1',
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await process.communicate(input=wav_bytes)
            if process.returncode != 0:
                err_msg = stderr.decode('utf-8', errors='ignore')
                logger.error(f"ffmpeg error (code {process.returncode}): {err_msg}")
                raise RuntimeError(f"ffmpeg conversion failed: {err_msg}")
            
            dur = time.perf_counter() - t0
            logger.info(f"Converted WAV to AAC M4A: {len(wav_bytes)} bytes -> {len(stdout)} bytes in {dur*1000:.2f}ms")
            return stdout
        except Exception as e:
            logger.error(f"Failed to convert WAV to AAC M4A: {e}")
            raise

    async def initialize(self) -> None:
        """Initialize OmniVoice model"""
        logger.info("Initializing OmniVoice model wrapper...")
        self.model = OmniVoiceTTSModel()
        await self.model.initialize()
        await cache_db.connect()
        import aiohttp
        self.http_session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(keepalive_timeout=300, limit=100)
        )
        
        # Eager Self-Healing (Sync Missing Files)
        if self.minio.is_available():
            logger.info("Checking MinIO for missing cache files on SSD...")
            objects = await self.minio.list_objects_async("tts_data/")
            existing_keys = await cache_db.get_all_keys()
            
            missing_objects = []
            for obj_name in objects:
                if not obj_name.endswith(OMNIVOICE_OUTPUT_EXT):
                    continue
                cache_key = obj_name.replace("tts_data/", "").replace(OMNIVOICE_OUTPUT_EXT, "")
                if cache_key not in existing_keys:
                    missing_objects.append((obj_name, cache_key))
            
            if missing_objects:
                logger.info(f"Found {len(missing_objects)} missing files on SSD. Downloading from MinIO...")
                recovered_count = 0
                for obj_name, cache_key in missing_objects:
                    audio_bytes = await self.minio.download_object_async(obj_name)
                    if audio_bytes:
                        minio_url = f"https://{self.minio.endpoint}/{self.minio.bucket_name}/{obj_name}"
                        await cache_db.set_cache(
                            cache_key=cache_key,
                            language="vi",
                            text="[Recovered from MinIO]",
                            minio_url=minio_url,
                            audio_data=audio_bytes
                        )
                        recovered_count += 1
                logger.info(f"Eager Self-Healing complete. Recovered {recovered_count} files from MinIO.")
            else:
                logger.info("SSD Cache is fully synced with MinIO. No eager healing needed.")
            
        logger.info("OmniVoice model loaded successfully.")

    async def handle_request(self, message: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.time()
        request_id = message.get("request_id", "unknown")
        text_input = message.get("text")
        
        # Reference audio for voice cloning
        ref_audio = message.get("ref_audio", None)
        ref_text = message.get("ref_text", None)
        
        # Stylization details for voice design
        instruct = message.get("instruct", None)
        language = message.get("language", message.get("lang", None))
        
        # Generation parameters (with default fallbacks)
        num_step = int(message.get("num_step", OMNIVOICE_NUM_STEPS))
        guidance_scale = float(message.get("guidance_scale", OMNIVOICE_GUIDANCE_SCALE))
        speed = float(message.get("speed", OMNIVOICE_SPEED))
        duration = message.get("duration", None)
        if duration is not None:
            duration = float(duration)

        try:
            self._structured_log.record_request(
                request_id=request_id,
                lang_code=str(language or ""),
                text=text_input if isinstance(text_input, str) else "",
            )
        except Exception as buf_exc:
            logger.warning("[json-log] record_request failed: %s", buf_exc)

        # Build a robust cache key that includes all parameters affecting audio generation
        cache_key = None
        if text_input and isinstance(text_input, str):
            import json
            cache_params = {
                "text": text_input,
                "ref_audio": ref_audio[:256] + str(len(ref_audio)) if isinstance(ref_audio, str) else str(ref_audio),
                "ref_text": ref_text,
                "instruct": instruct,
                "language": language,
                "num_step": num_step,
                "guidance_scale": guidance_scale,
                "speed": speed,
                "duration": duration,
                "output_format": OMNIVOICE_OUTPUT_FORMAT,
            }
            # Add extra generation kwargs and type
            for key in ["type", "denoise", "preprocess_prompt", "postprocess_output", "position_temperature", "class_temperature", "layer_penalty_factor", "audio_chunk_duration", "audio_chunk_threshold"]:
                if key in message:
                    cache_params[key] = message[key]
            
            cache_key_raw = json.dumps(cache_params, sort_keys=True)
            cache_key = hashlib.md5(cache_key_raw.encode("utf-8")).hexdigest()

        # Check Cache
        if cache_key:
            t_cache_start = time.time()
            minio_url, cached_audio_bytes = await cache_db.get_cache(cache_key)
            t_db_end = time.time()
            logger.info(f"[{request_id}] Postgres check took {t_db_end - t_cache_start:.3f}s")
            if minio_url:
                try:
                    if cached_audio_bytes:
                        logger.info(f"[{request_id}] Cache HIT! Fetching audio from Postgres SSD (Fast path)")
                    else:
                        logger.info(f"[{request_id}] Cache HIT (Fallback)! Fetching audio from MinIO URL: {minio_url}")
                        # Download audio from MinIO using persistent session for speed
                        if not getattr(self, "http_session", None):
                            import aiohttp
                            self.http_session = aiohttp.ClientSession()
                        
                        async with self.http_session.get(minio_url, timeout=10) as resp:
                            resp.raise_for_status()
                            cached_audio_bytes = await resp.read()
                    
                    audio_base64 = base64.b64encode(cached_audio_bytes).decode("utf-8")
                    
                    t1 = time.time()
                    result = {
                        "request_id": request_id,
                        "status": "success",
                        "total_time": t1 - t0,
                        "model_time": 0.0,
                        "conversion_time": 0.0,
                        "is_success": True,
                        "is_cached": True,
                        "model": "omnivoice_cached",
                        "language": language,
                        "text": text_input,
                        "audio_base64": audio_base64,
                        "audio_url": minio_url,
                        "audio_format": OMNIVOICE_OUTPUT_FORMAT,
                        "audio_size_bytes": len(cached_audio_bytes),
                        "metadata": message,
                    }
                    if "timestamp" in message:
                        result["timestamp"] = message["timestamp"]
                        
                    return result
                except Exception as e:
                    logger.error(f"[{request_id}] Failed to fetch cache from MinIO, generating new: {e}")
            elif self.minio.is_available():
                # Self-Healing: Postgres MISS but maybe MinIO has it?
                object_name = f"tts_data/{cache_key}{OMNIVOICE_OUTPUT_EXT}"
                t_minio_start = time.time()
                exists = await self.minio.object_exists_async(object_name)
                t_minio_end = time.time()
                logger.info(f"[{request_id}] MinIO check took {t_minio_end - t_minio_start:.3f}s")
                if exists:
                    logger.info(f"[{request_id}] Postgres MISS but MinIO HIT! Self-healing triggered.")
                    minio_url = f"https://{self.minio.endpoint}/{self.minio.bucket_name}/{object_name}"
                    
                    try:
                        if not getattr(self, "http_session", None):
                            import aiohttp
                            self.http_session = aiohttp.ClientSession()
                        
                        async with self.http_session.get(minio_url, timeout=10) as resp:
                            resp.raise_for_status()
                            cached_audio_bytes = await resp.read()
                        
                        audio_base64 = base64.b64encode(cached_audio_bytes).decode("utf-8")
                        
                        # Backfill Postgres
                        if isinstance(text_input, str):
                            await cache_db.set_cache(cache_key, language, text_input, minio_url, audio_data=cached_audio_bytes)
                            logger.info(f"[{request_id}] Postgres SSD backfilled successfully.")
                            
                        t1 = time.time()
                        result = {
                            "request_id": request_id,
                            "status": "success",
                            "total_time": t1 - t0,
                            "model_time": 0.0,
                            "conversion_time": 0.0,
                            "is_success": True,
                            "is_cached": True,
                            "model": "omnivoice_cached",
                            "language": language,
                            "text": text_input,
                            "audio_base64": audio_base64,
                            "audio_url": minio_url,
                            "audio_format": OMNIVOICE_OUTPUT_FORMAT,
                            "audio_size_bytes": len(cached_audio_bytes),
                            "metadata": message,
                        }
                        if "timestamp" in message:
                            result["timestamp"] = message["timestamp"]
                            
                        return result
                    except Exception as e:
                        logger.error(f"[{request_id}] Failed to self-heal from MinIO: {e}")

        # If we reach here, we need to generate new audio
        ref_audio_path = None
        is_temp_ref = False
        try:
            if not isinstance(text_input, str) or not text_input.strip():
                raise ValueError("Missing required field: text")

            # Determine generation mode
            req_type = message.get("type", None)
            if isinstance(req_type, str):
                mode = req_type.strip().lower()
            else:
                mode = "design" if (instruct and not ref_audio) else "clone"

            if mode in ("design", "voice_design"):
                ref_audio_path, is_temp_ref = None, False
            else:
                ref_audio_path, is_temp_ref = self._prepare_ref_audio(ref_audio, fallback=True)
                instruct = None
                if not ref_text or not str(ref_text).strip():
                    ref_text = "The device would work during the day as well if you took steps to either block direct sunlight or point it away from the sun."
                    logger.info("Automatically using pre-transcribed text for reference audio since Whisper ASR is disabled.")

            # Additional optional generation parameters
            extra_kwargs = {}
            for key in ["denoise", "preprocess_prompt", "postprocess_output"]:
                if key in message:
                    val = message[key]
                    if isinstance(val, str):
                        extra_kwargs[key] = val.strip().lower() in {"1", "true", "yes", "on"}
                    else:
                        extra_kwargs[key] = bool(val)
            for key in ["position_temperature", "class_temperature", "layer_penalty_factor", "audio_chunk_duration", "audio_chunk_threshold"]:
                if key in message:
                    try:
                        extra_kwargs[key] = float(message[key])
                    except (ValueError, TypeError):
                        pass

            logger.info(f"[{request_id}] Starting synthesis, text={text_input[:100]}..., extra_kwargs={extra_kwargs}")
            model_start = time.time()
            
            wav_bytes = await self.model.synthesize(
                text=text_input,
                ref_audio=ref_audio_path,
                ref_text=ref_text,
                instruct=instruct,
                language=language,
                num_step=num_step,
                guidance_scale=guidance_scale,
                speed=speed,
                duration=duration,
                **extra_kwargs
            )
            model_time = time.time() - model_start
            
            # Convert WAV to AAC in an M4A/MP4 container and measure conversion time
            conv_t0 = time.time()
            audio_bytes = await self._wav_to_m4a(wav_bytes)
            conv_time = time.time() - conv_t0
            
            # Base64-encode output
            audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")
            
            # Predict URL
            minio_url = ""
            if self.minio.is_available():
                filename = cache_key if cache_key else request_id
                minio_url = self.minio.get_predicted_url(request_id, folder="tts_data", filename=filename)
                
                # Start background upload without waiting
                asyncio.create_task(
                    self._background_cache_upload(
                        audio_bytes=audio_bytes,
                        request_id=request_id,
                        cache_key=cache_key,
                        language=language,
                        text_input=text_input,
                        folder="tts_data"
                    )
                )
            
            t1 = time.time()
            result = {
                "request_id": request_id,
                "status": "success",
                "total_time": t1 - t0,
                "model_time": model_time,
                "conversion_time": conv_time,
                "is_success": True,
                "is_cached": False,
                "model": "omnivoice",
                "language": language,
                "text": text_input,
                "audio_base64": audio_base64,
                "audio_url": minio_url,
                "audio_format": OMNIVOICE_OUTPUT_FORMAT,
                "sample_rate": self.model.model.sampling_rate,
                "audio_size_bytes": len(audio_bytes),
                "metadata": message,
            }
            
            used_mb, _ = self._get_current_vram_mb()
            if used_mb is not None:
                result["vram_usage_mb"] = used_mb

            await self._maybe_release_vram(request_id)
            return result
            
        except Exception as e:
            logger.error(f"Error processing message: {e}", exc_info=True)
            try:
                self._structured_log.emit_service_error(
                    exc=e,
                    error_origin="message_handler",
                    request_id=request_id,
                )
            except Exception as inner_exc:
                logger.warning("[json-log] service_error emit failed: %s", inner_exc)
            
            t1 = time.time()
            result = {
                "request_id": request_id,
                "status": "error",
                "is_success": False,
                "total_time": t1 - t0,
                "model_time": 0.0,
                "model": "omnivoice",
                "text": text_input,
                "error_status": str(e),
                "metadata": message,
            }
            
            used_mb, _ = self._get_current_vram_mb()
            if used_mb is not None:
                result["vram_usage_mb"] = used_mb

            await self._maybe_release_vram(request_id)
            return result
        finally:
            # Cleanup temp reference file
            if is_temp_ref and ref_audio_path and os.path.exists(ref_audio_path):
                try:
                    os.remove(ref_audio_path)
                    logger.debug(f"Removed temporary reference audio file: {ref_audio_path}")
                except Exception as cleanup_err:
                    logger.warning(f"Failed to remove temp ref audio {ref_audio_path}: {cleanup_err}")

    async def run(self):
        """Run the worker - main entry point"""
        if setproctitle:
            setproctitle.setproctitle("OmniVoice Worker")
        logger.info("🚀 Starting OmniVoice RabbitMQ Worker...")
        logger.info(
            "⚙️  VRAM guard: limit_mb=%d watchdog=%s interval=%.1fs cooldown=%.1fs",
            OMNIVOICE_VRAM_LIMIT_MB,
            OMNIVOICE_VRAM_WATCHDOG_ENABLED,
            OMNIVOICE_VRAM_WATCH_INTERVAL_SEC,
            OMNIVOICE_VRAM_RELEASE_COOLDOWN_SEC,
        )

        try:
            # Initialize model
            await self.initialize()
            
            if OMNIVOICE_VRAM_WATCHDOG_ENABLED and OMNIVOICE_VRAM_LIMIT_MB > 0:
                self._vram_watchdog_task = asyncio.create_task(self._vram_watchdog_loop())
            
            # Start queue listener
            await self.queue.consume_messages_with_timeout_protection(self.handle_request)
            logger.info("✅ OmniVoice Worker ready, waiting for messages...")
            
            # Keep running
            await asyncio.Event().wait()
            
        except KeyboardInterrupt:
            logger.info("🛑 Shutting down...")
        except Exception as bootstrap_exc:
            try:
                self._structured_log.emit_service_error(
                    exc=bootstrap_exc,
                    error_origin="worker_bootstrap",
                    request_id=None,
                )
            except Exception as inner_exc:
                logger.warning("[json-log] service_error emit failed: %s", inner_exc)
            raise
        finally:
            if self._vram_watchdog_task:
                self._vram_watchdog_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._vram_watchdog_task
            await self.queue.close()
            try:
                self._structured_log.close()
            except Exception:
                pass


async def main():
    worker = OmniVoiceWorker()
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
