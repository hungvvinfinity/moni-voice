#!/usr/bin/env python3
"""
TTS RabbitMQ Stress Test + VRAM Diagnostic
==========================================
Bắn câu dài nhất của mỗi ngôn ngữ vào RabbitMQ.
10 users, mỗi user gửi số request bất kỳ, đảm bảo tất cả ngôn ngữ đều được cover.

Modes:
  python stress_test.py                    # default: 5 users, mỗi câu 1 lần
  python stress_test.py -u 50             # 50 concurrent users
  python stress_test.py --diagnose        # VRAM diagnostic mode
"""
import asyncio, argparse, json, logging, os, sys, time, uuid, subprocess, threading, random
from datetime import datetime
from pathlib import Path
from typing import Optional

try:
    import aio_pika
except ImportError:
    print("❌  pip install aio-pika"); sys.exit(1)

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

logging.basicConfig(level=logging.INFO, format="%(asctime)s │ %(levelname)-7s │ %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("stress_test")

# RabbitMQ config
RABBITMQ_HOST = os.getenv("RABBITMQ_HOST", "localhost")
RABBITMQ_PORT = int(os.getenv("RABBITMQ_PORT", "5672"))
RABBITMQ_USER = os.getenv("RABBITMQ_USER", "guest")
RABBITMQ_PASS = os.getenv("RABBITMQ_PASS", "guest")
TTS_REQUEST_EXCHANGE = os.getenv("TTS_REQUEST_EXCHANGE", "AI_TTS_EXCHANGE_INPUT")
TTS_RESULT_EXCHANGE = os.getenv("TTS_RESULT_EXCHANGE", "AI_TTS_EXCHANGE_RESULT")
TTS_RESULT_QUEUE = os.getenv("TTS_RESULT_QUEUE", "AI_TTS_QUEUE_OUT")
TTS_WORKFLOW_SINGLE = os.getenv("TTS_WORKFLOW_SINGLE", "process_tts")
AMQP_URL = f"amqp://{RABBITMQ_USER}:{RABBITMQ_PASS}@{RABBITMQ_HOST}:{RABBITMQ_PORT}/"

C_RESET, C_BOLD, C_GREEN, C_YELLOW, C_CYAN, C_RED, C_GRAY, C_MAG = (
    "\033[0m", "\033[1m", "\033[92m", "\033[93m", "\033[96m", "\033[91m", "\033[90m", "\033[95m"
)


def banner():
    print(f"\n{C_CYAN}{C_BOLD}{'='*60}")
    print(f"  🐇  TTS RabbitMQ Stress Test + VRAM Diagnostic")
    print(f"{'='*60}{C_RESET}")
    print(f"  Exchange: {C_YELLOW}{TTS_REQUEST_EXCHANGE}{C_RESET}")
    print(f"  Broker:   {C_YELLOW}{RABBITMQ_HOST}:{RABBITMQ_PORT}{C_RESET}\n")


def load_messages(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        messages = json.load(f)
    logger.info(f"📂 Loaded {len(messages)} messages from {Path(path).name}")
    return messages


# ══════════════════════════════════════════════════════════════
# VRAM Monitor (runs in background thread during stress test)
# ══════════════════════════════════════════════════════════════
class VRAMMonitor:
    """Monitor GPU VRAM usage in background, log spikes and nvidia-smi latency."""

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples: list[dict] = []  # {time, vram_mb, nvidia_smi_ms, scope}
        self.peak_vram_mb = 0
        self.nvidia_smi_timeouts = 0
        self.nvidia_smi_max_ms = 0.0

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        logger.info(f"📊 VRAM Monitor started (interval={self.interval}s)")

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)

    def _query_vram(self) -> tuple[Optional[int], float, str]:
        """Query nvidia-smi and return (container_vram_mb, latency_ms, scope)."""
        t0 = time.time()
        try:
            # Get container PID
            pid_result = subprocess.run(
                ["docker", "inspect", "--format", "{{.State.Pid}}", "piper-tts-worker"],
                capture_output=True, text=True, timeout=2,
            )
            container_pid = int(pid_result.stdout.strip()) if pid_result.returncode == 0 else None

            # Get per-process VRAM
            r = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2,
            )
            latency_ms = (time.time() - t0) * 1000

            if r.returncode == 0 and container_pid:
                container_vram = 0
                gpu_total = 0
                for line in r.stdout.strip().splitlines():
                    parts = line.strip().split(",")
                    if len(parts) == 2:
                        pid, mem = int(parts[0].strip()), int(parts[1].strip())
                        gpu_total += mem
                        if pid == container_pid:
                            container_vram += mem
                # Store gpu_total for report
                self._last_gpu_total = gpu_total
                if container_vram > 0:
                    return container_vram, latency_ms, f"container(pid={container_pid})"

            # Fallback: GPU total
            r2 = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2,
            )
            if r2.returncode == 0:
                total = sum(int(x.strip()) for x in r2.stdout.strip().splitlines() if x.strip())
                return total, latency_ms, "gpu_total"
        except subprocess.TimeoutExpired:
            return None, (time.time() - t0) * 1000, "TIMEOUT"
        except FileNotFoundError:
            return None, 0, "not_found"
        except Exception:
            return None, (time.time() - t0) * 1000, "error"
        return None, (time.time() - t0) * 1000, "unknown"

    def _loop(self):
        start = time.time()
        while not self._stop.is_set():
            vram_mb, latency_ms, scope = self._query_vram()
            elapsed = time.time() - start
            sample = {
                "elapsed": round(elapsed, 1),
                "vram_mb": vram_mb,
                "nvidia_smi_ms": round(latency_ms, 1),
                "scope": scope,
            }
            self.samples.append(sample)

            if vram_mb is not None and vram_mb > self.peak_vram_mb:
                self.peak_vram_mb = vram_mb
            if latency_ms > self.nvidia_smi_max_ms:
                self.nvidia_smi_max_ms = latency_ms
            if scope == "TIMEOUT":
                self.nvidia_smi_timeouts += 1

            # Log in real-time
            vram_str = f"{vram_mb}MB" if vram_mb else f"{C_RED}UNAVAILABLE{C_RESET}"
            smi_color = C_RED if latency_ms > 1000 else C_YELLOW if latency_ms > 500 else C_GRAY
            logger.info(
                f"📊 VRAM: {C_CYAN}{vram_str}{C_RESET} │ "
                f"nvidia-smi: {smi_color}{latency_ms:.0f}ms{C_RESET} │ "
                f"scope: {scope} │ t={elapsed:.1f}s"
            )
            self._stop.wait(self.interval)

    def print_report(self):
        vram_values = [s["vram_mb"] for s in self.samples if s["vram_mb"] is not None]
        smi_values = [s["nvidia_smi_ms"] for s in self.samples]

        print(f"\n{C_MAG}{C_BOLD}{'='*60}")
        print(f"  📊  VRAM DIAGNOSTIC REPORT")
        print(f"{'='*60}{C_RESET}")

        if vram_values:
            print(f"  VRAM Min:       {C_GREEN}{min(vram_values)}MB{C_RESET}")
            print(f"  VRAM Max:       {C_RED}{max(vram_values)}MB{C_RESET}")
            print(f"  VRAM Peak:      {C_RED}{C_BOLD}{self.peak_vram_mb}MB{C_RESET}")
            over_12gb = [v for v in vram_values if v > 12000]
            if over_12gb:
                print(f"  {C_RED}⚠️  Exceeded 12GB: {len(over_12gb)}/{len(vram_values)} samples{C_RESET}")
                print(f"  {C_RED}⚠️  Max over-limit: {max(over_12gb)}MB{C_RESET}")
            else:
                print(f"  {C_GREEN}✅ Never exceeded 12GB{C_RESET}")
        else:
            print(f"  {C_RED}❌ No VRAM data collected — nvidia-smi unavailable!{C_RESET}")

        if smi_values:
            avg_smi = sum(smi_values) / len(smi_values)
            print(f"\n  nvidia-smi Avg:  {avg_smi:.0f}ms")
            print(f"  nvidia-smi Max:  {C_YELLOW}{self.nvidia_smi_max_ms:.0f}ms{C_RESET}")
            print(f"  nvidia-smi Timeouts (>2s): {C_RED}{self.nvidia_smi_timeouts}{C_RESET}")
            if self.nvidia_smi_timeouts > 0:
                print(f"  {C_RED}{C_BOLD}⚠️  HYPOTHESIS CONFIRMED: nvidia-smi timed out!")
                print(f"     → VRAM guard returns None → protection DISABLED{C_RESET}")
            if self.nvidia_smi_max_ms > 1000:
                print(f"  {C_YELLOW}⚠️  nvidia-smi is SLOW under load (>{self.nvidia_smi_max_ms:.0f}ms){C_RESET}")

        # Timeline
        print(f"\n  {C_BOLD}Timeline (key moments):{C_RESET}")
        for s in self.samples:
            vram = s["vram_mb"]
            marker = ""
            if vram and vram > 12000:
                marker = f" {C_RED}← OVER LIMIT{C_RESET}"
            elif s["scope"] == "TIMEOUT":
                marker = f" {C_RED}← nvidia-smi TIMEOUT{C_RESET}"
            if marker or (s["elapsed"] % 5 < self.interval):
                vstr = f"{vram}MB" if vram else "N/A"
                print(f"    t={s['elapsed']:>6.1f}s │ VRAM={vstr:>8s} │ smi={s['nvidia_smi_ms']:>6.0f}ms{marker}")

        print(f"{C_MAG}{'='*60}{C_RESET}\n")


# ══════════════════════════════════════════════════════════════
# Stats
# ══════════════════════════════════════════════════════════════
class StatsTracker:
    def __init__(self):
        self.sent = self.failed = 0
        self.results_received = self.results_success = self.results_failed = 0
        self.publish_times: list[float] = []
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None
        self.request_lang: dict[str, str] = {}
        # Timing data from docker worker (total_time, model_time per language)
        self.lang_total_times: dict[str, list[float]] = {}
        self.lang_model_times: dict[str, list[float]] = {}
        # Timing data per model engine (piper, kokoro, mms)
        self.model_total_times: dict[str, list[float]] = {}
        self.model_model_times: dict[str, list[float]] = {}
        self.oom_errors: list[str] = []
        # Track which request_ids belong to this run
        self.tracked_ids: set[str] = set()
        # VRAM and average processing times
        self.vram_usages: list[int] = []
        self.total_processing_times: list[float] = []
        self.model_processing_times: list[float] = []
        self.results_end_time: Optional[float] = None

    def record_send(self, elapsed: float, request_id: str):
        self.sent += 1
        self.publish_times.append(elapsed)
        self.tracked_ids.add(request_id)

    def record_result(self, request_id: str, success: bool, total_time: float, model_time: float, lang: str, model: str, error: str = "", vram_usage_mb: Optional[int] = None):
        if request_id not in self.tracked_ids:
            return  # Bỏ qua message cũ từ lần chạy trước
        
        self.results_received += 1
        if success:
            self.results_success += 1
            self.total_processing_times.append(total_time)
            self.model_processing_times.append(model_time)
            if vram_usage_mb is not None:
                self.vram_usages.append(vram_usage_mb)
        else:
            self.results_failed += 1
        if error and ("out of memory" in error.lower() or "cuda" in error.lower()):
            self.oom_errors.append(error)
        
        if lang not in self.lang_total_times:
            self.lang_total_times[lang] = []
            self.lang_model_times[lang] = []
        self.lang_total_times[lang].append(total_time)
        self.lang_model_times[lang].append(model_time)
        
        # Track per-model timing
        if model not in self.model_total_times:
            self.model_total_times[model] = []
            self.model_model_times[model] = []
        self.model_total_times[model].append(total_time)
        self.model_model_times[model].append(model_time)

    def print_summary(self):
        dur = (self.end_time or time.time()) - (self.start_time or time.time())
        total_batch_dur = (self.results_end_time or time.time()) - (self.start_time or time.time())
        avg_pub = sum(self.publish_times) / len(self.publish_times) if self.publish_times else 0
        print(f"\n{C_CYAN}{C_BOLD}{'='*60}")
        print(f"  📊  STRESS TEST REPORT")
        print(f"{'='*60}{C_RESET}")
        print(f"  ✅ Sent: {self.sent} │ ❌ Failed to publish: {self.failed}")
        print(f"  ⏱️  Publish duration: {dur:.2f}s │ Throughput (publish): {self.sent/dur:.1f} msg/s")
        print(f"  ⏱️  Total batch processing duration: {total_batch_dur:.2f}s │ Throughput (process): {self.sent/total_batch_dur:.1f} msg/s")
        print(f"  📨 Publish avg/min/max: {avg_pub*1000:.1f}ms / ", end="")
        if self.publish_times:
            print(f"{min(self.publish_times)*1000:.1f}ms / {max(self.publish_times)*1000:.1f}ms")
        
        if self.results_received:
            print(f"\n  {C_BOLD}Docker Worker Results:{C_RESET}")
            print(f"  ✅ Success: {self.results_success} │ ❌ Failed: {self.results_failed}")
            
            if self.results_success:
                avg_total = sum(self.total_processing_times) / len(self.total_processing_times)
                avg_model = sum(self.model_processing_times) / len(self.model_processing_times)
                print(f"  ⏱️  Average Total Time: {C_BOLD}{avg_total:.2f}s{C_RESET}")
                print(f"  ⏱️  Average Model Time: {C_BOLD}{avg_model:.2f}s{C_RESET}")
                
                if self.vram_usages:
                    peak_vram = max(self.vram_usages)
                    avg_vram = sum(self.vram_usages) / len(self.vram_usages)
                    print(f"  📊  VRAM Average:       {C_GREEN}{avg_vram:.0f}MB{C_RESET}")
                    print(f"  📊  VRAM Peak (Worker): {C_RED}{C_BOLD}{peak_vram}MB{C_RESET}")
            
            if self.lang_total_times:
                print(f"\n  {C_BOLD}⏱️  Processing Time per Language (from Docker):{C_RESET}")
                print(f"  {'LANG':<6} {'Total Time (avg)':<18} {'Model Time (avg)':<18} {'Requests':<10}")
                print(f"  {'-'*52}")
                
                all_total_avg = []
                all_model_avg = []
                for lang in sorted(self.lang_total_times.keys()):
                    totals = self.lang_total_times[lang]
                    models = self.lang_model_times[lang]
                    avg_total = sum(totals) / len(totals)
                    avg_model = sum(models) / len(models)
                    all_total_avg.append(avg_total)
                    all_model_avg.append(avg_model)
                    print(f"  {lang.upper():<6} {avg_total:>6.2f}s            {avg_model:>6.2f}s            {len(totals)}")
                
                print(f"  {'-'*52}")
                overall_total = sum(all_total_avg) / len(all_total_avg)
                overall_model = sum(all_model_avg) / len(all_model_avg)
                print(f"  {'AVG':<6} {C_BOLD}{overall_total:>6.2f}s{C_RESET}            {C_BOLD}{overall_model:>6.2f}s{C_RESET}            ({len(self.lang_total_times)} langs)")

            if self.model_total_times:
                print(f"\n  {C_BOLD}⚙️  Average Processing Time per Model Engine:{C_RESET}")
                print(f"  {'MODEL':<10} {'Total Time (avg)':<18} {'Model Time (avg)':<18} {'Requests':<10}")
                print(f"  {'-'*56}")
                for model in sorted(self.model_total_times.keys()):
                    totals = self.model_total_times[model]
                    models = self.model_model_times[model]
                    avg_total = sum(totals) / len(totals)
                    avg_model = sum(models) / len(models)
                    print(f"  {model:<10} {avg_total:>6.2f}s            {avg_model:>6.2f}s            {len(totals)}")

            if self.oom_errors:
                print(f"\n  {C_RED}{C_BOLD}🔥 CUDA OOM ERRORS: {len(self.oom_errors)}{C_RESET}")
                for i, e in enumerate(self.oom_errors[:5]):
                    print(f"    [{i+1}] {e[:120]}...")
        else:
            print(f"\n  {C_YELLOW}⚠️  No results received from Docker worker{C_RESET}")
        
        # Thống kê số request theo ngôn ngữ
        lang_counts: dict[str, int] = {}
        for lang in self.request_lang.values():
            lang_counts[lang] = lang_counts.get(lang, 0) + 1
        if lang_counts:
            print(f"\n  {C_BOLD}Requests sent per language:{C_RESET}")
            for lang, count in sorted(lang_counts.items()):
                print(f"  🗣️  {lang.upper():<5}: {count} requests")
        
        print(f"{C_CYAN}{'='*60}{C_RESET}\n")


# ══════════════════════════════════════════════════════════════
# Publisher
# ══════════════════════════════════════════════════════════════
async def publish_one(exchange, msg_data, user_id, stats, mode="clone", instruct=None, ref_audio=None):
    payload = dict(msg_data)
    orig_id = payload.get("request_id", "unknown")
    uid = f"{orig_id}__u{user_id:04d}__{uuid.uuid4().hex[:8]}"
    payload.update({
        "request_id": uid,
        "stress_test": True,
        "user_id": user_id,
        "sent_at": datetime.now().isoformat(),
        "type": mode
    })
    
    if mode == "design" and instruct:
        payload["instruct"] = instruct
    elif mode == "clone" and ref_audio:
        payload["ref_audio"] = ref_audio
    
    stats.request_lang[uid] = payload.get("lang", "unknown")

    msg = aio_pika.Message(
        json.dumps(payload, ensure_ascii=False).encode(),
        content_type="application/json",
        delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
        headers={"type": TTS_WORKFLOW_SINGLE},
    )
    t0 = time.time()
    try:
        await exchange.publish(msg, routing_key="")
        elapsed = time.time() - t0
        stats.record_send(elapsed, uid)
        logger.info(f"{C_GREEN}📤 User {user_id:>4d}{C_RESET} │ {payload['lang']:>5s} │ {orig_id:<20s} │ {elapsed*1000:>6.1f}ms")
    except Exception as e:
        stats.failed += 1
        logger.error(f"{C_RED}❌ User {user_id}{C_RESET} │ FAILED: {e}")


async def simulate_user(exchange, user_id, user_msgs, stats, delay, mode="clone", instruct=None, ref_audio=None):
    """Simulate one user sending their assigned messages."""
    for msg in user_msgs:
        await publish_one(exchange, msg, user_id, stats, mode=mode, instruct=instruct, ref_audio=ref_audio)
        if delay > 0:
            # Add random jitter ±50% for realistic traffic
            jitter = delay * random.uniform(0.5, 1.5)
            await asyncio.sleep(jitter)


# ══════════════════════════════════════════════════════════════
# Result Listener (reads timing data from Docker worker response)
# ══════════════════════════════════════════════════════════════
async def result_listener(connection, stats, timeout):
    """Listen for results from Docker worker and collect processing times."""
    ch = await connection.channel()
    await ch.set_qos(prefetch_count=50)
    rex = await ch.declare_exchange(TTS_RESULT_EXCHANGE, aio_pika.ExchangeType.HEADERS, durable=True)
    # Use a unique, temporary queue to avoid stealing results from/to other consumers on the shared result queue.
    unique_queue_name = f"stress_test_result_{uuid.uuid4().hex}"
    rq = await ch.declare_queue(unique_queue_name, durable=False, exclusive=True, auto_delete=True)
    await rq.bind(rex, routing_key="", arguments={"type": TTS_WORKFLOW_SINGLE})
    logger.info(f"👂 Listening for Docker results on exclusive queue {unique_queue_name} (timeout={timeout}s)...")

    async def on_msg(message: aio_pika.IncomingMessage):
        async with message.process():
            try:
                data = json.loads(message.body.decode())
                rid = data.get("request_id", "?")
                ok = data.get("is_success", data.get("success", True))
                err = data.get("error_status", data.get("error", ""))
                total_time = data.get("total_time", 0)
                model_time = data.get("model_time", 0)
                lang = data.get("language", data.get("lang", "unknown"))
                model = data.get("model", "unknown")
                vram_usage = data.get("vram_usage_mb", None)
                # Normalize lang
                lang = lang.strip().lower().split("-")[0].split("_")[0]
                
                stats.record_result(rid, ok, total_time, model_time, lang, model, err, vram_usage)
                
                icon = f"{C_GREEN}✅{C_RESET}" if ok else f"{C_RED}❌{C_RESET}"
                time_str = f" │ total={total_time:.2f}s model={model_time:.2f}s" if total_time else ""
                vram_str = f" │ vram={vram_usage}MB" if vram_usage else ""
                logger.info(f"{icon} Result #{stats.results_received:>4d} │ {lang:>5s} │ {model:<7s} │ {rid[:35]}{time_str}{vram_str}" + (f" │ err={err[:60]}" if err else ""))
            except Exception as e:
                logger.error(f"Parse error: {e}")

    await rq.consume(on_msg)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if stats.results_received >= stats.sent and stats.sent > 0:
            logger.info(f"{C_GREEN}✅ All {stats.sent} results received from Docker!{C_RESET}")
            break
        await asyncio.sleep(0.5)


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════
async def main():
    parser = argparse.ArgumentParser(description="TTS RabbitMQ Stress Test + VRAM Diagnostic")
    parser.add_argument("--users", "-u", type=int, default=5)
    parser.add_argument("--type", "-t", type=str, choices=["clone", "design"], default="clone", help="Chế độ chạy: 'clone' hoặc 'design'")
    parser.add_argument("--instruct", type=str, default="female, warm tone, clear speech", help="Instruction cho chế độ voice design")
    parser.add_argument("--ref-audio", type=str, default=None, help="File audio tham chiếu cho chế độ voice clone")
    parser.add_argument("--repeat-per-sentence", type=int, default=1, help="Số lần chạy mỗi câu (default: 1)")
    parser.add_argument("--delay", "-d", type=float, default=0.0)
    parser.add_argument("--messages", "-m", type=str, default=str(Path(__file__).resolve().parent / "lang-test.json"))
    parser.add_argument("--batch-size", "-b", type=int, default=0)
    parser.add_argument("--batch-delay", type=float, default=1.0)
    parser.add_argument("--no-listen", action="store_true", help="Do not wait for Docker results")
    parser.add_argument("--listen-timeout", type=float, default=600, help="Max seconds to wait for results")
    # Diagnostic mode
    parser.add_argument("--diagnose", action="store_true", help="Enable VRAM monitoring during test")
    parser.add_argument("--vram-interval", type=float, default=0.5, help="VRAM sample interval (default: 0.5s)")

    args = parser.parse_args()
    banner()

    messages = load_messages(args.messages)
    
    # Tất cả câu trong lang-test.json, mỗi câu chạy N lần, bắn random cho users
    if args.repeat_per_sentence < 1:
        raise ValueError("--repeat-per-sentence phải >= 1")
    all_requests = []
    for _ in range(args.repeat_per_sentence):
        all_requests.extend(messages)
    random.shuffle(all_requests)
    
    # Chia đều cho users
    user_msgs = {i: [] for i in range(1, args.users + 1)}
    for idx, msg in enumerate(all_requests):
        user_id = (idx % args.users) + 1
        user_msgs[user_id].append(msg)
    
    # Shuffle lại trong mỗi user
    for i in range(1, args.users + 1):
        random.shuffle(user_msgs[i])
        
    total_requests = sum(len(msgs) for msgs in user_msgs.values())
    
    print(
        f"  🎯 {C_YELLOW}{args.users} users{C_RESET} gửi tổng cộng "
        f"{C_GREEN}{C_BOLD}{total_requests} requests{C_RESET} "
        f"({len(messages)} câu, mỗi câu {args.repeat_per_sentence} lần, random)"
    )
    for i in range(1, args.users + 1):
        print(f"     User {i:>2d}: {len(user_msgs[i])} requests")
    if not args.no_listen:
        print(f"  👂 Sẽ chờ Docker trả kết quả (timeout={args.listen_timeout}s)")
    if args.diagnose:
        print(f"  {C_MAG}🔬 DIAGNOSTIC MODE: VRAM monitoring enabled{C_RESET}")
    print()

    # Connect
    conn = await aio_pika.connect_robust(AMQP_URL)
    ch = await conn.channel()
    exchange = await ch.declare_exchange(TTS_REQUEST_EXCHANGE, aio_pika.ExchangeType.HEADERS, durable=True)
    logger.info(f"✅ Connected to RabbitMQ")

    stats = StatsTracker()
    vram_monitor = None

    # Start VRAM monitor if diagnostic mode
    if args.diagnose:
        vram_monitor = VRAMMonitor(interval=args.vram_interval)
        vram_monitor.start()

    # Start result listener (collects timing from Docker)
    listener_task = None
    if not args.no_listen:
        listener_task = asyncio.create_task(result_listener(conn, stats, args.listen_timeout))

    # Fire
    stats.start_time = time.time()
    logger.info(f"{C_BOLD}{C_MAG}🚀 FIRING {total_requests} messages...{C_RESET}")

    if args.batch_size > 0:
        for bs in range(0, args.users, args.batch_size):
            be = min(bs + args.batch_size, args.users)
            logger.info(f"{C_CYAN}📦 Batch: users {bs+1}-{be}{C_RESET}")
            tasks = [simulate_user(exchange, uid, user_msgs[uid], stats, args.delay, mode=args.type, instruct=args.instruct, ref_audio=args.ref_audio) for uid in range(bs+1, be+1)]
            await asyncio.gather(*tasks)
            if be < args.users:
                await asyncio.sleep(args.batch_delay)
    else:
        tasks = [simulate_user(exchange, uid, user_msgs[uid], stats, args.delay, mode=args.type, instruct=args.instruct, ref_audio=args.ref_audio) for uid in range(1, args.users+1)]
        await asyncio.gather(*tasks)

    stats.end_time = time.time()
    logger.info(f"{C_GREEN}✅ All published in {stats.end_time-stats.start_time:.2f}s{C_RESET}")

    # Wait for Docker results
    if listener_task:
        await listener_task
    stats.results_end_time = time.time()

    # Stop VRAM monitor and report
    if vram_monitor:
        await asyncio.sleep(2)
        vram_monitor.stop()
        vram_monitor.print_report()

    stats.print_summary()
    await conn.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print(f"\n{C_YELLOW}⚠️  Interrupted.{C_RESET}")
