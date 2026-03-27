import asyncio
import json
import logging
from datetime import datetime
from typing import Dict, Any, Callable
import aio_pika
from dotenv import load_dotenv
import os

load_dotenv()
logger = logging.getLogger(__name__)


class QueueHandler:
    """Handle RabbitMQ operations"""
    
    def __init__(self):
        self.host = os.getenv('RABBITMQ_HOST', 'localhost')
        self.port = int(os.getenv('RABBITMQ_PORT', 5672))
        self.user = os.getenv('RABBITMQ_USER', 'guest')
        self.password = os.getenv('RABBITMQ_PASS', 'guest')
        self.prefetch_count = int(os.getenv('RABBITMQ_PREFETCH_COUNT', 1))
        self.consumer_timeout_seconds = int(os.getenv('RABBITMQ_CONSUMER_TIMEOUT', 30))
        
        # Queue names
        self.tts_request_queue = os.getenv(
            "TTS_QUEUE_REQUEST",
            os.getenv("TTS_QUEUE_REQUEST", "AI_TTS_PIPER_QUEUE_IN"),
        )

        # TTS request/result exchanges
        self.tts_request_exchange = os.getenv(
            "TTS_REQUEST_EXCHANGE",
            os.getenv("TTS_REQUEST_EXCHANGE", "AI_TTS_PIPER_EXCHANGE_INPUT"),
        )
        self.tts_result_queue = os.getenv(
            "TTS_RESULT_QUEUE",
            os.getenv("TTS_RESULT_QUEUE", "AI_TTS_PIPER_QUEUE_OUT"),
        )
        self.tts_result_exchange = os.getenv(
            "TTS_RESULT_EXCHANGE",
                os.getenv("TTS_RESULT_EXCHANGE", "AI_TTS_PIPER_EXCHANGE_RESULT"),
        )

        # Fixed workflow types per exchange
        self.workflow_type_single = os.getenv("TTS_WORKFLOW_SINGLE", "process_tts_piper")

        self.connection = None
        self.channel = None
        # Store result exchange
        self.result_exchange_obj = None
    
    async def connect(self):
        """Connect to RabbitMQ and setup queues/exchanges"""
        try:
            # Connect
            connection_url = f"amqp://{self.user}:{self.password}@{self.host}:{self.port}/"
            logger.info(f"Connecting to RabbitMQ at {connection_url}")
            self.connection = await aio_pika.connect_robust(connection_url)
            self.channel = await self.connection.channel()
            await self.channel.set_qos(prefetch_count=self.prefetch_count)
            
            # Setup request exchanges
            request_exchange_single = await self.channel.declare_exchange(
                self.tts_request_exchange,
                aio_pika.ExchangeType.HEADERS, 
                durable=True
            )
            # Setup result exchange
            self.result_exchange_obj = await self.channel.declare_exchange(
                self.tts_result_exchange, 
                aio_pika.ExchangeType.HEADERS, 
                durable=True
            )
            
            # Setup request queue
            request_queue = await self.channel.declare_queue(
                self.tts_request_queue, 
                durable=True
            )
            logger.info(f"📬 Connected to queue: {self.tts_request_queue}, Prefetch: {self.prefetch_count}")
            
            # Bind request queue to request exchange.
            await request_queue.bind(
                request_exchange_single,
                routing_key="", 
                arguments={"type": self.workflow_type_single, "x-match": "all"}
            )
            logger.info(f"✅ Bound queue to exchange: {self.tts_request_exchange} (type={self.workflow_type_single})")
            
            # Setup result queues
            result_queue = await self.channel.declare_queue(
                self.tts_result_queue, 
                durable=True
            )
            
            # Bind result queue to result exchange
            await result_queue.bind(
                self.result_exchange_obj, 
                routing_key="", 
                arguments={"type": self.workflow_type_single}
            )

            # Setup Dead Letter Exchange
            dlx = await self.channel.declare_exchange(
                "dlx_exchange", aio_pika.ExchangeType.DIRECT, durable=True
            )
            dlq = await self.channel.declare_queue(f"{self.tts_request_queue}_DEAD", durable=True)
            await dlq.bind(dlx, routing_key="tts_piper.dlq")
            
            logger.info(f"Connected to RabbitMQ - Request queue: {self.tts_request_queue}, prefetch: {self.prefetch_count}")
            return request_queue
            
        except Exception as e:
            logger.error(f"Failed to connect to RabbitMQ: {e}")
            raise
    
    async def consume_messages_with_timeout_protection(self, message_handler: Callable):
        """Start consuming messages from request queue"""
        request_queue = await self.connect()
        logger.info(f"⏱️  TIMEOUT PROTECTION ENABLED: {self.consumer_timeout_seconds} seconds per request")
        
        async def process_message_with_dead_letter_fallback(message: aio_pika.IncomingMessage):
            try:
                # Decode message
                data = json.loads(message.body.decode())
                request_id = data.get("request_id", "unknown")

                exchange_name = message.exchange
                
                logger.info(
                    f"📥 Received message ID: {request_id} from exchange: {exchange_name} "
                    f"(workflow={self.workflow_type_single}, headers: {message.headers if message.headers else 'None'})"
                )
                logger.info(f"⏱️  Starting processing with {self.consumer_timeout_seconds}s timeout...")
                
                start_time = datetime.now()
                
                async with message.process():
                    # Process message using provided handler with timeout
                    try:
                        result = await asyncio.wait_for(
                            message_handler(data), 
                            timeout=self.consumer_timeout_seconds
                        )
                        elapsed = (datetime.now() - start_time).total_seconds()
                        logger.info(f"✅ Request {request_id} completed in {elapsed:.2f}s")
                    except asyncio.TimeoutError:
                        elapsed = (datetime.now() - start_time).total_seconds()
                        logger.error(f"❌ TIMEOUT! Request {request_id} exceeded {self.consumer_timeout_seconds}s (elapsed: {elapsed:.2f}s)")
                        result = {"success": False, "error": f"Processing timeout after {self.consumer_timeout_seconds}s", "request_id": request_id}
                    
                    # Send result to result exchange
                    await self.send_result(result)
                    
            except asyncio.TimeoutError:
                logger.error(f"❌ Message processing timeout after {self.consumer_timeout_seconds}s")
                await message.reject(requeue=False)
            except Exception as e:
                logger.error(f"Message processing failed: {e}")
                await message.reject(requeue=False)
        
        # Start consuming
        await request_queue.consume(process_message_with_dead_letter_fallback)
        logger.info("Started consuming messages...")
    
    async def send_result(self, result: Dict[str, Any]):
        """Send result to TTS result exchange."""
        target_exchange = self.result_exchange_obj
        exchange_name = self.tts_result_exchange
        workflow_type = self.workflow_type_single
        
        if not target_exchange:
            logger.warning("Result exchange not available")
            return
        
        try:
            # Add timestamp
            result["timestamp"] = datetime.now().isoformat()
            
            # Create message
            message = aio_pika.Message(
                json.dumps(result).encode(),
                content_type="application/json",
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                headers={"type": workflow_type}
            )
            
            # Publish to appropriate exchange
            await target_exchange.publish(message, routing_key="")
            log_result = dict(result)
            audio_b64 = log_result.get("audio_base64")
            if isinstance(audio_b64, str):
                log_result["audio_base64"] = f"<base64_audio length={len(audio_b64)}>"
            logger.info(
                f"📤 Sent result to {exchange_name}: request_id={result.get('request_id', 'unknown')}\n"
                f"Message: {json.dumps(log_result, ensure_ascii=False, indent=2)}"
            )
            
        except Exception as e:
            logger.error(f"Failed to send result to {exchange_name}: {e}")
    
    async def close(self):
        """Close connection"""
        if self.connection and not self.connection.is_closed:
            await self.connection.close()
            logger.info("RabbitMQ connection closed")