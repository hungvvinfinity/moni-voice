import asyncio
import json
import uuid
import base64
import os
import aio_pika
from dotenv import load_dotenv

load_dotenv()

# Config
RABBITMQ_HOST = os.getenv('RABBITMQ_HOST', 'localhost')
RABBITMQ_PORT = int(os.getenv('RABBITMQ_PORT', 5672))
RABBITMQ_USER = os.getenv('RABBITMQ_USER', 'guest')
RABBITMQ_PASS = os.getenv('RABBITMQ_PASS', 'guest')

REQUEST_EXCHANGE = os.getenv("OMNIVOICE_REQUEST_EXCHANGE", os.getenv("TTS_REQUEST_EXCHANGE", "AI_TTS_OMNIVOICE_EXCHANGE_INPUT"))
RESULT_QUEUE = os.getenv("OMNIVOICE_RESULT_QUEUE", os.getenv("TTS_RESULT_QUEUE", "AI_TTS_OMNIVOICE_QUEUE_OUT"))
WORKFLOW_TYPE = os.getenv("OMNIVOICE_WORKFLOW_SINGLE", os.getenv("TTS_WORKFLOW_SINGLE", "process_tts_omnivoice"))


async def main():
    connection_url = f"amqp://{RABBITMQ_USER}:{RABBITMQ_PASS}@{RABBITMQ_HOST}:{RABBITMQ_PORT}/?heartbeat=0"
    print(f"Connecting to RabbitMQ at {connection_url} ...")
    connection = await aio_pika.connect_robust(connection_url)
    channel = await connection.channel()

    # Declare exchanges
    request_exchange = await channel.declare_exchange(
        REQUEST_EXCHANGE,
        aio_pika.ExchangeType.HEADERS,
        durable=True
    )

    result_exchange_name = os.getenv("TTS_RESULT_EXCHANGE", "AI_TTS_EXCHANGE_RESULT")
    result_exchange = await channel.declare_exchange(
        result_exchange_name,
        aio_pika.ExchangeType.HEADERS,
        durable=True
    )

    # Listen to result queue using a unique temporary queue to avoid stealing results
    unique_queue_name = f"test_client_result_{uuid.uuid4().hex}"
    result_queue = await channel.declare_queue(
        unique_queue_name,
        durable=False,
        exclusive=True,
        auto_delete=True
    )
    await result_queue.bind(result_exchange, routing_key="", arguments={"type": WORKFLOW_TYPE})

    # Define test requests
    request_id_design = f"test-design-{uuid.uuid4().hex[:8]}"
    design_payload = {
        "request_id": request_id_design,
        "type": "design",
        "text": "Hello! This is a test of voice design using OmniVoice. The voice should sound like a female with a British accent.",
        "instruct": "female, British accent",
        "language": "en"
    }

    request_id_clone = f"test-clone-{uuid.uuid4().hex[:8]}"
    # Using Trump.mp3 from the parent directory as reference audio
    clone_payload = {
        "request_id": request_id_clone,
        "type": "clone",
        "text": "Hello! I am Donald Trump. This speech is generated using zero-shot voice cloning.",
        "ref_audio": "../Trump.mp3",
        "ref_text": "hello", # Optional or dummy text
        "language": "en"
    }

    pending_requests = {request_id_design: "design_output.aac", request_id_clone: "clone_output.aac"}

    # Consumer callback
    async def on_message(message: aio_pika.IncomingMessage):
        async with message.process():
            data = json.loads(message.body.decode())
            req_id = data.get("request_id")
            print(f"📥 Received result for request_id: {req_id}")
            
            if req_id in pending_requests:
                output_filename = pending_requests[req_id]
                
                if data.get("status") == "success":
                    audio_b64 = data.get("audio_base64")
                    audio_bytes = base64.b64decode(audio_b64)
                    
                    with open(output_filename, "wb") as f:
                        f.write(audio_bytes)
                    print(f"🎉 Successfully saved output to {output_filename} ({len(audio_bytes)} bytes)")
                else:
                    print(f"❌ Synthesis failed: {data.get('error_status')}")
                
                del pending_requests[req_id]
                
                if not pending_requests:
                    print("All test requests processed! Exiting listener.")
                    loop = asyncio.get_running_loop()
                    # Cancel all tasks to exit the event loop
                    for task in asyncio.all_tasks():
                        if task is not asyncio.current_task():
                            task.cancel()

    # Start consuming results
    await result_queue.consume(on_message)

    # Publish requests
    print("Publishing Voice Design Request...")
    msg_design = aio_pika.Message(
        json.dumps(design_payload).encode(),
        content_type="application/json",
        delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
        headers={"type": WORKFLOW_TYPE}
    )
    await request_exchange.publish(msg_design, routing_key="")

    print("Publishing Voice Cloning Request...")
    msg_clone = aio_pika.Message(
        json.dumps(clone_payload).encode(),
        content_type="application/json",
        delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
        headers={"type": WORKFLOW_TYPE}
    )
    await request_exchange.publish(msg_clone, routing_key="")

    print("Waiting for results (Ctrl+C to exit)...")
    try:
        await asyncio.Event().wait()
    except asyncio.CancelledError:
        pass
    finally:
        await connection.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Exit.")
