"""
MLflow listeneris: klauso RabbitMQ eilės (model_updates) ir kiekvieną
naujo modelio versiją užregistruoja MLflow Tracking'e.

- Nekeičia S3 failų, tik logina parametrus/metrikas/manifestą.
- ACK daromas tik po sėkmingo log'inimo (at-least-once).
- Jei MLflow/MQ trumpam nepasiekiami, žinutė bus re-queued.
"""

import os
import json
import asyncio
from datetime import datetime

import aio_pika
import mlflow

# ENV
RABBIT_URL = os.getenv("RABBIT_URL", "amqp://guest:guest@rabbitmq:5672/")
QUEUE      = os.getenv("QUEUE", "model_updates")
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "fl-signature")

async def handle_message(msg: aio_pika.IncomingMessage):
    # process(...) -> auto-ACK įvyks tik jei nebus exception
    async with msg.process(requeue=True):
        data = json.loads(msg.body.decode())

        # Tikimės bent šitų laukų iš agregatoriaus:
        round_      = int(data.get("round", 0) or 0)
        global_uri  = data.get("global_uri", "")
        count       = int(data.get("count", 0) or 0)      # kiek klientų panaudota
        dims        = int(data.get("dims", 0) or 0)
        created_at  = data.get("created_at") or datetime.utcnow().isoformat()

        # MLflow Tracking: kiekvienam round'ui po vieną run'ą
        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name=f"round-{round_}"):
            # Parametrai (nekintamos reikšmės/atributai)
            mlflow.log_param("round", round_)
            mlflow.log_param("dims",  dims)
            mlflow.log_param("global_uri", global_uri)

            # Metrikos (keičiamos reikšmės)
            mlflow.log_metric("clients_used", float(count))

            # Patogus manifestas (greitai matosi UI)
            mlflow.log_dict(
                {
                    "round": round_,
                    "global_uri": global_uri,
                    "count": count,
                    "dims": dims,
                    "created_at": created_at
                },
                artifact_file="manifest.json"
            )

        print(f"[MLF] logged round={round_} uri={global_uri}")

async def main():
    print(f"[MLF] listener: queue={QUEUE} tracking_uri={MLFLOW_URI} exp={EXPERIMENT}")
    conn = await aio_pika.connect_robust(RABBIT_URL)
    async with conn:
        ch = await conn.channel()
        await ch.set_qos(prefetch_count=1)  # vienam listeneriui po vieną žinutę stabiliai
        queue = await ch.declare_queue(QUEUE, durable=True)
        await queue.consume(handle_message, no_ack=False)
        print("[MLF] consuming...")
        while True:
            await asyncio.sleep(3600)

if __name__ == "__main__":
    asyncio.run(main())
