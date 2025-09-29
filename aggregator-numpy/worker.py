"""
Aggregator – RabbitMQ (meta) -> S3 (svoriai) -> FedAvg -> S3 (global) -> RabbitMQ (model_updates)

Dizaino principai:
- MQ (RabbitMQ) naudojam tik SIGNALAMS/METADUOMENIMS, o ne svorių failams (blobams).
- Svoriai ir globalūs modeliai laikomi S3/MinIO (patvarumas, versijavimas, dideli failai).
- Agreguojam svorinį vidurkį (FedAvg) pagal `num_samples`.
- ACK žinutes MQ tik PO sėkmingo globalaus modelio įkėlimo + pranešimo išsiuntimo (at-least-once).
- S3 atsisiuntimai daromi lygiagrečiai (ThreadPoolExecutor), bet į RAM krauname tik tiek, kiek reikia.
"""

import os, io, json, time, asyncio, tempfile
from datetime import datetime
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Tuple, List

import numpy as np
import aio_pika
import boto3
from botocore.config import Config

# =========================
# Konfigūracija per ENV
# =========================

# MQ (AMQP) – kur klausom meta žinučių ir kur skelbiam naują modelį
RABBIT_URL   = os.getenv("RABBIT_URL", "amqp://guest:guest@rabbitmq:5672/")
IN_QUEUE     = os.getenv("IN_QUEUE", "weights_meta_in")
OUT_QUEUE    = os.getenv("OUT_QUEUE", "model_updates")

# Ciklo parametrai:
# - INTERVAL_SEC: kas kiek sekundžių „flushinam“ vieną mini-batch
# - TIMEBOX_SEC: kiek ilgai renkam žinutes į tą mini-batch
INTERVAL_SEC = int(os.getenv("INTERVAL_SEC", "20"))
TIMEBOX_SEC  = int(os.getenv("TIMEBOX_SEC", "6"))

# Kiek atsisiuntimų iš S3 daryti tuo pačiu metu (greitina throughput, bet saugom RAM)
MAX_CONC     = int(os.getenv("MAX_CONCURRENCY", "4"))

# Kaip saugosim globalų modelį S3: JSON (skaitymui paprasta) arba NPY (kompaktiškiau/greičiau)
OUTPUT_FMT   = os.getenv("OUTPUT_FORMAT", "json").lower()  # "json" | "npy"

# S3 (MinIO) parametrai
S3_ENDPOINT  = os.getenv("S3_ENDPOINT", "http://minio:9000")
S3_REGION    = os.getenv("S3_REGION", "eu-central-1")
S3_ACCESS    = os.getenv("S3_ACCESS_KEY", "minio")
S3_SECRET    = os.getenv("S3_SECRET_KEY", "minio12345!")
S3_BUCKET    = os.getenv("S3_BUCKET", "flstore")

# S3 klientas – endpoint_url rodo į MinIO, ne AWS
s3 = boto3.client(
    "s3",
    endpoint_url=S3_ENDPOINT,
    region_name=S3_REGION,
    aws_access_key_id=S3_ACCESS,
    aws_secret_access_key=S3_SECRET,
    config=Config(signature_version="s3v4"),
)

# =========================
# S3 pagalbinės funkcijos
# =========================

def parse_s3_uri(uri: str) -> Tuple[str, str]:
    """Iš s3://bucket/key ištraukia bucket ir key. Jei bucket praleistas – imam numatytąjį."""
    p = urlparse(uri)
    if p.scheme != "s3":
        raise ValueError(f"Not an s3:// URI: {uri}")
    bucket = p.netloc or S3_BUCKET
    key = p.path.lstrip("/")
    return bucket, key

def s3_download_to_tmp(uri: str) -> str:
    """
    Atsisiunčia objektą į laikino failo kelią. Kodėl taip?
    - Boto3 turi efektyvų „multipart download“.
    - Dideliems failams taip saugiau (nekišam visko į atmintį).
    """
    bucket, key = parse_s3_uri(uri)
    fd, path = tempfile.mkstemp(prefix="weights_", suffix=os.path.splitext(key)[-1] or ".bin")
    os.close(fd)
    s3.download_file(bucket, key, path)
    return path

def s3_put_bytes(bucket: str, key: str, data: bytes, content_type: str) -> None:
    """Įkelia bytes į S3 (vieno šūvio upload; dideliems failams realybėje naudotum Multipart Upload)."""
    s3.put_object(Bucket=bucket, Key=key, Body=data, ContentType=content_type)

def s3_put_json(bucket: str, key: str, obj: dict) -> None:
    """Patogus JSON upload'as."""
    s3_put_bytes(bucket, key, json.dumps(obj).encode("utf-8"), "application/json")

def next_version() -> int:
    """
    S3'e laikom paprastą versijos skaitliuką `global/version.txt`.
    Tai leidžia turėti monotoniškai augančias globalių modelių versijas.
    """
    vkey = "global/version.txt"
    try:
        cur = int(s3.get_object(Bucket=S3_BUCKET, Key=vkey)["Body"].read().decode().strip())
    except Exception:
        cur = 0
    cur += 1
    s3.put_object(Bucket=S3_BUCKET, Key=vkey, Body=str(cur).encode())
    return cur

# =========================
# Svorių failų nuskaitymas
# =========================

def load_weights_file(path: str) -> np.ndarray:
    """
    Įkrauna svorius į NumPy vektorių.
    Palaikomi formatai:
    - JSON: [0.1, 0.2, ...] – paprasta demonstracijai
    - .npy / .npz: realybei artimesni (kompaktiškesni ir greitesni)
    Naudojame float64 skaičiavimui (tiksliau), vėliau saugojimo metu galim konvertuoti į float32.
    """
    ext = os.path.splitext(path)[-1].lower()
    if ext == ".npy":
        arr = np.load(path, mmap_mode="r")  # nekeliam pilnai į RAM
        return np.array(arr, dtype=np.float64)
    elif ext == ".npz":
        npz = np.load(path, mmap_mode="r")
        first = sorted(npz.files)[0]
        return np.array(npz[first], dtype=np.float64)
    else:
        with open(path, "rb") as f:
            data = json.load(f)
        return np.array(list(map(float, data)), dtype=np.float64)

# =========================
# FedAvg (svorinis)
# =========================

def fedavg_weighted(vectors: List[tuple[np.ndarray, float]]) -> tuple[list[float], int, int]:
    """
    Svorinis vidurkis: mean = Σ(v_i * n_i) / Σ n_i
    - v_i: kliento svorių vektorius
    - n_i: to kliento sample count (num_samples) – svoris
    Grąžina: (mean_as_list, used_count, dims)
    """
    if not vectors:
        return [], 0, 0

    # Apsidraudimui naudojam mažiausią bendrą dimensiją – saugo nuo neatitikimų
    dims = min(vec.shape[0] for vec, _ in vectors if vec is not None and vec.size > 0)
    if dims == 0:
        return [], 0, 0

    total = np.zeros(dims, dtype=np.float64)
    denom = 0.0
    used  = 0

    for vec, w in vectors:
        if vec is None or vec.shape[0] < dims:
            continue
        ww = float(max(w, 0.0))   # blogi/negatyvūs svoriai → 0
        total += vec[:dims] * ww
        denom += ww
        used  += 1

    if denom == 0.0 or used == 0:
        return [], 0, 0

    mean = (total / denom).tolist()
    return mean, used, dims

# =========================
# MQ: meta žinučių „mini-batch“
# =========================

async def drain_meta(ch) -> tuple[list[aio_pika.IncomingMessage], list[dict]]:
    """
    Per TIMEBOX_SEC sekundžių traukiam meta žinutes iš IN_QUEUE.
    - „dedupinam“ tame pačiame cikle pagal (client_id, round, uri),
      kad du kartus neišskaitytume to paties indėlio.
    - Žinutes ACK'insime vėliau tik po sėkmingo apdorojimo.
    """
    q = await ch.declare_queue(IN_QUEUE, durable=True)
    msgs, metas = [], []
    start = time.time()
    seen = set()

    while time.time() - start < TIMEBOX_SEC:
        try:
            m = await q.get(timeout=1)   # laukiam iki 1 s
        except Exception:
            m = None
        if not m:
            continue

        msgs.append(m)
        try:
            meta = json.loads(m.body.decode())
            uri = meta.get("uri")
            cid = meta.get("client_id")
            rnd = meta.get("round")
            if uri and cid is not None and rnd is not None:
                key = (cid, rnd, uri)
                if key in seen:
                    continue
                seen.add(key)
                metas.append(meta)
        except Exception:
            # blogas formatas – praleidžiam (bet žinutę vėliau vis tiek ACK'insim,
            # kad nekauptume „šlamšto“)
            pass

    return msgs, metas

# =========================
# Atsisiuntimas + įkrovimas
# =========================

def download_and_load(meta: dict) -> tuple[np.ndarray, float]:
    """
    Vienai meta žinutei:
    - parsisiunčiam failą iš S3 į laikiną kelią,
    - įkraunam į NumPy,
    - grąžinam (vektorių, num_samples).
    """
    path = s3_download_to_tmp(meta["uri"])
    try:
        vec = load_weights_file(path)
    finally:
        # visada bandome ištrinti laikiną failą
        try:
            os.remove(path)
        except Exception:
            pass
    return vec, float(meta.get("num_samples", 1.0) or 1.0)

# =========================
# Globalo saugojimas
# =========================

def save_global(version: int, mean_vec: list[float], used: int, dims: int) -> str:
    """
    Įkeliame globalų modelį į S3:
    - `global/round-<version>/global.(json|npy)`
    - atnaujiname `global/latest.json` (greitam „kur yra paskutinė versija?“)
    Grąžinam s3:// URI į globalą.
    """
    ts = datetime.utcnow().isoformat()
    ext = "json" if OUTPUT_FMT == "json" else "npy"
    gkey = f"global/round-{version}/global.{ext}"
    latest_key = "global/latest.json"

    if OUTPUT_FMT == "json":
        payload = {"version": version, "weights": mean_vec, "count": used, "dims": dims, "created_at": ts}
        s3_put_json(S3_BUCKET, gkey, payload)
    else:
        # NPY – kompaktiškiau ir greičiau vartoti realioms bibliotekoms
        buf = io.BytesIO()
        np.save(buf, np.asarray(mean_vec, dtype=np.float32))  # saugojimui pakanka float32
        s3_put_bytes(S3_BUCKET, gkey, buf.getvalue(), "application/octet-stream")

    s3_put_json(S3_BUCKET, latest_key, {
        "version": version,
        "uri": f"s3://{S3_BUCKET}/{gkey}",
        "created_at": ts
    })

    return f"s3://{S3_BUCKET}/{gkey}"

# =========================
# Vieno ciklo logika
# =========================

async def run_once(ch) -> bool:
    """
    1) Pasiimam meta žinutes (mini-batch).
    2) Svorius parsisiunčiam LYGIAGRETAI (iki MAX_CONC).
    3) Skaičiuojam svorinį FedAvg.
    4) Įkeliame globalą į S3 ir pranešame į OUT_QUEUE.
    5) ACK'iname visas žinutes iš to ciklo.
    """
    msgs, metas = await drain_meta(ch)
    if not msgs:
        print("[AGG] no meta messages")
        return False

    # Lygiagretus siuntimasis iš S3 → spartesnis throughput (bet RAM išlaidos valdomos)
    vectors: List[tuple[np.ndarray, float]] = []
    with ThreadPoolExecutor(max_workers=MAX_CONC) as pool:
        futures = [pool.submit(download_and_load, m) for m in metas]
        for f in as_completed(futures):
            try:
                vectors.append(f.result())
            except Exception as e:
                print("[AGG] download/load failed:", e)

    mean, used, dims = fedavg_weighted(vectors)
    if used == 0:
        # nėra galiojančių įrašų – ACK, kad nebegulėtų eilėje
        for m in msgs:
            await m.ack()
        print("[AGG] nothing to aggregate")
        return False

    # Nauja versija – S3'e laikomas skaitliukas
    version = next_version()
    global_uri = save_global(version, mean, used, dims)
    print(f"[AGG] uploaded global v{version} -> {global_uri}")

    # Pranešimas klientams per MQ – jie nebeturi „pollinti“ S3
    await ch.declare_queue(OUT_QUEUE, durable=True)
    upd = {
        "round": version,
        "global_uri": global_uri,
        "count": used,
        "dims": dims,
        "created_at": datetime.utcnow().isoformat()
    }
    await ch.default_exchange.publish(
        aio_pika.Message(
            body=json.dumps(upd).encode(),
            delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
            content_type="application/json"
        ),
        routing_key=OUT_QUEUE
    )
    print(f"[AGG] published model update v{version} -> {OUT_QUEUE}")

    # Tik po sėkmingo įkėlimo ir pranešimo ACK'inam – jei kas nutrūks, žinutės nebus prarastos
    for m in msgs:
        await m.ack()
    return True

# =========================
# Pagrindinis „daemon“ ciklas
# =========================

async def main():
    print(f"[AGG] start: in={IN_QUEUE} out={OUT_QUEUE} s3={S3_ENDPOINT} bucket={S3_BUCKET} fmt={OUTPUT_FMT}")
    # robust ryšys su RabbitMQ (auto-reconnect)
    conn = await aio_pika.connect_robust(RABBIT_URL)
    async with conn:
        ch = await conn.channel()
        # didelis prefetch leidžia greitai „susiurbti“ mini-batch;
        await ch.set_qos(prefetch_count=10000)

        while True:
            try:
                await run_once(ch)
            except Exception as e:
                # Nenumatyta klaida – nenugriauna proceso; kitą ciklą bandysim vėl
                print("[AGG] error:", e)
            await asyncio.sleep(INTERVAL_SEC)

if __name__ == "__main__":
    asyncio.run(main())
