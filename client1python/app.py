import os, json, random, hashlib
from pathlib import Path
from datetime import datetime
import boto3
from botocore.config import Config
import requests
from fastapi import FastAPI
from fastapi.responses import JSONResponse

S3_ENDPOINT   = os.getenv("S3_ENDPOINT", "http://minio:9000")
S3_BUCKET     = os.getenv("S3_BUCKET", "flstore")
S3_ACCESS_KEY = os.getenv("S3_ACCESS_KEY", "minio")
S3_SECRET_KEY = os.getenv("S3_SECRET_KEY", "minio12345!")
CLIENT_ID     = os.getenv("CLIENT_ID", "client1")
BASE_PREFIX   = os.getenv("BASE_PREFIX", f"clients/{CLIENT_ID}")
CENTRAL_API   = os.getenv("CENTRAL_API_URL", "http://api-node:8000")
WEIGHTS_DIM   = int(os.getenv("WEIGHTS_DIM", "8"))
NUM_SAMPLES   = int(os.getenv("NUM_SAMPLES", "1000"))
DATA_DIR      = Path(os.getenv("DATA_DIR", "/data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
ROUND_FILE    = DATA_DIR / "round.txt"
MODEL_FILE = DATA_DIR / "model.json"
LOCAL_VERSION_FILE = DATA_DIR / "version.txt"
ARCHIVE_TEMPLATE = DATA_DIR / "model-{}.json"

# S3 client (MinIO)
s3 = boto3.client(
    "s3",
    endpoint_url=S3_ENDPOINT,
    region_name="eu-central-1",
    aws_access_key_id=S3_ACCESS_KEY,
    aws_secret_access_key=S3_SECRET_KEY,
    config=Config(signature_version="s3v4"),
)

app = FastAPI(title="client1python")


def read_local_version() -> str | None:
    if LOCAL_VERSION_FILE.exists():
        try:
            v = LOCAL_VERSION_FILE.read_text().strip()
            return v or None
        except Exception:
            return None
    return None

def write_local_version(v: str) -> None:
    LOCAL_VERSION_FILE.write_text(str(v).strip())

def parse_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"Neleistinas URI: {uri!r}")
    rest = uri[5:]
    parts = rest.split("/", 1)
    if len(parts) != 2:
        raise ValueError(f"Neleistinas S3 URI: {uri!r}")
    return parts[0], parts[1]

def is_newer_version(latest: str, local: str | None) -> bool:
    """
    Paprastas palyginimas:
    - jei abi versijos yra sveikieji skaičiai -> lygina skaičiais
    - kitu atveju -> tiesiog tikrina ar skirtingos (t.y. naujesnė jei nesutampa)
    """
    if local is None:
        return True
    try:
        la = int(latest)
        lb = int(local)
        return la > lb
    except Exception:
        return latest != local

def next_round() -> int:
    if ROUND_FILE.exists():
        try:
            val = int(ROUND_FILE.read_text().strip())
        except Exception:
            val = 0
    else:
        val = 0
    val += 1
    ROUND_FILE.write_text(str(val))
    return val

def make_weights(n: int) -> list[float]:
    return [round(random.uniform(0.0, 1.0), 4) for _ in range(n)]

def sha256_bytes(b: bytes) -> str:
    h = hashlib.sha256()
    h.update(b)
    return "sha256:" + h.hexdigest()

@app.get("/health")
def health():
    return {"ok": True, "client": CLIENT_ID}

@app.post("/train")
def train():
    # 1) sugeneruojam round ir svorius
    rnd = next_round()
    weights = make_weights(WEIGHTS_DIM)
    ts = datetime.utcnow().isoformat()

    # 2) paruošiam S3 key
    key = f"{BASE_PREFIX}-round-{rnd}-weights.json"
    uri = f"s3://{S3_BUCKET}/{key}"
    body = json.dumps(weights).encode("utf-8")
    checksum = sha256_bytes(body)

    # 3) upload į MinIO
    try:
        s3.put_object(Bucket=S3_BUCKET, Key=key, Body=body, ContentType="application/json")
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": "upload_failed", "detail": str(e)})

    # 4) pranešam centriniam API
    meta = {
        "client_id": CLIENT_ID,
        "round": rnd,
        "uri": uri,
        "num_samples": NUM_SAMPLES,
        "metrics": {"loss": round(random.uniform(0.2, 0.8), 3)},
        "checksum": checksum,
        "ts": ts,
    }
    try:
        r = requests.post(f"{CENTRAL_API}/weights/notify", json=meta, timeout=10)
        r.raise_for_status()
        notify = r.json()
    except Exception as e:
        return JSONResponse(status_code=502, content={"error": "notify_failed", "detail": str(e), "meta": meta})

    return {
        "status": "ok",
        "uploaded": uri,
        "notify": notify,
        "weights_preview": weights[:min(5, len(weights))],
        "round": rnd
    }

@app.get("/update")
def update_if_new() -> dict:
    """
    Pareikalauja latest iš CENTRAL_API ir, jei latest.version > local version,
    parsisiunčia latest.uri iš S3 ir atnaujina /data/model.json + /data/version.txt.
    """
    # 1) pasiimame latest iš central API
    try:
        resp = requests.get(f"{CENTRAL_API}/model/latest", timeout=10)
        resp.raise_for_status()
        payload = resp.json() or {}
        latest = payload.get("latest")
    except Exception as e:
        return JSONResponse(status_code=502, content={"error": "latest_fetch_failed", "detail": str(e)})

    if not latest or "version" not in latest or "uri" not in latest:
        return JSONResponse(status_code=500, content={"error": "latest_payload_invalid", "detail": latest})

    latest_version = str(latest["version"])
    latest_uri = str(latest["uri"])
    created_at = latest.get("created_at")

    # 2) vietinė versija
    local_version = read_local_version()

    if not is_newer_version(latest_version, local_version):
        return {
            "status": "up_to_date",
            "version": local_version,
            "latest_version": latest_version,
            "uri": latest_uri,
            "created_at": created_at
        }

    # 3) parsisiunčiam iš S3 ir įrašom
    try:
        bucket, key = parse_s3_uri(latest_uri)
        # atsisiųsim į laikiną archyvą ir tada perrašysim active model.json
        archive_path = ARCHIVE_TEMPLATE.with_name(ARCHIVE_TEMPLATE.name.format(latest_version))
        # boto3.download_file expects (Bucket, Key, Filename)
        s3.download_file(bucket, key, str(archive_path))
        # perrašom aktyvų modelį
        MODEL_FILE.write_bytes(archive_path.read_bytes())
        # atnaujinam lokalią versiją
        write_local_version(latest_version)
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": "download_or_write_failed", "detail": str(e), "uri": latest_uri})

    return {
        "status": "updated",
        "version": latest_version,
        "previous_version": local_version,
        "uri": latest_uri,
        "created_at": created_at,
        "saved_archive": str(archive_path),
        "active": str(MODEL_FILE)
    }
