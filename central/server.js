import express from "express";
import amqplib from "amqplib";
import { S3Client, GetObjectCommand, HeadObjectCommand } from "@aws-sdk/client-s3";

const PORT = process.env.PORT || 8000;
const RABBIT_URL = process.env.RABBIT_URL || "amqp://guest:guest@rabbitmq:5672";
const QUEUE_NAME = process.env.QUEUE_NAME || "weights_meta_in";
const QUEUE_MODEL_UPDATES ="model_updates";
const BODY_LIMIT = process.env.BODY_LIMIT || "1mb";

const S3_ENDPOINT  = process.env.S3_ENDPOINT  || "http://minio:9000";
const S3_REGION    = process.env.S3_REGION    || "eu-central-1";
const S3_ACCESS    = process.env.S3_ACCESS_KEY || "minio";
const S3_SECRET    = process.env.S3_SECRET_KEY || "minio12345!";
const S3_BUCKET    = process.env.S3_BUCKET    || "flstore";
const GLOBAL_LATEST_KEY = process.env.GLOBAL_LATEST_KEY || "global/latest.json";

const GLOBAL_PREFIX      = process.env.GLOBAL_PREFIX || "global";
const GLOBAL_VERSION_KEY = process.env.GLOBAL_VERSION_KEY || `${GLOBAL_PREFIX}/version.txt`;
const GLOBAL_EXT         = (process.env.GLOBAL_EXT || "json").toLowerCase(); // suderinti su agregatoriumi (OUTPUT_FORMAT)


const s3 = new S3Client({
    endpoint: S3_ENDPOINT,
    region: S3_REGION,
    forcePathStyle: true,
    credentials: { accessKeyId: S3_ACCESS, secretAccessKey: S3_SECRET }
});

async function streamToString(stream) {
    const chunks = [];
    for await (const c of stream) chunks.push(Buffer.from(c));
    return Buffer.concat(chunks).toString("utf-8");
}

function globalKeyFor(version) {
    return `${GLOBAL_PREFIX}/round-${version}/global.${GLOBAL_EXT}`;
}

const app = express();
app.use(express.json({ limit: BODY_LIMIT }));

let channel = null;

async function connectRabbit(maxRetries = 30, delayMs = 2000) {
    for (let i = 1; i <= maxRetries; i++) {
        try {
            const conn = await amqplib.connect(RABBIT_URL);
            const ch = await conn.createChannel();
            await ch.assertQueue(QUEUE_NAME, { durable: true });
            console.log(`[AMQP] Connected. Queue ready: ${QUEUE_NAME}`);

            await ch.assertQueue(QUEUE_MODEL_UPDATES, { durable: true });
            console.log(`[AMQP] Connected. Queue ready: ${QUEUE_MODEL_UPDATES}`);

            return ch;
        } catch (e) {
            console.warn(`[AMQP] Retry ${i}/${maxRetries} in ${delayMs}ms…`, e.message);
            await new Promise(r => setTimeout(r, delayMs));
        }
    }
    throw new Error("RabbitMQ connection failed");
}

(async () => {
    channel = await connectRabbit();
})().catch(err => {
    console.error("Fatal AMQP init error:", err);
    process.exit(1);
});

app.get("/health", (_req, res) => {
    res.json({ ok: true });
});

app.get("/", (_req, res) => {
    res.json({
        name: "central-api-node",
        health: { path: "/health" }
    });
});

// META pranešimas iš kliento: { client_id, round, uri, num_samples?, metrics?, checksum?, ts? }
app.post("/weights/notify", (req, res) => {
    if (!channel) return res.status(503).json({ error: "MQ not ready" });

    const { client_id, round, uri, num_samples, metrics, checksum, ts } = req.body || {};

    // Minimalūs patikrinimai
    if (typeof client_id !== "string" || client_id.length === 0) {
        return res.status(400).json({ error: "client_id required (string)" });
    }
    if (typeof round !== "number" || !Number.isFinite(round)) {
        return res.status(400).json({ error: "round required (number)" });
    }
    if (typeof uri !== "string" || !uri.startsWith("s3://")) {
        return res.status(400).json({ error: "uri required (s3://bucket/key...)" });
    }
    if (num_samples !== undefined && !Number.isFinite(Number(num_samples))) {
        return res.status(400).json({ error: "num_samples must be a number if provided" });
    }
    if (metrics !== undefined && (typeof metrics !== "object" || Array.isArray(metrics))) {
        return res.status(400).json({ error: "metrics must be an object if provided" });
    }
    if (checksum !== undefined && typeof checksum !== "string") {
        return res.status(400).json({ error: "checksum must be a string if provided" });
    }

    const msg = {
        client_id,
        round,
        uri,
        num_samples: num_samples ? Number(num_samples) : 0,
        metrics: metrics || null,
        checksum: checksum || null,
        ts: ts || new Date().toISOString()
    };

    try {
        channel.sendToQueue(
            QUEUE_NAME,
            Buffer.from(JSON.stringify(msg)),
            { persistent: true, contentType: "application/json" }
        );
        return res.json({ status: "queued", queue: QUEUE_NAME, uri, round });
    } catch (e) {
        console.error("Publish error:", e);
        return res.status(500).json({ error: "Publish failed", message: e.message });
    }
});

app.get("/model/latest", async (_req, res) => {
    try {
        const verObj = await s3.send(new GetObjectCommand({ Bucket: S3_BUCKET, Key: GLOBAL_VERSION_KEY }));
        const version = parseInt((await streamToString(verObj.Body)).trim(), 10) || 0;
        const key = globalKeyFor(version);
        const head = await s3.send(new HeadObjectCommand({ Bucket: S3_BUCKET, Key: key })); // jei nėra – mes 404

        return res.json({
            latest: {
                version,
                uri: `s3://${S3_BUCKET}/${key}`,
                created_at: head.LastModified?.toISOString?.() || null
            }
        });
    } catch (e) {
        const code = e?.$metadata?.httpStatusCode || 500;
        if (code === 404) return res.status(404).json({ error: "no_global_yet" });
        console.error("latest error:", e);
        return res.status(500).json({ error: "latest_failed", message: e.message || String(e) });
    }
});

app.listen(PORT, "0.0.0.0", () => {
    console.log(`API listening on :${PORT}`);
});
