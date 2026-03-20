"""
Redis-backed job queue for sequential GPU video processing.

Ensures only one video generates at a time (GPU can't multiplex).
Jobs are persisted in Redis so they survive server restarts and
clients can poll status from any process.

Queue flow:
  1. API receives request → enqueue(job_id, payload) → returns immediately
  2. Worker loop pulls one job at a time → process_fn(job_id, payload)
  3. Client polls GET /job/{job_id} → status + queue_position
"""
import os
import time
import json
import asyncio
from typing import Optional, Callable, Awaitable, Any
from loguru import logger

import redis.asyncio as aioredis


class JobQueue:
    """Redis-backed sequential job queue."""

    QUEUE_KEY = "nosi:job_queue"
    JOB_PREFIX = "nosi:job:"
    JOB_TTL = 3600 * 24  # Jobs expire after 24h

    def __init__(self, redis_url: str):
        self._redis_url = redis_url
        self.redis: Optional[aioredis.Redis] = None
        self._worker_task: Optional[asyncio.Task] = None
        self._process_fn: Optional[Callable] = None

    async def connect(self):
        """Connect to Redis."""
        self.redis = aioredis.from_url(
            self._redis_url,
            decode_responses=True,
        )
        # Verify connection
        await self.redis.ping()
        logger.info(f"Job queue connected to Redis: {self._redis_url}")

    async def close(self):
        """Shutdown worker and close Redis connection."""
        if self._worker_task:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        if self.redis:
            await self.redis.close()
        logger.info("Job queue closed")

    # ------------------------------------------------------------------ #
    #                         Job Management                               #
    # ------------------------------------------------------------------ #

    async def enqueue(self, job_id: str, job_type: str, payload: dict) -> int:
        """Add a job to the queue.

        Args:
            job_id: Unique job identifier.
            job_type: "generate_video" or "audio_pipeline".
            payload: Serializable dict with request params.

        Returns:
            Queue position (1-based).
        """
        key = f"{self.JOB_PREFIX}{job_id}"
        await self.redis.hset(key, mapping={
            "job_id": job_id,
            "status": "queued",
            "job_type": job_type,
            "payload": json.dumps(payload),
            "video_url": "",
            "audio_url": "",
            "hls_url": "",
            "transcript": payload.get("text", ""),
            "duration": "",
            "error": "",
        })
        await self.redis.expire(key, self.JOB_TTL)
        await self.redis.rpush(self.QUEUE_KEY, job_id)

        position = await self.redis.llen(self.QUEUE_KEY)
        logger.info(f"Job {job_id} enqueued (type={job_type}, position={position})")
        return position

    async def get_job(self, job_id: str) -> Optional[dict]:
        """Get job status from Redis."""
        data = await self.redis.hgetall(f"{self.JOB_PREFIX}{job_id}")
        if not data:
            return None
        return data

    async def update_job(self, job_id: str, **fields):
        """Update specific fields on a job."""
        key = f"{self.JOB_PREFIX}{job_id}"
        mapping = {}
        for k, v in fields.items():
            if v is None:
                mapping[k] = ""
            else:
                mapping[k] = str(v)
        await self.redis.hset(key, mapping=mapping)

    async def get_queue_position(self, job_id: str) -> int:
        """Get 1-based position in queue. 0 = not queued (processing or done)."""
        queue = await self.redis.lrange(self.QUEUE_KEY, 0, -1)
        for i, jid in enumerate(queue):
            if jid == job_id:
                return i + 1
        return 0

    async def queue_length(self) -> int:
        """Number of jobs waiting in queue."""
        return await self.redis.llen(self.QUEUE_KEY)

    # ------------------------------------------------------------------ #
    #                        Worker Loop                                   #
    # ------------------------------------------------------------------ #

    async def _mark_pod_active(self):
        """Tell the autoscaler this pod just did work — resets idle timer."""
        pod_id = os.environ.get("GPU_POD_ID")
        if pod_id and self.redis:
            await self.redis.set(f"scaler:pod:last_active:{pod_id}", str(time.time()))

    def start_worker(self, process_fn: Callable[[str, str, dict], Awaitable[dict]]):
        """Start the background worker that processes jobs sequentially.

        Args:
            process_fn: async function(job_id, job_type, payload) -> result dict.
                Must return dict with video_url, audio_url, etc. on success.
                Should raise on failure.
        """
        self._process_fn = process_fn
        self._worker_task = asyncio.create_task(self._worker_loop())
        logger.info("Job queue worker started (sequential GPU processing)")

    async def _worker_loop(self):
        """Pull and process one job at a time. Never exits except on cancel."""
        while True:
            try:
                # Block until a job is available (1s timeout to check for cancel)
                result = await self.redis.blpop(self.QUEUE_KEY, timeout=1)
                if result is None:
                    continue

                _, job_id = result
                logger.info(f"Worker picked up job {job_id}")
                await self._mark_pod_active()

                # Mark as processing with timestamp so scaler can detect stale jobs
                await self.update_job(
                    job_id, status="processing",
                    processing_started_at=str(time.time()),
                )

                # Load payload
                job_data = await self.get_job(job_id)
                if job_data is None:
                    logger.warning(f"Job {job_id} not found in Redis, skipping")
                    continue

                job_type = job_data.get("job_type", "generate_video")
                payload = json.loads(job_data.get("payload", "{}"))

                # Process (GPU-bound, runs one at a time)
                try:
                    result = await self._process_fn(job_id, job_type, payload)
                    await self.update_job(
                        job_id,
                        status="completed",
                        video_url=result.get("video_url", ""),
                        audio_url=result.get("audio_url", ""),
                        hls_url=result.get("hls_url", ""),
                        transcript=result.get("transcript", ""),
                        duration=result.get("duration", ""),
                    )
                    logger.info(f"Job {job_id} completed")
                    await self._mark_pod_active()
                except Exception as e:
                    logger.error(f"Job {job_id} failed: {e}")
                    await self.update_job(job_id, status="failed", error=str(e))
                    await self._mark_pod_active()

            except asyncio.CancelledError:
                logger.info("Worker cancelled, shutting down")
                break
            except Exception as e:
                logger.error(f"Worker loop error: {e}")
                await asyncio.sleep(1)
