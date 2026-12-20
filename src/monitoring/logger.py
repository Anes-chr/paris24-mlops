from __future__ import annotations

import atexit
import json
import math
import os
import queue
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        fval = float(value)
        if not math.isfinite(fval):
            return None
        return fval
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _to_jsonable(value.tolist())
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


class InferenceLogger:
    """Thread-safe queue-backed JSONL logger with optional non-blocking W&B logging."""

    def __init__(
        self,
        project: str = "paris24-mlops",
        log_path: str | Path = "logs/inference_log.jsonl",
        enable_wandb: bool = True,
    ) -> None:
        self.project = project
        self.log_path = Path(log_path)
        self.enable_wandb = enable_wandb

        self._file_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._wandb_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=500)
        self._file_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._wandb_failed = False
        self._wandb_run: Any = None

        self._writer_thread = threading.Thread(
            target=self._writer_loop,
            name="inference-jsonl-writer",
            daemon=True,
        )
        self._writer_thread.start()

        self._wandb_thread: threading.Thread | None = None
        if self.enable_wandb:
            self._wandb_thread = threading.Thread(
                target=self._wandb_loop,
                name="inference-wandb-writer",
                daemon=True,
            )
            self._wandb_thread.start()

        atexit.register(self.flush)

    def log_prediction(
        self,
        model_name: str,
        model_version: str,
        inputs: dict[str, Any],
        prediction: Any,
        latency_ms: float,
    ) -> str:
        event_id = str(uuid.uuid4())
        record = {
            "event_type": "prediction",
            "event_id": event_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_name": str(model_name),
            "model_version": str(model_version),
            "inputs": _to_jsonable(inputs),
            "prediction": _to_jsonable(prediction),
            "latency_ms": round(float(latency_ms), 4),
        }
        self._file_queue.put(record)
        self._enqueue_wandb(
            {
                "inference/latency_ms": float(latency_ms),
                "inference/prediction_count": 1,
            }
        )
        return event_id

    def log_feedback(
        self,
        event_id: str,
        helpful: bool,
        comment: str = "",
    ) -> None:
        record = {
            "event_type": "feedback",
            "event_id": str(event_id),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "helpful": bool(helpful),
            "comment": str(comment).strip(),
        }
        self._file_queue.put(record)
        self._enqueue_wandb(
            {
                "feedback/helpful": 1.0 if helpful else 0.0,
            }
        )

    def get_summary(self, limit_recent: int = 20) -> dict[str, Any]:
        # Wait only for local JSONL disk writes, never for network W&B calls.
        self._file_queue.join()

        predictions: list[dict[str, Any]] = []
        feedback_by_id: dict[str, dict[str, Any]] = {}

        if self.log_path.exists():
            with self._file_lock:
                with self.log_path.open("r", encoding="utf-8") as fh:
                    for raw_line in fh:
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        ev_type = rec.get("event_type")
                        if ev_type == "prediction":
                            predictions.append(rec)
                        elif ev_type == "feedback" and rec.get("event_id"):
                            feedback_by_id[str(rec["event_id"])] = rec

        latencies = [
            float(p["latency_ms"])
            for p in predictions
            if isinstance(p.get("latency_ms"), (int, float))
        ]
        p50 = float(np.percentile(latencies, 50)) if latencies else 0.0
        p95 = float(np.percentile(latencies, 95)) if latencies else 0.0

        feedback_values = [
            bool(fb.get("helpful")) for fb in feedback_by_id.values()
        ]
        feedback_count = len(feedback_values)
        pos_rate = (
            float(sum(feedback_values) / feedback_count)
            if feedback_count > 0
            else 0.0
        )

        recent_rows: list[dict[str, Any]] = []
        for pred in reversed(predictions[-limit_recent:]):
            fb = feedback_by_id.get(str(pred.get("event_id", "")))
            recent_rows.append(
                {
                    "event_id": pred.get("event_id", ""),
                    "timestamp": pred.get("timestamp", ""),
                    "model_name": pred.get("model_name", ""),
                    "model_version": pred.get("model_version", ""),
                    "inputs": pred.get("inputs", {}),
                    "prediction": pred.get("prediction"),
                    "latency_ms": pred.get("latency_ms", 0.0),
                    "helpful": fb.get("helpful") if fb else None,
                    "comment": fb.get("comment", "") if fb else "",
                }
            )

        return {
            "total_predictions": len(predictions),
            "p50_latency_ms": round(p50, 3),
            "p95_latency_ms": round(p95, 3),
            "positive_feedback_rate": round(pos_rate, 4),
            "feedback_count": feedback_count,
            "recent_rows": recent_rows,
        }

    def flush(self) -> None:
        self._file_queue.join()

    def _enqueue_wandb(self, payload: dict[str, Any]) -> None:
        if not self.enable_wandb or self._wandb_failed:
            return
        try:
            self._wandb_queue.put_nowait(payload)
        except queue.Full:
            pass

    def _writer_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                record = self._file_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                line = json.dumps(record, ensure_ascii=False)
                with self._file_lock:
                    with self.log_path.open("a", encoding="utf-8") as fh:
                        fh.write(line + "\n")
            except OSError:
                pass
            finally:
                self._file_queue.task_done()

    def _has_wandb_credentials(self) -> bool:
        mode = os.getenv("WANDB_MODE", "").lower()
        if mode == "disabled":
            return False
        if mode == "offline":
            return True
        if os.getenv("WANDB_API_KEY"):
            return True
        home = Path.home()
        return (home / ".netrc").exists() or (home / "_netrc").exists()

    def _wandb_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                payload = self._wandb_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                if self._wandb_failed:
                    continue
                import wandb

                if wandb.run is not None:
                    wandb.run.log(payload)
                    continue
                if self._wandb_run is None:
                    if not self._has_wandb_credentials():
                        self._wandb_failed = True
                        continue
                    self._wandb_run = wandb.init(
                        project=self.project,
                        job_type="inference-monitor",
                        reinit="return_previous",
                        settings=wandb.Settings(init_timeout=10, silent=True),
                    )
                if self._wandb_run is not None:
                    self._wandb_run.log(payload)
            except Exception:
                self._wandb_failed = True
            finally:
                self._wandb_queue.task_done()
