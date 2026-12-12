"""
Shared API dependencies / state.

This module centralises singleton engines, caches, and persistence init so
route modules stay thin and consistent.

Changes from v2.2 review:
  - Shared ThreadPoolExecutor (M4) — no more per-request pool creation
  - Rate limiters exposed for all CPU-heavy endpoints (M1)
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

from app.core.config import settings
from app.models import database as db
from app.defense.engine import HumanInTheLoopQueue, StabilityAwareAutoDefense
from app.demo.data_generator import get_demo_data  # noqa: F401  (routes use it as deps.X)
from app.demo.real_datasets import DATASET_CATALOG, get_real_dataset  # noqa: F401  (routes use it as deps.X)
from app.detection.pipeline import DetectionPipeline
from app.forensics.engine import (
    AttackTypeClassifier,
    BlastRadiusMapper,
    InjectionPatternReconstructor,
)
from app.ingestion.csv_engine import CSVIngestionEngine  # noqa: F401  (routes use it as deps.X)
from app.ingestion.model_engine import ModelScanEngine
from app.utils.serialization import to_serializable  # noqa: F401  (routes use it as deps.X)
from app.core.rate_limit import make_limiter

# ── Database init ─────────────────────────────────────────────────────────────
db.init_db()

# Retention (VERITAS_RETENTION_DAYS, and VERITAS_AUDIT_RETENTION_DAYS for the audit log): purged at start and then every RETENTION_EVERY while the process runs
# (main.py's lifespan checks hourly), so a server that stays up does not keep results past the promised age.
from datetime import datetime as _dt, timedelta as _td, timezone as _tz

RETENTION_EVERY = _td(hours=6)
_retention_lock = threading.Lock()
_last_purge: _dt | None = None


def purge_if_due(now: _dt | None = None) -> bool:
    """Purge results older than the retention period if the last purge is RETENTION_EVERY old. True when it ran."""
    global _last_purge
    now = now or _dt.now(_tz.utc)
    with _retention_lock:
        if _last_purge is not None and now - _last_purge < RETENTION_EVERY:
            return False
        _last_purge = now
    db.purge_older_than(settings.retention_days)
    db.purge_audit_older_than(settings.audit_retention_days)   # the audit log has its own, longer retention
    return True


purge_if_due()


# ── Shared worker pool ────────────────────────────────────────────────────────
# CPU-bound detection work runs here (never on the event loop). Adjust the size
# via MAX_ANALYSIS_WORKERS. A thread pool is required: routes submit closures,
# which a process pool cannot pickle.
import os as _os

_MAX_WORKERS = int(_os.getenv("MAX_ANALYSIS_WORKERS", "4"))
_worker_pool = ThreadPoolExecutor(max_workers=_MAX_WORKERS, thread_name_prefix="veritas-analysis")


def get_thread_pool() -> ThreadPoolExecutor:
    """Return the shared analysis worker pool."""
    return _worker_pool


# ── Singletons ────────────────────────────────────────────────────────────────
classifier    = AttackTypeClassifier()
reconstructor = InjectionPatternReconstructor()
blast_mapper  = BlastRadiusMapper()
defense       = StabilityAwareAutoDefense()
hitl          = HumanInTheLoopQueue()
model_engine  = ModelScanEngine()


def new_detection_pipeline(**kwargs) -> DetectionPipeline:
    """Create an isolated pipeline instance for concurrent analyses."""
    return DetectionPipeline(**kwargs)


def owner_scope(user: dict) -> str:
    """Whose rows a list/read endpoint may show: everyone's for an admin (enrolled in 2FA when that is required),
    otherwise only the caller's."""
    from app.core.security import sees_everyone
    return db.ALL_OWNERS if sees_everyone(user) else user["id"]


def resolve_latest_result(owner_id: str, prefer: str = "auto") -> dict | None:
    """The owner's best available analysis, without generating synthetic data. Never another user's.

    prefer:
      auto         → real first; demo only as last resort
      real         → upload / real_dataset only (no demo)
      upload       → upload only
      real_dataset → real_dataset only
      demo         → demo only
    """
    prefer = (prefer or "auto").lower()
    if prefer in ("demo", "upload", "real_dataset"):
        return db.get_latest(owner_id, source=prefer)
    return db.get_latest_real(owner_id) or (None if prefer == "real" else db.get_latest(owner_id))


# ── Rate limiters ─────────────────────────────────────────────────────────────
# CPU-heavy analysis endpoints — shared limiter: 10 requests / 60 s per user+IP.
# Used by upload, model scan, real-dataset analysis, demo run, and red-team.
# Process-local by design for the single-instance prototype; production
# deployments should enforce the same policy at the gateway/shared store.
analysis_rate_limiter = make_limiter("analysis", 10, 60)


# ── WebSocket broadcast helper ────────────────────────────────────────────────

async def broadcast_demo_events(manager, result: dict, owner_id: str) -> None:
    """Broadcast detection events to all connected WebSocket clients."""
    await manager.broadcast(
        "sample_analyzed",
        {
            "n_samples": result.get("n_samples"),
            "suspicion_score": result.get("overall_suspicion_score"),
            "layer_scores": result.get("layer_scores"),
        },
        owner_id=owner_id,
    )

    if result.get("verdict") and result.get("verdict") != "CLEAN":
        blast = result.get("blast_radius") or {}
        attack_class = result.get("attack_classification") or {}
        pattern = result.get("injection_pattern") or {}

        await manager.broadcast(
            "attack_confirmed",
            {
                "attack_type": attack_class.get("attack_type"),
                "confidence": attack_class.get("confidence"),
                "narrative": (pattern.get("narrative") or "")[:200],
                "blast_radius": {
                    "n_batches": blast.get("n_batches_affected"),
                    "n_models": blast.get("n_models_affected"),
                    "impact_pct": blast.get("prediction_impact_pct"),
                },
            },
            owner_id=owner_id,
        )

    defense_action = result.get("defense_action") or {}
    if defense_action.get("action") in ("quarantine", "soft_quarantine"):
        await manager.broadcast(
            "defense_triggered",
            {
                "action": defense_action.get("action"),
                "samples_affected": defense_action.get("samples_affected"),
                "model_stable": defense_action.get("model_stable", True),
            },
            owner_id=owner_id,
        )

    if result.get("hitl_case"):
        await manager.broadcast(
            "human_review_required",
            {
                "case_id": result["hitl_case"].get("case_id"),
                "suspicion_score": result["hitl_case"].get("suspicion_score"),
                "deadline": result["hitl_case"].get("deadline"),
            },
            owner_id=owner_id,
        )
