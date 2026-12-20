"""Model promotion gates and Weights & Biases artifact helpers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG: dict[str, Any] = {
    "wandb": {
        "project": "paris24-mlops",
        "entity": None,
    },
    "paths": {
        "noc_features": "data/processed/noc_features.parquet",
        "athlete_archetypes": "data/processed/athlete_archetypes.parquet",
        "athletes": "data/processed/athletes.parquet",
        "models_dir": "models",
        "reports_dir": "reports",
    },
    "drift": {
        "psi_warn": 0.15,
        "psi_alert": 0.25,
        "mae_degrade_ratio": 1.15,
    },
}


def load_config(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Load YAML config when present, falling back to safe defaults."""
    path = Path(config_path)
    if not path.exists():
        return dict(DEFAULT_CONFIG)
    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    merged = dict(DEFAULT_CONFIG)
    for key, val in loaded.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **val}
        else:
            merged[key] = val
    return merged


def evaluate_promotion_gate(
    candidate_metrics: dict[str, Any],
    prod_metrics: dict[str, Any] | None,
    primary: str = "cv_mae",
    lower_is_better: bool = True,
    min_delta: float = 0.0,
) -> dict[str, Any]:
    """Decide whether a candidate model strictly beats the current production model.

    Returns a dictionary containing ``promote`` (bool), ``reason`` (str),
    ``primary`` (str), ``candidate_value``, ``prod_value``, and ``delta``.
    """
    if not candidate_metrics or primary not in candidate_metrics:
        return {
            "promote": False,
            "reason": f"Candidate metrics missing primary key '{primary}'",
            "primary": primary,
            "lower_is_better": lower_is_better,
            "candidate_value": None,
            "prod_value": None,
            "delta": None,
        }

    cand_raw = candidate_metrics[primary]
    try:
        cand_val = float(cand_raw)
    except (TypeError, ValueError):
        return {
            "promote": False,
            "reason": f"Candidate '{primary}' is not numeric: {cand_raw!r}",
            "primary": primary,
            "lower_is_better": lower_is_better,
            "candidate_value": None,
            "prod_value": None,
            "delta": None,
        }

    if not math.isfinite(cand_val):
        return {
            "promote": False,
            "reason": f"Candidate '{primary}' is not finite: {cand_val}",
            "primary": primary,
            "lower_is_better": lower_is_better,
            "candidate_value": cand_val,
            "prod_value": None,
            "delta": None,
        }

    if not prod_metrics or primary not in prod_metrics or prod_metrics[primary] is None:
        return {
            "promote": True,
            "reason": f"No existing production baseline for '{primary}'; bootstrapping candidate",
            "primary": primary,
            "lower_is_better": lower_is_better,
            "candidate_value": cand_val,
            "prod_value": None,
            "delta": None,
        }

    prod_raw = prod_metrics[primary]
    try:
        prod_val = float(prod_raw)
    except (TypeError, ValueError):
        return {
            "promote": True,
            "reason": f"Production '{primary}' is invalid ({prod_raw!r}); replacing with valid candidate",
            "primary": primary,
            "lower_is_better": lower_is_better,
            "candidate_value": cand_val,
            "prod_value": None,
            "delta": None,
        }

    if not math.isfinite(prod_val):
        return {
            "promote": True,
            "reason": f"Production '{primary}' is not finite; replacing with valid candidate",
            "primary": primary,
            "lower_is_better": lower_is_better,
            "candidate_value": cand_val,
            "prod_value": prod_val,
            "delta": None,
        }

    delta = cand_val - prod_val
    if lower_is_better:
        passed = cand_val < (prod_val - min_delta)
        direction = "lower"
    else:
        passed = cand_val > (prod_val + min_delta)
        direction = "higher"

    if passed:
        reason = (
            f"Promoted: candidate {primary}={cand_val:.4f} beats "
            f"production {prod_val:.4f} ({direction} is better, delta={delta:+.4f})"
        )
    else:
        reason = (
            f"Rejected: candidate {primary}={cand_val:.4f} did not beat "
            f"production {prod_val:.4f} ({direction} is better, delta={delta:+.4f})"
        )

    return {
        "promote": passed,
        "reason": reason,
        "primary": primary,
        "lower_is_better": lower_is_better,
        "candidate_value": cand_val,
        "prod_value": prod_val,
        "delta": delta,
    }


def register_model_artifact(
    run: Any,
    artifact_name: str,
    artifact_path: str | Path,
    metadata: dict[str, Any] | None = None,
    aliases: list[str] | None = None,
    description: str | None = None,
    artifact_type: str = "model",
) -> Any:
    """Log a model artifact to W&B using aliases rather than deprecated link_artifact."""
    import wandb

    path = Path(artifact_path)
    if not path.exists():
        raise FileNotFoundError(f"Artifact path does not exist: {path}")

    resolved_aliases = list(aliases) if aliases is not None else ["production", "v1"]
    artifact = wandb.Artifact(
        name=artifact_name,
        type=artifact_type,
        description=description,
        metadata=metadata or {},
    )
    if path.is_dir():
        artifact.add_dir(str(path))
    else:
        artifact.add_file(str(path))

    logged = run.log_artifact(artifact, aliases=resolved_aliases)
    return logged


def init_wandb_run(
    project: str,
    name: str,
    job_type: str,
    config: dict[str, Any] | None = None,
    tags: list[str] | None = None,
    offline: bool = False,
    entity: str | None = None,
) -> Any:
    """Initialize a W&B run, returning None only if wandb cannot be imported."""
    import wandb

    mode = "offline" if offline else "online"
    kwargs: dict[str, Any] = {
        "project": project,
        "name": name,
        "job_type": job_type,
        "config": config or {},
        "tags": tags or [],
        "mode": mode,
    }
    if entity:
        kwargs["entity"] = entity
    return wandb.init(**kwargs)
