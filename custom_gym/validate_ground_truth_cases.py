"""
Validate Ground Truth Case Suite JSON files.

This script validates all JSON files under:
  custom_gym/configs/ground_truth_cases/*.json

It checks:
- schema fields: tasks[], each task has id, pos[x,y,z], type, E, L, t_gen (with defaults support if present)
- bounds: x in [LOWER_BOUNDS, CELLS_COLS), y in [LOWER_BOUNDS, CELLS_ROWS)
          z in 2D must be 0.0; in 3D must be within [0, max_uav_height] by default
- time window: E <= L, t_gen <= L, non-negative
- enum: type in {"life_rescue", "routine_collect"}

Notes:
- It imports custom_gym/my_utils.py to use CELLS_COLS, CELLS_ROWS, LOWER_BOUNDS, DIMENSION_2D, MIN_UAV_HEIGHT, etc.
- For 3D max_uav_height, it tries to load obs_cells via Loader (as env does). If that fails, it falls back to MAXIMUM_AREA_HEIGHT.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple


def _repo_root_from_this_file() -> str:
    # This file is expected at custom_gym/validate_ground_truth_cases.py
    return os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))


def _ensure_custom_gym_on_path():
    # Add repo root and custom_gym to sys.path so imports work when run from anywhere
    repo_root = _repo_root_from_this_file()
    custom_gym_dir = os.path.join(repo_root, "custom_gym")
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    if custom_gym_dir not in sys.path:
        sys.path.insert(0, custom_gym_dir)


_ensure_custom_gym_on_path()

# pylint: disable=wrong-import-position
from my_utils import (  # type: ignore
    CELLS_COLS,
    CELLS_ROWS,
    DIMENSION_2D,
    LOWER_BOUNDS,
    MAXIMUM_AREA_HEIGHT,
)
# pylint: enable=wrong-import-position


def _get_max_uav_height() -> float:
    """
    Attempt to compute max_uav_height exactly like the env does:
    max([obs._z_coord for obs in obs_cells]) if 3D else 0

    Falls back to MAXIMUM_AREA_HEIGHT if Loader-based loading fails.
    """
    if DIMENSION_2D:
        return 0.0

    try:
        # Loader lives in custom_gym/envs/custom_env_dir in this repo
        from load_and_save_data import Loader  # type: ignore

        load = Loader()
        load.maps_data()
        obs_cells = load.obs_cells
        if not obs_cells:
            return float(MAXIMUM_AREA_HEIGHT)
        max_h = max(float(obs._z_coord) for obs in obs_cells)
        return float(max_h)
    except Exception:
        return float(MAXIMUM_AREA_HEIGHT)


ALLOWED_TYPES = {"life_rescue", "routine_collect"}


@dataclass
class ValidationIssue:
    file: str
    task_id: int | None
    level: str  # "ERROR" | "WARN"
    message: str


def _as_float(x: Any, ctx: str) -> float:
    try:
        return float(x)
    except Exception as e:
        raise ValueError(f"{ctx} must be a number, got {x!r}") from e


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError("Top-level JSON must be an object/dict")
    return payload


def _validate_case_file(path: str, *, strict: bool = True) -> List[ValidationIssue]:
    issues: List[ValidationIssue] = []

    try:
        payload = _load_json(path)
    except Exception as e:
        return [ValidationIssue(file=path, task_id=None, level="ERROR", message=f"Failed to parse JSON: {e}")]

    defaults = payload.get("defaults", {})
    if defaults is None:
        defaults = {}
    if not isinstance(defaults, dict):
        issues.append(ValidationIssue(path, None, "ERROR", "Field 'defaults' must be an object/dict if present"))
        defaults = {}

    tasks_raw = payload.get("tasks")
    if not isinstance(tasks_raw, list) or len(tasks_raw) == 0:
        issues.append(ValidationIssue(path, None, "ERROR", "Field 'tasks' must be a non-empty list"))
        return issues

    max_uav_height = _get_max_uav_height()

    seen_ids: set[int] = set()

    for idx, t in enumerate(tasks_raw):
        if not isinstance(t, dict):
            issues.append(ValidationIssue(path, None, "ERROR", f"tasks[{idx}] must be an object/dict"))
            continue

        # id
        if "id" not in t:
            issues.append(ValidationIssue(path, None, "ERROR", f"tasks[{idx}] missing required field: id"))
            continue
        try:
            task_id = int(t["id"])
        except Exception:
            issues.append(ValidationIssue(path, None, "ERROR", f"tasks[{idx}].id must be an int"))
            continue
        if task_id in seen_ids:
            issues.append(ValidationIssue(path, task_id, "ERROR", f"Duplicate task id: {task_id}"))
            continue
        seen_ids.add(task_id)

        # pos
        if "pos" not in t:
            issues.append(ValidationIssue(path, task_id, "ERROR", "Missing required field: pos"))
            continue
        pos = t["pos"]
        if (not isinstance(pos, list)) or len(pos) != 3:
            issues.append(ValidationIssue(path, task_id, "ERROR", "pos must be a list of length 3: [x,y,z]"))
            continue
        try:
            x = _as_float(pos[0], f"Task {task_id} pos[0](x)")
            y = _as_float(pos[1], f"Task {task_id} pos[1](y)")
            z = _as_float(pos[2], f"Task {task_id} pos[2](z)")
        except Exception as e:
            issues.append(ValidationIssue(path, task_id, "ERROR", str(e)))
            continue

        # bounds (continuous)
        if x < float(LOWER_BOUNDS) or x >= float(CELLS_COLS):
            issues.append(
                ValidationIssue(
                    path,
                    task_id,
                    "ERROR",
                    f"x out of bounds: {x} not in [{LOWER_BOUNDS}, {CELLS_COLS})",
                )
            )
        if y < float(LOWER_BOUNDS) or y >= float(CELLS_ROWS):
            issues.append(
                ValidationIssue(
                    path,
                    task_id,
                    "ERROR",
                    f"y out of bounds: {y} not in [{LOWER_BOUNDS}, {CELLS_ROWS})",
                )
            )

        if DIMENSION_2D:
            # strict: enforce exactly 0.0 (within tolerance)
            if abs(z - 0.0) > 1e-6:
                issues.append(
                    ValidationIssue(path, task_id, "ERROR", f"z must be 0.0 in DIMENSION_2D=True, got z={z}")
                )
        else:
            if z < 0.0 or z > float(max_uav_height):
                issues.append(
                    ValidationIssue(
                        path,
                        task_id,
                        "ERROR",
                        f"z out of bounds: {z} not in [0, {max_uav_height}]",
                    )
                )

        # type enum
        task_type = t.get("type", defaults.get("type", "routine_collect"))
        if task_type not in ALLOWED_TYPES:
            issues.append(
                ValidationIssue(
                    path,
                    task_id,
                    "ERROR",
                    f"Invalid type '{task_type}'. Allowed: {sorted(list(ALLOWED_TYPES))}",
                )
            )

        # time fields
        try:
            E = _as_float(t.get("E", defaults.get("E", 0.0)), f"Task {task_id} E")
            L = _as_float(t.get("L", defaults.get("L", 200.0)), f"Task {task_id} L")
            t_gen = _as_float(t.get("t_gen", defaults.get("t_gen", 0.0)), f"Task {task_id} t_gen")
        except Exception as e:
            issues.append(ValidationIssue(path, task_id, "ERROR", str(e)))
            continue

        if E < 0.0 or L < 0.0 or t_gen < 0.0:
            issues.append(
                ValidationIssue(path, task_id, "ERROR", f"Time fields must be non-negative: E={E}, L={L}, t_gen={t_gen}")
            )
        if E > L:
            issues.append(ValidationIssue(path, task_id, "ERROR", f"Invalid time window: E={E} > L={L}"))
        if t_gen > L:
            issues.append(ValidationIssue(path, task_id, "ERROR", f"Invalid: t_gen={t_gen} > L={L} (expired before appearing)"))

        # strict mode: recommend E <= t_gen? (not mandatory)
        # Some formulations use E as earliest start, which can be <= t_gen or >= t_gen depending on definition.
        # We'll only warn if it looks suspicious.
        if strict and (E > t_gen):
            issues.append(
                ValidationIssue(
                    path,
                    task_id,
                    "WARN",
                    f"Suspicious: E={E} > t_gen={t_gen}. If E is earliest service time, tasks cannot be serviced immediately after appearing.",
                )
            )

    return issues


def main():
    parser = argparse.ArgumentParser(description="Validate ground truth case JSON files.")
    parser.add_argument(
        "--dir",
        default=os.path.join(os.path.dirname(__file__), "configs", "ground_truth_cases"),
        help="Directory containing case JSON files (default: custom_gym/configs/ground_truth_cases).",
    )
    parser.add_argument("--strict", action="store_true", help="Enable extra warnings (does not change pass/fail).")
    args = parser.parse_args()

    case_dir = os.path.normpath(args.dir)
    pattern = os.path.join(case_dir, "*.json")
    files = sorted(glob.glob(pattern))

    if not files:
        print(f"[ERROR] No case JSON files found under: {case_dir}")
        print(f"Looked for: {pattern}")
        sys.exit(2)

    all_issues: List[ValidationIssue] = []
    for fp in files:
        issues = _validate_case_file(fp, strict=bool(args.strict))
        all_issues.extend(issues)

    errors = [i for i in all_issues if i.level == "ERROR"]
    warns = [i for i in all_issues if i.level == "WARN"]

    # Print report
    print(f"Validated {len(files)} case file(s) under: {case_dir}")
    if warns:
        print(f"\nWarnings ({len(warns)}):")
        for w in warns:
            tid = f"task_id={w.task_id}" if w.task_id is not None else "task_id=?"
            print(f"  [WARN] file={os.path.basename(w.file)} {tid}: {w.message}")

    if errors:
        print(f"\nErrors ({len(errors)}):")
        for e in errors:
            tid = f"task_id={e.task_id}" if e.task_id is not None else "task_id=?"
            print(f"  [ERROR] file={os.path.basename(e.file)} {tid}: {e.message}")
        sys.exit(1)

    print("\nOK: All ground truth cases passed validation.")
    sys.exit(0)


if __name__ == "__main__":
    main()