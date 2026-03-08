"""
Dynamic online dispatcher for Dual-Horizon task assignment.

Implements:
- time-varying priority zeta(task, t)
- cost matrix based on 3D Euclidean distance only
- Hungarian assignment (scipy.optimize.linear_sum_assignment)

Important physics constraint:
- Distance cost MUST be strict 3D Euclidean distance.
- DO NOT add absolute terrain altitude as penalty.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except Exception as e:  # pragma: no cover
    linear_sum_assignment = None  # type: ignore[assignment]

from global_task_pool import GlobalTaskPool, Task


def euclidean_3d(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    ax, ay, az = a
    bx, by, bz = b
    return float(np.sqrt((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2))


@dataclass
class DispatcherConfig:
    # Priority parameters
    zeta_max: float = 100.0
    zeta_base: float = 5.0
    zeta_limit: float = 50.0
    lambda_1: float = 0.05   # decay for life rescue after E
    lambda_2: float = 0.02   # growth for routine after t_gen

    # Objective weights
    alpha: float = 1.0
    beta: float = 1.0

    # Time estimation: c_ui = dist / v_nominal
    v_nominal: float = 1.0   # units per time-step (must align with env)

    # Numerical stability / bounds
    large_cost: float = 1e6


class DynamicDispatcher:
    """
    Online dispatcher that matches available rescue UAVs to tasks.

    Expected UAV interface (minimal):
    - uav._uav_ID : int
    - uav._x_coord, uav._y_coord, uav._z_coord : float
    - optionally uav._assigned_task_id or similar (not required here)
    """

    def __init__(self, config: Optional[DispatcherConfig] = None):
        self.cfg = config or DispatcherConfig()
        self.pool = GlobalTaskPool()

    def calculate_zeta(self, task: Task, t: float) -> float:
        """
        Time-varying priority:
        - life_rescue: exponential decay after E
        - routine_collect: bounded growth since t_gen
        """
        if task.is_life_rescue:
            decay_arg = max(0.0, t - task.E)
            return float(self.cfg.zeta_max * np.exp(-self.cfg.lambda_1 * decay_arg))

        # routine
        dt = max(0.0, t - task.t_gen)
        return float(self.cfg.zeta_base + (self.cfg.zeta_limit - self.cfg.zeta_base) * (1.0 - np.exp(-self.cfg.lambda_2 * dt)))

    def estimate_travel_time(self, uav_pos: Tuple[float, float, float], task_pos: Tuple[float, float, float]) -> float:
        dist = euclidean_3d(uav_pos, task_pos)
        if self.cfg.v_nominal <= 0:
            return self.cfg.large_cost
        return dist / self.cfg.v_nominal

    def build_score_matrix(
        self,
        available_uavs: List,
        tasks: List[Task],
        current_time: float,
    ) -> np.ndarray:
        """
        Build matrix of scores S[u, i] = alpha*zeta_i(t + c_ui) - beta*c_ui

        Hungarian solves MIN cost, so we return a cost matrix:
            cost = -score
        """
        n_u = len(available_uavs)
        n_t = len(tasks)
        cost = np.full((n_u, n_t), self.cfg.large_cost, dtype=np.float64)

        for ui, uav in enumerate(available_uavs):
            uav_pos = (float(uav._x_coord), float(uav._y_coord), float(uav._z_coord))
            for ti, task in enumerate(tasks):
                # If task already expired logically, skip
                if current_time > task.L:
                    continue

                c_ui = self.estimate_travel_time(uav_pos, task.position)
                zeta = self.calculate_zeta(task, current_time + c_ui)
                score = self.cfg.alpha * zeta - self.cfg.beta * c_ui
                cost[ui, ti] = -score

        return cost

    def assign_tasks(
        self,
        available_uavs: List,
        current_time: float,
    ) -> Dict[int, Dict]:
        """
        Run Hungarian assignment and return mapping:
            uav_id -> {"task_id": int, "task_position": (x,y,z), "task_type": str}

        Side effects:
        - marks tasks assigned in GlobalTaskPool
        """
        tasks = self.pool.get_unassigned_tasks()
        if not tasks or not available_uavs:
            return {}

        if linear_sum_assignment is None:
            raise ImportError("scipy is required for Hungarian assignment: scipy.optimize.linear_sum_assignment")

        cost = self.build_score_matrix(available_uavs, tasks, current_time)

        row_ind, col_ind = linear_sum_assignment(cost)

        assignments: Dict[int, Dict] = {}
        for r, c in zip(row_ind, col_ind):
            # Reject dummy / invalid large cost assignments
            if cost[r, c] >= self.cfg.large_cost:
                continue

            uav = available_uavs[int(r)]
            task = tasks[int(c)]

            self.pool.mark_assigned(task.id, int(uav._uav_ID), current_time)

            assignments[int(uav._uav_ID)] = {
                "task_id": task.id,
                "task_position": task.position,
                "task_type": task.task_type,
                "E": task.E,
                "L": task.L,
                "t_gen": task.t_gen,
            }

        return assignments