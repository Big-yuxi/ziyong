"""
Global, event-driven task pool for Dual-Horizon heterogeneous UAV coordination.

Design goals
- Event-driven: tasks are created by discovery events
- Time-aware: tasks have strict windows [E_i, L_i] and generation time t_gen
- Lightweight: pure-Python, no dependency on the rest of the codebase except optional typing
- Physics constraint: NO terrain altitude penalty; distance/time estimates must rely on 3D Euclidean distance only
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Literal
import itertools


TaskType = Literal["life_rescue", "routine_collect"]
TaskStatus = Literal["unassigned", "assigned", "completed", "expired", "cancelled"]


@dataclass
class Task:
    id: int
    position: Tuple[float, float, float]          # (x, y, z)
    task_type: TaskType
    t_gen: float                                 # generation time
    E: float                                     # earliest start
    L: float                                     # latest deadline (hard)
    status: TaskStatus = "unassigned"
    assigned_to: Optional[int] = None            # uav_id
    t_assigned: Optional[float] = None
    t_done: Optional[float] = None
    metadata: Dict = field(default_factory=dict)

    @property
    def is_life_rescue(self) -> bool:
        return self.task_type == "life_rescue"

    @property
    def is_routine(self) -> bool:
        return self.task_type == "routine_collect"


class GlobalTaskPool:
    """
    Global task pool (singleton-like usage pattern).

    Notes
    - This class does NOT assume any particular environment step unit.
      current_time can be iteration index, seconds, or "time slots", as long as consistent.
    - Expiration logic:
        - life_rescue tasks: expire when current_time > L (hard removal)
        - routine_collect tasks: can be kept or expired; here we keep them by default
          (you can enable expiry via config flag if needed)
    """

    _instance: Optional["GlobalTaskPool"] = None
    _id_counter = itertools.count(1)

    def __new__(cls, *args, **kwargs):
        # Soft singleton: repeated construction returns the same instance
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.active_tasks = []  # type: ignore[attr-defined]
            cls._instance.task_index = {}    # type: ignore[attr-defined]
        return cls._instance

    def reset(self) -> None:
        """Clear all tasks."""
        self.active_tasks: List[Task] = []
        self.task_index: Dict[int, Task] = {}

    def trigger_discovery_event(
        self,
        position: Tuple[float, float, float],
        task_type: TaskType,
        current_time: float,
        time_window: Tuple[float, float],
        metadata: Optional[Dict] = None,
    ) -> Task:
        """
        Create a new task and push it into the pool.

        Args:
            position: (x, y, z)
            task_type: "life_rescue" or "routine_collect"
            current_time: current global time (t_gen)
            time_window: (E, L) strict window
            metadata: optional extra info

        Returns:
            the created Task
        """
        E, L = time_window
        task = Task(
            id=next(self._id_counter),
            position=position,
            task_type=task_type,
            t_gen=current_time,
            E=E,
            L=L,
            status="unassigned",
            metadata=metadata or {},
        )
        self.active_tasks.append(task)
        self.task_index[task.id] = task
        return task

    def tick(self, current_time: float, expire_routine: bool = False) -> None:
        """
        Update tasks each global time step:
        - expire overdue life_rescue tasks
        - optionally expire routine tasks
        """
        for task in self.active_tasks:
            if task.status in ("completed", "expired", "cancelled"):
                continue

            if current_time > task.L:
                if task.is_life_rescue or expire_routine:
                    # Hard failure: expired
                    task.status = "expired"
                    task.assigned_to = None

        # (Optional) physically remove expired/completed tasks to keep pool small
        self.active_tasks = [t for t in self.active_tasks if t.status not in ("expired", "completed", "cancelled")]
        self.task_index = {t.id: t for t in self.active_tasks}

    def get_unassigned_tasks(self) -> List[Task]:
        return [t for t in self.active_tasks if t.status == "unassigned"]

    def get_active_tasks(self) -> List[Task]:
        return list(self.active_tasks)

    def mark_assigned(self, task_id: int, uav_id: int, current_time: float) -> None:
        task = self.task_index.get(task_id)
        if task is None:
            return
        task.status = "assigned"
        task.assigned_to = uav_id
        task.t_assigned = current_time

    def mark_completed(self, task_id: int, uav_id: int, current_time: float) -> None:
        task = self.task_index.get(task_id)
        if task is None:
            return
        task.status = "completed"
        task.assigned_to = uav_id
        task.t_done = current_time

    def reinsert_task(self, task_id: int) -> None:
        """
        Release an unfinished task back to pool (unassigned).
        Used by task interruption logic.
        """
        task = self.task_index.get(task_id)
        if task is None:
            return
        if task.status in ("completed", "expired", "cancelled"):
            return
        task.status = "unassigned"
        task.assigned_to = None
        task.t_assigned = None

    def cancel_task(self, task_id: int) -> None:
        task = self.task_index.get(task_id)
        if task is None:
            return
        task.status = "cancelled"
        task.assigned_to = None