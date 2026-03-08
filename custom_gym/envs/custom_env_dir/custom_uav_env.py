# MULTI_UAV GYM ENVIRONMENT (Dual-Horizon heterogeneous + reproducible ground truth discovery)
import json
import os
import gym
import numpy as np
from numpy import linalg as LA
from gym import spaces

from my_utils import *
from load_and_save_data import Loader
import agent
import plotting

# NOTE: ensure these two modules exist in your repo (paths may differ in your local changes)
from global_task_pool import GlobalTaskPool
from dynamic_dispatcher import DynamicDispatcher, DispatcherConfig, euclidean_3d

# IMPORTANT: removed top-level Loader().maps_data() and maps_status().
# Map loading is performed inside UAVEnv.__init__ to avoid import-time I/O.

class UAVEnv(gym.Env):
    """
    Dual-Horizon minimal runnable environment:
    - continuous actions (spaces.Box): 3D velocity/displacement vector
    - observation vector: self state + task guidance (dx,dy,dz) + local voxel grid (5^3)
    - reproducible "ground truth" disaster points (hidden), activated by scout's sensor overlap
    - online dispatch every dispatch_interval=10 by Hungarian matching
    - strict 3D Euclidean distance only (NO absolute terrain altitude penalty)
    """

    def __init__(self):
        super().__init__()

        # --------------------
        # Load map data here (DELAYED initialization, not at import time)
        # --------------------
        loader = Loader()
        loader.maps_data()      # may raise FileNotFoundError with clear message if files missing
        # loader.maps_status()    # if maps_status is needed
        # instantiate plotting here
        self.plot = plotting.Plot()

        # --------------------
        # World data (kept from original)
        # --------------------
        self.points_matrix = loader._points_matrix
        self.cells_matrix = loader.cells_matrix
        self.obs_cells = loader.obs_cells
        self.cs_cells = loader.cs_cells
        self.eNB_cells = loader.enb_cells
        self.points_status_matrix =None #loader.points_status_matrix
        self.cells_status_matrix =None #loader.cells_status_matrix

        self.max_uav_height = max([obs._z_coord for obs in self.obs_cells]) if DIMENSION_2D == False else 0

        # --------------------
        # Heterogeneous UAV kinematics (from my_utils constants)
        # --------------------
        self.scout_vmax = float(SCOUT_MAX_STEP_DISTANCE)
        self.rescue_vmax = float(RESCUE_MAX_STEP_DISTANCE)

        # action space: we define per-agent clipping in Agent.move_continuous, but gym space must be fixed.
        # Choose the *largest* vmax to avoid invalid actions for scouts.
        vmax = max(self.scout_vmax, self.rescue_vmax)
        self.action_space = spaces.Box(
            low=np.array([-vmax, -vmax, -vmax], dtype=np.float32),
            high=np.array([vmax, vmax, vmax], dtype=np.float32),
            shape=(3,),
            dtype=np.float32,
        )

        # --------------------
        # Dual-Horizon task system specs
        # --------------------
        self.dispatch_interval = 10

        self.eps_arrive = 1.0
        self.deadlock_K = 50
        self.deadlock_delta = 0.1
        self.R_interrupt = -0.2
        self.R_step = -0.001
        self.R_crash = -10.0

        # Scout discovery sensor
        self.R_sensor = 1000  # you can move it to my_utils if desired2.5

        # local voxel grid
        self.local_grid_size = 5
        assert self.local_grid_size % 2 == 1, "local_grid_size must be odd"

        # observation: [x,y,z,battery_norm,role_id,dx,dy,dz] + local_grid_flat(125)
        self.obs_dim = 8 + (self.local_grid_size ** 3)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32)

        # --------------------
        # Agents init (roles)
        # --------------------
        # NOTE: setting_agents_pos expects cs_cells to be fully available; we've already loaded it above.
        self.initial_uavs_pos = agent.Agent.setting_agents_pos(self.cs_cells) if UNLIMITED_BATTERY == False else UAVS_POS

        # default: first is scout, rest rescue (you can replace with an explicit roles list)
        roles = ["scout"] + ["rescue"] * max(0, N_UAVS - 1)
        self.roles = roles

        self.agents = self._initialize_agents_with_roles(self.initial_uavs_pos, self.roles)

        # --------------------
        # Task pool + dispatcher
        # --------------------
        self.task_pool = GlobalTaskPool()

        cfg = DispatcherConfig()
        # NOTE: v_nominal is heterogeneous; we will set it per assignment computation in dispatcher wrapper call.
        # We still keep a default here.
        cfg.v_nominal = float(self.rescue_vmax)
        self.dispatcher = DynamicDispatcher(cfg)

        # --------------------
        # Ground truth disaster points (hidden)
        # --------------------
        self.gt_seed = 12345  # fixed seed for reproducibility (can be moved to config)
        self.gt_tasks = []          # list of dicts: {"id", "pos", "type", "E", "L", "t_gen"}
        self.gt_discovered = set()  # discovered ids

        # time
        self.current_time = 0

        # rendering paths
        self.agents_paths = [[self._agent_pos(self.agents[u])] for u in range(N_UAVS)]
        self.last_render = 0
        self.instant_to_render = 0

    def _initialize_agents_with_roles(self, agents_pos, roles):
        agents_list = []
        for idx, pos in enumerate(agents_pos):
            role = roles[idx] if idx < len(roles) else "rescue"
            vmax = self.scout_vmax if role == "scout" else self.rescue_vmax

            a = agent.Agent(
                (float(pos[0]), float(pos[1]), float(pos[2])),
                1, 0, 1,
                UAV_BANDWIDTH,
                FULL_BATTERY_LEVEL,
                ACTUAL_UAV_FOOTPRINT,
                self.max_uav_height,
                action_set=None,
                TR=False, EC=False, DG=False, d_ag_cc=2,
                role=role,
                max_step_distance=vmax,
            )
            a._uav_ID = idx
            # Ensure new task fields exist even if your Agent patch differs
            if not hasattr(a, "assigned_task_id"):
                a.assigned_task_id = None
            if not hasattr(a, "assigned_task_pos"):
                a.assigned_task_pos = None
            if not hasattr(a, "_last_goal_dist"):
                a._last_goal_dist = None
            if not hasattr(a, "_no_progress_steps"):
                a._no_progress_steps = 0

            agents_list.append(a)
        return agents_list

    # ----------------------------
    # Ground truth generation/load
    # ----------------------------
    def _generate_ground_truth_tasks(self):
            """
            C1 (strong reproducibility): load ground truth tasks from a fixed JSON file.

            Returns:
                tasks: list[dict] with keys: id, pos(tuple[3]), type, E, L, t_gen
            Raises:
                ValueError on any invalid field / out-of-bounds coordinate / invalid time window.
            """
            import os
            import json
            from my_utils import GROUND_TRUTH_CASE_NAME

            case_name = str(GROUND_TRUTH_CASE_NAME).strip()
            if not case_name:
                raise ValueError("GROUND_TRUTH_CASE_NAME is empty. Please set it in custom_gym/my_utils.py")

            # 动态拼接路径：configs/ground_truth_cases/{case_name}.json
            json_path = os.path.normpath(
                os.path.join(
                    os.path.dirname(__file__), 
                    "..", "..", 
                    "configs", 
                    "ground_truth_cases", 
                    f"{case_name}.json"
                )
            )

            if not os.path.exists(json_path):
                raise FileNotFoundError(
                    f"Ground truth JSON not found: {json_path}. "
                    f"Please check your custom_gym/configs/ground_truth_cases/ directory "
                    f"or update GROUND_TRUTH_CASE_NAME in my_utils.py"
                )

            with open(json_path, "r", encoding="utf-8") as f:
                payload = json.load(f)

            defaults = payload.get("defaults", {}) if isinstance(payload, dict) else {}
            tasks_raw = payload.get("tasks", None) if isinstance(payload, dict) else None
            if tasks_raw is None or not isinstance(tasks_raw, list) or len(tasks_raw) == 0:
                raise ValueError("ground_truth_tasks JSON must contain a non-empty list field: tasks")

            allowed_types = {"life_rescue", "routine_collect"}

            seen_ids = set()
            tasks = []

            for idx, t in enumerate(tasks_raw):
                if not isinstance(t, dict):
                    raise ValueError(f"tasks[{idx}] must be an object/dict")

                # --- id ---
                if "id" not in t:
                    raise ValueError(f"tasks[{idx}] missing required field: id")
                task_id = int(t["id"])
                if task_id in seen_ids:
                    raise ValueError(f"Duplicate task id found: {task_id}")
                seen_ids.add(task_id)

                # --- pos ---
                if "pos" not in t:
                    raise ValueError(f"tasks[{idx}] missing required field: pos")
                pos = t["pos"]
                if (not isinstance(pos, list)) or len(pos) != 3:
                    raise ValueError(f"tasks[{idx}].pos must be a list of length 3: [x,y,z]")
                x, y, z = float(pos[0]), float(pos[1]), float(pos[2])

                # Bounds check (continuous coordinate frame)
                # Use [LOWER_BOUNDS, CELLS_COLS) and [LOWER_BOUNDS, CELLS_ROWS)
                if x < float(LOWER_BOUNDS) or x >= float(CELLS_COLS):
                    raise ValueError(f"Task {task_id} x out of bounds: {x}, expected [{LOWER_BOUNDS}, {CELLS_COLS})")
                if y < float(LOWER_BOUNDS) or y >= float(CELLS_ROWS):
                    raise ValueError(f"Task {task_id} y out of bounds: {y}, expected [{LOWER_BOUNDS}, {CELLS_ROWS})")

                if DIMENSION_2D:
                    # Force z=0 for strict 2D reproducibility
                    if abs(z - 0.0) > 1e-6:
                        raise ValueError(f"Task {task_id} z must be 0.0 in DIMENSION_2D=True, got z={z}")
                    z = 0.0
                else:
                    if z < 0.0 or z > float(self.max_uav_height):
                        raise ValueError(
                            f"Task {task_id} z out of bounds: {z}, expected [0, {self.max_uav_height}]"
                        )

                # --- type ---
                task_type = t.get("type", defaults.get("type", "routine_collect"))
                if task_type not in allowed_types:
                    raise ValueError(
                        f"Task {task_id} invalid type '{task_type}'. Allowed: {sorted(list(allowed_types))}"
                    )

                # --- times ---
                E = float(t.get("E", defaults.get("E", 0.0)))
                L = float(t.get("L", defaults.get("L", 200.0)))
                t_gen = float(t.get("t_gen", defaults.get("t_gen", 0.0)))

                if E < 0.0 or L < 0.0 or t_gen < 0.0:
                    raise ValueError(f"Task {task_id} time fields must be non-negative: E={E}, L={L}, t_gen={t_gen}")
                if E > L:
                    raise ValueError(f"Task {task_id} invalid time window: E={E} > L={L}")
                if t_gen > L:
                    raise ValueError(f"Task {task_id} invalid: t_gen={t_gen} > L={L} (task would be expired before appearing)")

                tasks.append(
                    {
                        "id": task_id,
                        "pos": (x, y, z),
                        "type": task_type,
                        "t_gen": t_gen,
                        "E": E,
                        "L": L,
                    }
                )

            return tasks

    # --------------------
    # Observation functions
    # --------------------
    def _role_id(self, role):
        return 0.0 if role == "scout" else 1.0

    def _agent_pos(self, ag):
        return (float(ag._x_coord), float(ag._y_coord)) if DIMENSION_2D else (float(ag._x_coord), float(ag._y_coord), float(ag._z_coord))

    def _task_guidance(self, ag):
        if getattr(ag, "assigned_task_pos", None) is None:
            return np.zeros(3, dtype=np.float32)
        tx, ty, tz = ag.assigned_task_pos
        return np.array([tx - float(ag._x_coord), ty - float(ag._y_coord), tz - float(ag._z_coord)], dtype=np.float32)

    def _local_voxel_grid_5(self, ag):
        """
        5x5x5 occupancy grid centered at UAV's (floor) cell.
        1 = obstacle/out-of-bounds, 0 = free.
        No terrain altitude penalty; only occupancy/collision semantics.
        """
        s = self.local_grid_size
        r = s // 2

        grid = np.zeros((s, s, s), dtype=np.float32)

        cx = int(np.floor(float(ag._x_coord)))
        cy = int(np.floor(float(ag._y_coord)))
        cz = int(np.floor(float(ag._z_coord))) if not DIMENSION_2D else 0

        for dz in range(-r, r + 1):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    x = cx + dx
                    y = cy + dy
                    z = cz + dz

                    gx = dx + r
                    gy = dy + r
                    gz = dz + r

                    # bounds
                    if x < 0 or y < 0 or x >= CELLS_COLS or y >= CELLS_ROWS:
                        grid[gz, gy, gx] = 1.0
                        continue
                    if (not DIMENSION_2D) and (z < 0 or z > self.max_uav_height):
                        grid[gz, gy, gx] = 1.0
                        continue

                    cell = self.cells_matrix[y][x]

                    # If the cell is marked obstacle in 2D
                    if cell == OBS_IN:
                        grid[gz, gy, gx] = 1.0
                        continue

                    # In 3D, treat cell as blocked at/under its height (if cell has _z_coord)
                    if not DIMENSION_2D:
                        try:
                            if hasattr(cell, "_z_coord") and float(cell._z_coord) >= float(z):
                                grid[gz, gy, gx] = 1.0
                        except Exception:
                            # if uncertain, mark as blocked for safety
                            grid[gz, gy, gx] = 1.0

        return grid

    def _get_obs(self, ag):
        battery_norm = float(ag._battery_level) / float(FULL_BATTERY_LEVEL) if FULL_BATTERY_LEVEL else 0.0
        role = getattr(ag, "role", "rescue")
        task_flag = 1.0 if getattr(ag, "assigned_task_id", None) is not None else 0.0
        base = np.array(
            [
                float(ag._x_coord),
                float(ag._y_coord),
                float(ag._z_coord),
                battery_norm,
                self._role_id(role),
                task_flag,
            ],
            dtype=np.float32,
        )
        guidance = self._task_guidance(ag)  # dx,dy,dz
        vox = self._local_voxel_grid_5(ag).reshape(-1)
        obs = np.concatenate([base, guidance, vox], axis=0).astype(np.float32)

        if obs.shape[0] != self.obs_dim:
            # hard guard for reproducibility
            if obs.shape[0] < self.obs_dim:
                obs = np.concatenate([obs, np.zeros(self.obs_dim - obs.shape[0], dtype=np.float32)], axis=0)
            else:
                obs = obs[: self.obs_dim]

        return obs

    # --------------------
    # Scout discovery logic
    # --------------------
    def _scout_discovery_tick(self):
        """
        For each scout UAV:
        - only tasks with current_time >= t_gen can be discovered (no "foreknowledge")
        - check strict 3D Euclidean distance to undiscovered ground-truth tasks
        - if within R_sensor, activate: push into GlobalTaskPool via trigger_discovery_event(...)
        """
        cur_t = float(self.current_time)

        for ag in self.agents:
            if getattr(ag, "role", "rescue") != "scout":
                continue

            a_pos = (float(ag._x_coord), float(ag._y_coord), float(ag._z_coord))

            for gt in self.gt_tasks:
                gt_id = int(gt["id"])
                if gt_id in self.gt_discovered:
                    continue

                # --- strict t_gen gating: cannot discover tasks before they "exist" ---
                t_gen = float(gt.get("t_gen", 0.0))
                if cur_t < t_gen:
                    continue

                d = euclidean_3d(a_pos, gt["pos"])
                if d <= float(self.R_sensor):
                    # discovered -> inject into task pool
                    self.gt_discovered.add(gt_id)
                    self.task_pool.trigger_discovery_event(
                        position=gt["pos"],
                        task_type=gt["type"],
                        current_time=cur_t,
                        time_window=(float(gt["E"]), float(gt["L"])),
                        metadata={"gt_id": gt_id, "discovered_by_uav": int(ag._uav_ID)},
                    )

    # --------------------
    # Dispatch logic (heterogeneous v_nominal)
    # --------------------
    def _available_rescue_uavs(self):
        avail = []
        for ag in self.agents:
            if getattr(ag, "role", "rescue") != "rescue":
                continue
            if getattr(ag, "_crashed", False):
                continue
            if getattr(ag, "assigned_task_id", None) is None:
                avail.append(ag)
        return avail

    def _maybe_dispatch(self):
        if self.current_time % self.dispatch_interval != 0:
            return

        avail = self._available_rescue_uavs()
        if not avail:
            return

        # Ensure dispatcher uses rescue physical speed upper bound for macro travel time
        self.dispatcher.cfg.v_nominal = float(self.rescue_vmax)

        assignments = self.dispatcher.assign_tasks(avail, float(self.current_time))
        for ag in self.agents:
            if ag._uav_ID in assignments:
                a = assignments[ag._uav_ID]
                ag.assigned_task_id = a["task_id"]
                ag.assigned_task_pos = a["task_position"]
                ag._last_goal_dist = None
                ag._no_progress_steps = 0

    # --------------------
    # Completion / interruption
    # --------------------
    def _check_arrival_and_complete(self, ag):
        if getattr(ag, "assigned_task_id", None) is None or getattr(ag, "assigned_task_pos", None) is None:
            return False, 0.0

        d = euclidean_3d((float(ag._x_coord), float(ag._y_coord), float(ag._z_coord)), ag.assigned_task_pos)
        if d <= float(self.eps_arrive):
            tid = int(ag.assigned_task_id)
            self.task_pool.mark_completed(tid, int(ag._uav_ID), float(self.current_time))

            # reward tied to time-varying priority zeta at arrival
            task = self.task_pool.task_index.get(tid)
            bonus = float(self.dispatcher.calculate_zeta(task, float(self.current_time))) if task is not None else 1.0

            ag.assigned_task_id = None
            ag.assigned_task_pos = None
            ag._last_goal_dist = None
            ag._no_progress_steps = 0
            return True, bonus

        return False, 0.0

    def _check_deadlock_interrupt(self, ag):
        if getattr(ag, "assigned_task_id", None) is None or getattr(ag, "assigned_task_pos", None) is None:
            return False

        d = euclidean_3d((float(ag._x_coord), float(ag._y_coord), float(ag._z_coord)), ag.assigned_task_pos)

        if ag._last_goal_dist is None:
            ag._last_goal_dist = float(d)
            ag._no_progress_steps = 0
            return False

        progress = float(ag._last_goal_dist - d)
        if progress < float(self.deadlock_delta):
            ag._no_progress_steps += 1
        else:
            ag._no_progress_steps = 0

        ag._last_goal_dist = float(d)

        if ag._no_progress_steps >= int(self.deadlock_K):
            self.task_pool.reinsert_task(int(ag.assigned_task_id))
            ag.assigned_task_id = None
            ag.assigned_task_pos = None
            ag._last_goal_dist = None
            ag._no_progress_steps = 0
            return True

        return False

    # --------------------
    # Gym API
    # --------------------
    def reset(self):
        self.current_time = 0

        # avoid episode contamination
        self.task_pool.reset()

        # reset GT tasks (reproducible)
        self.gt_tasks = self._generate_ground_truth_tasks()
        self.gt_discovered = set()

        # reset agents
        self.agents = self._initialize_agents_with_roles(self.initial_uavs_pos, self.roles)

        # reset rendering paths
        self.agents_paths = [[self._agent_pos(self.agents[u])] for u in range(N_UAVS)]
        self.last_render = 0
        self.instant_to_render = 0

        # initial discovery tick (in case scout starts inside sensor radius)
        self._scout_discovery_tick()
        self._maybe_dispatch()

        obs = [self._get_obs(self.agents[u]) for u in range(N_UAVS)]
        return obs

    def step(self, actions):
        """
        Multi-agent step:
        - actions: list of np.array shape (3,) per UAV
        - returns obs_list, rewards_list, dones_list, infos_list
        """
        self.current_time += 1

        # pool time evolution
        self.task_pool.tick(float(self.current_time))

        # move agents
        obs = [None for _ in range(N_UAVS)]
        rewards = [0.0 for _ in range(N_UAVS)]
        dones = [False for _ in range(N_UAVS)]
        infos = ["" for _ in range(N_UAVS)]

        for uav_id in range(N_UAVS):
            ag = self.agents[uav_id]
            act = np.asarray(actions[uav_id], dtype=np.float32)

            # continuous motion
            try:
                ag.move_continuous(act, self.cells_matrix)
            except Exception as e:
                infos[uav_id] = f"move_error:{e}"

            # track path
            self.agents_paths[ag._uav_ID].append(self._agent_pos(ag))

        # scout discovery (after motion)
        self._scout_discovery_tick()

        # dispatch every interval
        self._maybe_dispatch()

        # per-agent rewards, completion, interruption, terminal
        for uav_id in range(N_UAVS):
            ag = self.agents[uav_id]

            # deadlock interruption only for rescue on assigned tasks
            if getattr(ag, "role", "rescue") == "rescue":
                if self._check_deadlock_interrupt(ag):
                    rewards[uav_id] += float(self.R_interrupt)
                    infos[uav_id] = "Interrupted(deadlock)"

            # arrival completion
            arrived, bonus = self._check_arrival_and_complete(ag)
            if arrived:
                rewards[uav_id] += float(bonus)
                infos[uav_id] = "TaskCompleted"

            # shaping
            rewards[uav_id] += float(self.R_step)

            # terminal state (legacy battery crash)
            done, info_term = self.is_terminal_state(ag)
            if done and info_term == "IS CRASHED":
                rewards[uav_id] += float(self.R_crash)
            dones[uav_id] = bool(done)

            # obs
            obs[uav_id] = self._get_obs(ag)

        return obs, rewards, dones, infos

    # --------------------
    # Legacy helpers (kept minimal)
    # --------------------
    def is_terminal_state(self, ag):
        if (UNLIMITED_BATTERY == False):
            if ((ag._battery_level <= 0) and (not ag.check_if_on_CS())):
                ag._battery_level = 0
                ag._crashed = True
                return True, "IS CRASHED"
            elif (ag._charging == True):
                ag._crashed = False
                return True, "IS CHARGING"
            else:
                ag._crashed = False
                return False, "IS WORKING"
        else:
            return False, "IS WORKING"

    def render(self, where_to_save=None, episode=None, how_often_render=None):
            self.instant_to_render += 1
            if ((self.instant_to_render == how_often_render) or (how_often_render is None)):
                self.plot.plt_map_views(
                    obs_cells=self.obs_cells,
                    cs_cells=self.cs_cells,
                    enb_cells=self.eNB_cells,
                    points_status_matrix=self.points_status_matrix,
                    cells_status_matrix=self.cells_status_matrix,
                    users=[],
                    centroids=[],
                    clusters_radiuses=[],
                    area_height=AREA_HEIGHT,
                    area_width=AREA_WIDTH,
                    N_cells_row=CELLS_ROWS,
                    N_cells_col=CELLS_COLS,
                    agents_paths=self.agents_paths,
                    path_animation=True,
                    where_to_save=where_to_save,
                    episode=episode,
                    last_render=self.last_render,
                )
                self.instant_to_render = 0

            self.last_render = 0
            self.agents_paths = [[] for _ in range(N_UAVS)]