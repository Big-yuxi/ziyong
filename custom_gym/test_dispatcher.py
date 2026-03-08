import sys
import scenario_objects

# --- 解决 Pickle 命名空间冲突的“魔法补丁” ---
sys.modules['__main__'].Point = scenario_objects.Point
sys.modules['__main__'].Cell = scenario_objects.Cell
sys.modules['__main__'].Environment = scenario_objects.Environment
sys.modules['__main__'].User = scenario_objects.User
# --------------------------------------------

import numpy as np
from envs.custom_env_dir.custom_uav_env import UAVEnv
from my_utils import SCOUT_MAX_STEP_DISTANCE, RESCUE_MAX_STEP_DISTANCE

def run_allocation_test():
    env = UAVEnv()
    obs = env.reset()
    
    print("=== 任务分配沙盒测试启动 ===")
    print(f"设定无人机数量: {len(env.agents)}")
    print(f"机型分配: {[ag.role for ag in env.agents]}")
    
    # 模拟 100 个物理时间步
    for step_idx in range(101):
        actions = []
        for ag in env.agents:
            # 生成归一化的随机 3D 动作 [-1, 1]
            raw_action = np.random.uniform(-1.0, 1.0, size=(3,))
            vmax = SCOUT_MAX_STEP_DISTANCE if ag.role == "scout" else RESCUE_MAX_STEP_DISTANCE
            # 缩放至物理速度极限
            actual_action = raw_action * vmax
            actions.append(actual_action)
            
        obs, rewards, dones, infos = env.step(actions)
        
        # 监听关键调度节点的输出 (例如每 10 步调度一次)
        if step_idx % env.dispatch_interval == 0:
            print(f"\n[Time Step: {step_idx}] 触发全局任务调度")
            active_tasks = env.task_pool.get_active_tasks()
            print(f"当前池中活跃任务数: {len(active_tasks)}")
            for t in active_tasks:
                print(f"  -> Task {t.id} | 类型: {t.task_type} | 状态: {t.status} | 坐标: {t.position}")
                
            for ag in env.agents:
                if ag.role == "rescue":
                    target = getattr(ag, 'assigned_task_id', None)
                    target_pos = getattr(ag, 'assigned_task_pos', None)
                    print(f"  [Rescue UAV {ag._uav_ID}] 当前分配目标 Task: {target}, 坐标: {target_pos}")

if __name__ == "__main__":
    run_allocation_test()