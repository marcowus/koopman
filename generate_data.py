import numpy as np
from scipy.io import savemat
import os
import sys

# Add current directory to path
sys.path.append(os.getcwd())

# Mock Environment for fallback
class MockUR5Env:
    def __init__(self, render=False):
        self.state = np.zeros(19)
        self.dt = 0.01
        self.torque_limits = np.ones(6) * 150.0
        self.reset()
        print("Initialized MockUR5Env (Linear System)")

    def reset(self):
        # 19-dim state: 3 pos, 4 quat, 6 joint_ang, 6 joint_vel
        self.state = np.zeros(19)
        # Random initial joint angles
        self.state[7:13] = np.random.uniform(-1, 1, 6)
        # Random initial velocities
        self.state[13:19] = np.random.uniform(-0.1, 0.1, 6)
        # Fake EE pos (just use first 3 joints)
        self.state[:3] = self.state[7:10]
        return self.get_state()

    def step(self, action, mode='torque'):
        # Simple double integrator dynamics: q_dd = u
        q = self.state[7:13]
        dq = self.state[13:19]
        u = np.clip(action, -self.torque_limits, self.torque_limits)

        # Dynamics
        ddq = u # assume mass matrix is identity

        new_dq = dq + ddq * self.dt
        new_q = q + new_dq * self.dt

        # Update state
        self.state[7:13] = new_q
        self.state[13:19] = new_dq
        # Fake EE pos update
        self.state[:3] = new_q[:3]

        return self.get_state()

    def get_state(self):
        return self.state.copy()

    def get_inverse_dynamics(self, q, dq, ddq):
        return ddq # Since we assumed Mass Matrix = Identity

# Try importing real env
try:
    from UR5_env import UR5Env
except ImportError:
    print("Could not import UR5Env. Using MockUR5Env.")
    UR5Env = MockUR5Env

def generate_trajectories(num_traj=10, steps=1000):
    print("Initializing environment...")
    try:
        env = UR5Env(render=False)
    except Exception as e:
        print(f"Failed to init UR5Env: {e}. Switching to MockUR5Env.")
        env = MockUR5Env(render=False)

    save_dir = "Data/Data_simulation/Trajectory_Data"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    print(f"Generating {num_traj} trajectories...")
    for i in range(num_traj):
        state = env.reset()
        # state is 19-dim: [ee_pos(3), ee_quat(4), jnt_ang(6), jnt_vel(6)]

        controls = []
        states_koopman = []

        # Initial state processing for Koopman (15-dim: ee_pos(3) + jnt_ang(6) + jnt_vel(6))
        # state[0:3] + state[7:19]
        s_k = np.concatenate([state[:3], state[7:]])
        states_koopman.append(s_k)

        for t in range(steps):
            # Control: Sine wave + noise
            u = np.sin(t * 0.05 + np.arange(6)) * 10.0 + np.random.normal(0, 1.0, 6)
            u = np.clip(u, -env.torque_limits, env.torque_limits)

            # Step
            try:
                next_state = env.step(u, mode='torque')
            except Exception as e:
                 print(f"Step failed: {e}")
                 break

            if isinstance(next_state, tuple):
                next_state = next_state[0]

            controls.append(u)
            s_k_next = np.concatenate([next_state[:3], next_state[7:]])
            states_koopman.append(s_k_next)

            state = next_state

        controls = np.array(controls)
        states_koopman = np.array(states_koopman)

        # Save as .mat
        data = {
            'controls_u': controls,
            'states_KoopmanU': states_koopman
        }

        fname = os.path.join(save_dir, f"traj_{i}_SimData.mat")
        savemat(fname, data)
        print(f"Saved {fname}, shape u={controls.shape}, x={states_koopman.shape}")

if __name__ == "__main__":
    generate_trajectories()
