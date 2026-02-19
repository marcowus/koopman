
import os
import numpy as np
import sys

# Try imports
try:
    import pybullet as pb
    import pybullet_data
    PYBULLET_AVAILABLE = True
except ImportError:
    PYBULLET_AVAILABLE = False


class MockUR5Env:
    def __init__(self, render=False, ts=0.002):
        self.state = np.zeros(19)
        self.dt = ts
        self.torque_limits = np.ones(6) * 150.0
        self.revolute_joint_ids = [0,1,2,3,4,5]
        self.ee_id = 5
        self.robot = None # Mock
        self.reset()
        print("Initialized MockUR5Env (Linear System)")

    def reset(self):
        self.state = np.zeros(19)
        self.state[7:13] = np.random.uniform(-1, 1, 6)
        self.state[13:19] = np.random.uniform(-0.1, 0.1, 6)
        self.state[:3] = self.state[7:10] # Fake EE
        return self.get_state()

    def reset_state(self, joint):
        self.state[7:13] = joint
        self.state[13:19] = 0
        return self.get_state()

    def step(self, action, mode='torque'):
        q = self.state[7:13]
        dq = self.state[13:19]
        u = np.clip(action, -self.torque_limits, self.torque_limits)
        ddq = u
        new_dq = dq + ddq * self.dt
        new_q = q + new_dq * self.dt
        self.state[7:13] = new_q
        self.state[13:19] = new_dq
        self.state[:3] = new_q[:3]
        return self.get_state()

    def get_state(self):
        return self.state.copy()

    def get_inverse_dynamics(self, q, dq, ddq):
        return ddq

    def get_ik(self, position, orientation=None):
        # Fake IK: just return first 6 dims of pos padded or truncated
        res = np.zeros(6)
        if len(position) >= 6:
            res = position[:6]
        else:
            res[:len(position)] = position
        return res


class RealUR5Env(object):

    def __init__(self, render=True, ts=0.002):

        self.frame_skip = 1 # Sync with NMPC dt=0.002 (500Hz)
        if render:
            self.client = pb.connect(pb.GUI)
        else:
            self.client = pb.connect(pb.DIRECT)
        pb.setTimeStep(ts)
        pb.setAdditionalSearchPath(pybullet_data.getDataPath())
        planeID = pb.loadURDF('plane.urdf')
        
        # Parameterized URDF path relative to this file
        base_dir = os.path.dirname(os.path.abspath(__file__))
        # Path: UR5/Torque_Control/Koopman_Learning/../../UR5_description/urdf/ur5.urdf
        urdf_path = os.path.join(base_dir, "..", "..", "UR5_description", "urdf", "ur5.urdf")
        urdf_path = os.path.normpath(urdf_path)
        
        if not os.path.exists(urdf_path):
             raise FileNotFoundError(f'URDF file not found at {urdf_path}.')
        self.robot = pb.loadURDF(urdf_path, [0., 0., 0.], useFixedBase=1, flags=pb.URDF_USE_INERTIA_FROM_FILE)
        pb.setGravity(0, 0, -9.81)

        # --- [수정 구간 1: 실제 가동 관절 인덱스 추출] ---
        self.revolute_joint_ids = []
        for i in range(pb.getNumJoints(self.robot)):
            joint_info = pb.getJointInfo(self.robot, i)
            # 관절 타입이 JOINT_REVOLUTE(0)인 것만 리스트에 추가
            if joint_info[2] == pb.JOINT_REVOLUTE:
                self.revolute_joint_ids.append(i)
        
        # [복구] 기존 코드 호환성을 위한 Alias 추가
        self.joints = self.revolute_joint_ids

        # Update dynamics: Lower damping and friction for better LQR torque control
        for jnt_id in self.revolute_joint_ids:
            pb.changeDynamics(
                self.robot,
                jnt_id,
                jointDamping=0.1,
                lateralFriction=0.1,
                spinningFriction=0.1,
                rollingFriction=0.1
            )
        
        # [DEBUG] Print all joints to find EE
        print("Model Joint Info:")
        ee_found = False
        for i in range(pb.getNumJoints(self.robot)):
            info = pb.getJointInfo(self.robot, i)
            j_name = info[1].decode()
            print(f"ID: {i}, Name: {j_name}, Type: {info[2]}")
            
            # Find End-Effector Link (ee_link or tool0)
            if j_name in ["ee_link", "tool0", "wrist_3_link-tool0_fixed_joint"]:
                self.ee_id = i
                ee_found = True
                print(f"!!! Found End-Effector: {j_name} (ID: {self.ee_id}) !!!")
                
        # Disable Velocity Control motors PERMANENTLY by setting force=0
        # This allows pure torque control without fighting the velocity servo.
        pb.setJointMotorControlArray(
            self.robot,
            self.revolute_joint_ids,
            pb.VELOCITY_CONTROL,
            forces=[0.0] * len(self.revolute_joint_ids)
        )
        
        # UR5는 6자유도이므로 revolute_joint_ids는 [1, 2, 3, 4, 5, 6] 형태가 될 가능성이 높습니다.
        # ---------------------------------------------

        self.reset_joint_state = [0.0, -1.57, 1.57, -1.57, -1.57,0.0]
        
        if not ee_found:
            # Fallback to last revolute joint if explicit EE link not found
            self.ee_id = self.revolute_joint_ids[-1] 
            print(f"WARNING: Specific EE link not found. Using last revolute joint ID: {self.ee_id}")
        
        # self.ee_id = 5
        self.sat_val = 0.3
        self.reset()
        self.joint_low = np.array([-6.2831, -6.2831, -3.1415, -6.2831, -6.2831, -6.2831])
        self.joint_high = np.array([6.2831, 6.2831, 3.1415, 6.2831, 6.2831, 6.2831])
        # Standard UR5 torque limits (approximate)
        self.torque_limits = np.array([150., 150., 150., 28., 28., 28.])
        self.Nstates = 15
        self.udim = 6
        self.dt = self.frame_skip * ts
        if render:  # GUI 모드일 때만 실행
            try:  # 이미 연결 종료된 경우 오류 방지
                pb.stepSimulation(self.client)
            except pb.error:
                pass 
                
    def step(self, action, mode='velocity'):
        if mode == 'velocity':
            a = np.clip(action, -self.sat_val, self.sat_val)
            pb.setJointMotorControlArray(
                self.robot,
                self.revolute_joint_ids,
                pb.VELOCITY_CONTROL, targetVelocities=a,
                forces=[150.0]*len(self.revolute_joint_ids)) # Re-enable force for velocity mode
        elif mode == 'torque':
            # Note: Velocity control motors were disabled in init/reset.
            # If switching modes dynamically, we might need to be careful.
            # But here assuming mostly one mode per run or consistent switching.
            
            # Apply torques
            pb.setJointMotorControlArray(
                self.robot,
                self.revolute_joint_ids,
                pb.TORQUE_CONTROL, forces=action)

        for _ in range(self.frame_skip):
            pb.stepSimulation()

        return self.get_state()

    def get_ik(self, position, orientation=None):
        if orientation is None:
            jnts = pb.calculateInverseKinematics(self.robot, self.ee_id, position)[:6]
        else:
            jnts = pb.calculateInverseKinematics(self.robot, self.ee_id, position, orientation)[:6]
        return jnts

    def get_state(self):
        jnt_st = pb.getJointStates(self.robot, self.revolute_joint_ids)
        ## 1,2,3 position
        ## 4,5,6 are the link frame pose, orientation in quat and ve
        ee_state = pb.getLinkState(self.robot, self.ee_id)[-2:]  ### Why local and not the Cartesian ones? Ask Ian
        jnt_ang = []
        jnt_vel = []
        for jnt in jnt_st:
            jnt_ang.append(jnt[0])
            jnt_vel.append(jnt[1])
        # print(ee_state[0],ee_state[1],jnt_ang,jnt_vel)
        self.state = np.concatenate([ee_state[0], ee_state[1], jnt_ang,
                                     jnt_vel])  # ee_state[0] are [x,y,z] of EE, ee_state[1] are quaternions: x,y,z,w of EE
        return self.state.copy()

    def reset(self):
        for i, jnt_idx in enumerate(self.revolute_joint_ids):
            pb.resetJointState(self.robot, jnt_idx, self.reset_joint_state[i])
        return self.get_state()

    def reset_state(self, joint):
        for i, jnt_idx in enumerate(self.revolute_joint_ids):
            pb.resetJointState(self.robot, jnt_idx, joint[i])
        return self.get_state()

    def get_inverse_dynamics(self, q, dq, ddq):
        # PyBullet calculateInverseDynamics expects inputs for Movable Joints (DoF) only
        # The UR5 has 6 movable joints and 1 fixed joint (Total 7). Input must be size 6.
        
        # Ensure inputs are flat lists of floats
        q_list = [float(x) for x in q]
        dq_list = [float(x) for x in dq]
        ddq_list = [float(x) for x in ddq]

        # Check for NaNs or Infs
        if np.any(np.isnan(q_list)) or np.any(np.isinf(q_list)) or \
           np.any(np.isnan(dq_list)) or np.any(np.isinf(dq_list)) or \
           np.any(np.isnan(ddq_list)) or np.any(np.isinf(ddq_list)):
            print("CRITICAL WARNING: NaN or Inf detected in Inverse Dynamics inputs!")
            return np.zeros(len(self.revolute_joint_ids))

        try:
            # Inputs are already 6-dim, matching DoF
            tau = pb.calculateInverseDynamics(self.robot, q_list, dq_list, ddq_list)
            return np.array(tau)
        except Exception as e:
            print(f"Inverse Dynamics Failed!")
            print(f"Input len: {len(q_list)}")
            raise e


# Factory function to choose implementation
def UR5Env(render=True, ts=0.002):
    if not PYBULLET_AVAILABLE:
        print("PyBullet not available. Returning MockUR5Env.")
        return MockUR5Env(render, ts)

    try:
        # Try to init RealUR5Env
        return RealUR5Env(render, ts)
    except (FileNotFoundError, Exception) as e:
        print(f"Failed to initialize RealUR5Env: {e}. Falling back to MockUR5Env.")
        return MockUR5Env(render, ts)
