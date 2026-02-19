
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import scipy.linalg
from scipy.linalg import solve_discrete_lyapunov, solve_discrete_are
import pybullet as pb
import matplotlib.pyplot as plt
import traceback
import gc
import cvxpy as cp

# Setup absolute paths
file_dir = os.path.dirname(os.path.abspath(__file__))
# Move up 2 levels: data-driven -> IRL -> Koopman_Learning
main_dir = os.path.dirname(os.path.dirname(file_dir))
if main_dir not in sys.path:
    sys.path.append(main_dir)

try:
    from UR5_env import UR5Env
    import Learn_Koopman_with_Klinear_UR5_Torque_Fast as lka
except ImportError as e:
    print(f"Import Error: {e}")
    sys.exit(1)

# -----------------------------------------------------------------------------
# 1. Helper Functions
# -----------------------------------------------------------------------------
# Helper functions - AUGMENTED WITH INTEGRAL ACTION
# State: 35D original + 6D integral = 41D augmented error
# State-action: 41D augmented + 6D control = 47D
# H matrix: 47x47 (1128 VECH params), Q matrix: 41x41 (861 VECH params)
TRIU_47 = np.triu_indices(47)
TRIU_41 = np.triu_indices(41)

def Psi_o(x, net, xm, xs, device):
    """Lift state x to Koopman observable z."""
    if not isinstance(x, torch.Tensor):
        x_n = (x - xm) / xs
        xt = torch.tensor(x_n, dtype=torch.double, device=device).unsqueeze(0)
    else:
        xt = ((x - xm) / xs).double().to(device)
        if xt.dim() == 1: xt = xt.unsqueeze(0)
    with torch.no_grad():
        z = net.encode(xt)
    return z.detach().cpu().numpy().reshape(-1)

def get_vech_basis_47(v):
    """VECH for 47D state-action vector (41D augmented error + 6D control)
    Returns 1128-dimensional vector (47*48/2)
    Factor of 2 for off-diagonals matching MATLAB
    """
    v = v.flatten()
    n = len(v)
    result = []
    for i in range(n):
        for j in range(i, n):
            if i == j:
                result.append(v[i] * v[j])
            else:
                result.append(2 * v[i] * v[j])
    return np.array(result)

def get_vech_basis_41(v):
    """VECH for 41D augmented error vector (35D original + 6D integral)
    Returns 861-dimensional vector (41*42/2)
    Factor of 2 for off-diagonals matching MATLAB
    """
    v = v.flatten()
    n = len(v)
    result = []
    for i in range(n):
        for j in range(i, n):
            if i == j:
                result.append(v[i] * v[j])
            else:
                result.append(2 * v[i] * v[j])
    return np.array(result)

def get_diagonal_basis_41(v):
    """
    Diagonal-only basis for Q matrix (41D).
    Returns only the squared terms [x_1^2, x_2^2, ..., x_41^2].
    """
    v = v.flatten()
    return v * v  # Element-wise square

def get_physical_basis_18(v):
    """
    Extracts squared terms for physical states only (18D).
    Indices: 0-5 (Joint Pos), 6-11 (Joint Vel), 35-40 (Integral).
    Returns: 18D array.
    """
    v = v.flatten()
    # Indices: 0-12 (Pos+Vel) + 35-41 (Integral) -> Wait, 0-6 is 6 elements. 
    # 0-6: Joint Pos (6)
    # 6-12: Joint Vel (6) -> Total 12
    # 35-41: Integral (6) -> Total 18
    
    # Original code says: 
    # Q_35[0:6, 0:6] = 100
    # Q_35[6:12, 6:12] = 25
    # So indices are 0-11 inclusive (12 elements).
    
    physical_indices = np.concatenate([np.arange(0, 12), np.arange(35, 41)])
    v_phys = v[physical_indices]
    return v_phys * v_phys

def get_physical_vech_basis_18(v):
    """
    Extracts VECH basis for physical states only (18D).
    Indices: 0-11 (Joint Pos+Vel), 35-40 (Integral).
    Returns: 171D array (upper triangular including diagonal).
    Scaling: Off-diagonals multiplied by 2.
    """
    v = v.flatten()
    physical_indices = np.concatenate([np.arange(0, 12), np.arange(35, 41)])
    v_phys = v[physical_indices]
    
    n = len(v_phys)
    result = []
    for i in range(n):
        for j in range(i, n):
            if i == j:
                result.append(v_phys[i] * v_phys[j])
            else:
                result.append(2 * v_phys[i] * v_phys[j])
    return np.array(result)

def accurateIK(robotId, eeId, targetPos, threshold, maxIter, revIds):
    targetPos = np.array(targetPos, dtype=float).flatten()
    for _ in range(maxIter):
        jnts = pb.calculateInverseKinematics(robotId, eeId, targetPos)
        for i, jid in enumerate(revIds):
            pb.resetJointState(robotId, jid, jnts[i])
        newPos = np.array(pb.getLinkState(robotId, eeId)[4], dtype=float).flatten() 
        if np.sum((targetPos - newPos)**2) < threshold: break
    return np.array([pb.getJointState(robotId, jid)[0] for jid in revIds])

def project_psd(Q, epsilon=1e-6):
    """
    Project Q onto the positive semi-definite (PSD) cone.
    This is crucial for ensuring Q can be used in standard LQR solvers.
    
    Args:
        Q: Symmetric matrix to project
        epsilon: Minimum eigenvalue (default: 1e-6)
    
    Returns:
        Q_psd: Nearest PSD matrix
        num_clamped: Number of negative eigenvalues clamped
    """
    # Eigendecomposition (for symmetric matrices)
    eigenvalues, eigenvectors = np.linalg.eigh(Q)
    
    # Count and clamp negative eigenvalues
    num_negative = np.sum(eigenvalues < 0)
    eigenvalues_clamped = np.maximum(eigenvalues, epsilon)
    
    # Reconstruct Q with clamped eigenvalues
    Q_psd = eigenvectors @ np.diag(eigenvalues_clamped) @ eigenvectors.T
    
    # Ensure symmetry (numerical stability)
    Q_psd = (Q_psd + Q_psd.T) / 2.0
    
    return Q_psd, num_negative

# -----------------------------------------------------------------------------
# Diagnostic Functions
# -----------------------------------------------------------------------------

def compute_koopman_prediction_error(expert_buffer, A, B, steps_per_ep=499, n_eval_episodes=3):
    """
    Computes Open-Loop Trajectory Prediction Error over full episodes.
    Simulates z_hat[t+1] = A z_hat[t] + B u[t] starting from z[0] of each episode.
    """
    total_mse = 0.0
    total_max_err = 0.0
    
    # Verify buffer size structure
    n_total = len(expert_buffer)
    if n_total % steps_per_ep != 0:
        # Fallback if buffer structure is unclear: Use one-step error for sampled subset
        print(f"Warning: Buffer size {n_total} not divisible by {steps_per_ep}. Using One-Step MSE.")
        residuals = []
        indices = np.random.choice(len(expert_buffer), min(500, len(expert_buffer)), replace=False)
        for idx in indices:
            x_aug, u, x_nxt = expert_buffer[idx]
            z, z_nxt = x_aug[:35], x_nxt[:35]
            z_pred = A @ z + B @ u
            residuals.append(np.linalg.norm(z_nxt - z_pred))
        return np.mean(np.array(residuals)**2), np.max(residuals)

    # Select random episodes
    n_available_eps = n_total // steps_per_ep
    ep_indices = np.random.choice(n_available_eps, min(n_eval_episodes, n_available_eps), replace=False)
    
    trajectory_errors = []
    
    for ep_idx in ep_indices:
        start_idx = ep_idx * steps_per_ep
        end_idx = start_idx + steps_per_ep
        episode_data = expert_buffer[start_idx:end_idx]
        
        # Initial State
        x0_aug, _, _ = episode_data[0]
        z_curr = x0_aug[:35]
        
        ep_error_sq = 0.0
        max_ep_err = 0.0
        
        for t, (x_aug, u, x_nxt) in enumerate(episode_data):
            # Ground Truth Next State
            z_gt_nxt = x_nxt[:35]
            
            # Predict Next State (Open-Loop: use z_curr from simulation)
            z_pred_nxt = A @ z_curr + B @ u
            
            # Error
            diff = z_gt_nxt - z_pred_nxt
            err_norm = np.linalg.norm(diff)
            ep_error_sq += err_norm**2
            max_ep_err = max(max_ep_err, err_norm)
            
            # Update State (Open-Loop)
            z_curr = z_pred_nxt
            
        # Average MSE for this episode
        trajectory_errors.append(ep_error_sq / steps_per_ep)
        total_max_err = max(total_max_err, max_ep_err)
        
    avg_traj_mse = np.mean(trajectory_errors)
    return avg_traj_mse, total_max_err

def analyze_data_conditioning(Phi, Psi):
    # Check if lists or arrays
    if isinstance(Phi, list): Phi = np.array(Phi)
    if isinstance(Psi, list): Psi = np.array(Psi)
    
    # H-kernel conditioning
    # Phi is typically (N, 1128)
    if Phi.shape[0] > 0:
        cond_H = np.linalg.cond(Phi)
        rank_H = np.linalg.matrix_rank(Phi)
    else:
        cond_H, rank_H = np.inf, 0
    dim_H = Phi.shape[1]
    
    # Q-kernel conditioning
    # Psi is typically (N, 18)
    if Psi.shape[0] > 0:
        cond_Q = np.linalg.cond(Psi)
        rank_Q = np.linalg.matrix_rank(Psi)
    else:
        cond_Q, rank_Q = np.inf, 0
    dim_Q = Psi.shape[1]
    
    return {
        'cond_H': cond_H,
        'rank_H': rank_H,
        'dim_H': dim_H,
        'cond_Q': cond_Q,
        'rank_Q': rank_Q,
        'dim_Q': dim_Q
    }

def analyze_H_matrix_quality(H):
    # H is 47x47 (41 state + 6 control)
    # H_uu is bottom-right 6x6
    H_uu = H[41:, 41:]
    eigenvalues = np.linalg.eigvalsh(H_uu)
    
    lambda_max = np.max(np.abs(eigenvalues))
    # Filter out near-zero for min to avoid div by zero if nearly singular
    pos_eigs = np.abs(eigenvalues[np.abs(eigenvalues) > 1e-10])
    if len(pos_eigs) > 0:
        lambda_min = np.min(pos_eigs)
        cond_ratio = lambda_max / lambda_min
    else:
        lambda_min = 0.0
        cond_ratio = np.inf
    
    return {
        'H_uu_eigenvalues': eigenvalues,
        'cond_ratio': cond_ratio,
        'lambda_min': lambda_min,
        'lambda_max': lambda_max
    }

def compute_bellman_residual(expert_buffer, H, Q, R):
    residuals = []
    n_samples = min(100, len(expert_buffer))
    indices = np.random.choice(len(expert_buffer), n_samples, replace=False)
    
    H_uu = H[41:, 41:]
    H_ux = H[41:, :41]
    
    for idx in indices:
        x_aug, u, x_aug_next = expert_buffer[idx]
        
        # LHS: V(x) = [x; u]^T H [x; u]
        xu = np.concatenate([x_aug, u])
        V_curr = xu @ H @ xu
        
        # RHS: cost + V(x_next)
        # Solve for optimal u_next = -H_uu^-1 H_ux x_next
        try:
           u_next = -np.linalg.solve(H_uu, H_ux @ x_aug_next)
        except np.linalg.LinAlgError:
           u_next = np.zeros(6)
            
        xu_next = np.concatenate([x_aug_next, u_next])
        V_next = xu_next @ H @ xu_next
        
        cost = x_aug @ Q @ x_aug + u @ R @ u
        
        bellman_error = np.abs(V_curr - (cost + V_next))
        residuals.append(bellman_error)
    
    mean_residual = np.mean(residuals)
    max_residual = np.max(residuals)
    return mean_residual, max_residual


# -----------------------------------------------------------------------------
# 2. Main Logic
# -----------------------------------------------------------------------------

def main():
    # --- Configuration ---
    torch.set_default_dtype(torch.double)
    device = torch.device("cpu")
    model_path = os.path.join(main_dir, "Data", "eig_loss.pth")
    
    print(f"Loading Model: {model_path}")
    dicts = torch.load(model_path, map_location=device, weights_only=False)
    xm, xs, um, us = dicts["x_mean"], dicts["x_std"], dicts["u_mean"], dicts["u_std"]
    
    net = lka.Network(dicts["layer"], len(xm)+20, 6)
    net.load_state_dict(dicts["model"])
    net.to(device).eval()

    A_true = net.lA.weight.detach().numpy()
    B_true = net.lB.weight.detach().numpy()
    
    # Target Setup
    env = UR5Env(render=False)
    dt = env.dt
    
    # 1. Augmented State Dynamics (41x41)
    C_int = np.zeros((6, 35))
    C_int[0:6, 0:6] = np.eye(6) # Integrate joint position errors
    
    A_aug = np.block([
        [A_true, np.zeros((35, 6))],
        [-C_int * dt, np.eye(6)] 
    ])
    
    B_aug = np.block([
        [B_true],
        [np.zeros((6, 6))]
    ])
    
    # 2. Augmented Cost Function
    # Q_aug = diag(Q_35, Q_integral)
    Q_35 = np.zeros((35, 35))
    Q_35[0:6, 0:6] = np.eye(6) * 100.0   # Joint Error Penalty
    Q_35[6:12, 6:12] = np.eye(6) * 25.0  # Velocity Error Penalty
    
    Q_int = np.eye(6) * 50.0             # Integral Error Penalty
    
    Q_gt_aug = scipy.linalg.block_diag(Q_35, Q_int)
    R_gt = np.eye(6) * 0.015
    
    # 3. Solve DARE for 6x41 Gain
    print("Solving DARE for Augmented System (41D)...")
    P_gt_aug = solve_discrete_are(A_aug, B_aug, Q_gt_aug, R_gt)
    K_target = np.linalg.inv(R_gt + B_aug.T @ P_gt_aug @ B_aug) @ (B_aug.T @ P_gt_aug @ A_aug)
    
    print(f"K_target shape: {K_target.shape}")

    # PHASE 0: Expert Data (Single Long Trajectory)
    # Collect one long trajectory starting from initial condition
    steps_total_traj = 5000
    n_episodes = 1
    steps_per_ep = 11000
    
    Phi_H = []
    expert_buffer = [] 
    
    # Generate STANDARD trajectory (Verified to work in simulate_augmented_LQR.py)
    t_ex = dt * np.arange(steps_total_traj + 100) # Buffer
    s_ex = np.linspace(0, 4 * np.pi, len(t_ex))   # 2 cycles instead of 8*pi
    
    states_des_ex = np.column_stack((0.5+0.09*np.cos(s_ex), 0.0+0.09*np.sin(s_ex), 0.5+0.08*(s_ex/(2*np.pi)-2), np.zeros((len(t_ex), 12))))
    
    print("Pre-calculating Expert IK (Standard 5000 steps)...")
    for i in range(len(t_ex)):
        states_des_ex[i, 3:9] = accurateIK(env.robot, env.ee_id, states_des_ex[i, :3], 1e-4, 500, env.revolute_joint_ids)
    states_des_ex[:, 9:15] = np.gradient(states_des_ex[:, 3:9], axis=0) / dt

    print(f"\n[PHASE 0] Collecting Expert Data (Single Trajectory, {steps_per_ep} steps)...")
    
    total_steps_collected = 0
    
    for ep in range(n_episodes):
        # Start from the beginning of the trajectory
        start_idx = 0
        
        # Initial State: Reference + Small Noise
        init_ref = states_des_ex[start_idx, 3:9]
        # REDUCE INITIAL NOISE to fix Model Mismatch (0.01)
        init_noise = np.random.normal(0, 0.01, 6) 
        init_pos = init_ref + init_noise
        
        state = env.reset_state(init_pos)
        integral_error = np.zeros(6)  # Reset integral error
        
        print(f"  Episode {ep+1}/{n_episodes} | Start Idx {start_idx}")
        
        for t_ep in range(steps_per_ep):
            t_global = start_idx + t_ep
            
            z = Psi_o(np.concatenate([state[:3], state[7:]]), net, xm, xs, device)
            z_ref = Psi_o(states_des_ex[t_global, :15], net, xm, xs, device)
            err = z - z_ref
            
            integral_error += (z - z_ref)[:6] * dt
            x_aug = np.concatenate([err, integral_error])  # 41D augmented state [err, xi]
            
            # Control with noise (0.15 as per user request)
            u_noisy = -K_target @ x_aug + np.random.normal(0, 0.15, 6)
            u_pb = np.clip(u_noisy * us + um, -env.torque_limits, env.torque_limits)
            
            nxt = env.step(u_pb, mode="torque")
            if isinstance(nxt, tuple): nxt = nxt[0]
            
            # Next State
            z_nxt = Psi_o(np.concatenate([nxt[:3], nxt[7:]]), net, xm, xs, device)
            z_ref_nxt = Psi_o(states_des_ex[t_global+1, :15], net, xm, xs, device)
            err_nxt = z_nxt - z_ref_nxt
            
            # Update integral for next state (consistent sign)
            integral_error_nxt = integral_error + (z_nxt - z_ref_nxt)[:6] * dt
            x_aug_nxt = np.concatenate([err_nxt, integral_error_nxt])
            
            # ONLY RECORD IF NOT LAST STEP OF EPISODE
            if t_ep < steps_per_ep - 1:
                expert_buffer.append((x_aug, u_noisy, x_aug_nxt))
                total_steps_collected += 1
            
            state = nxt
            
            # Update integral for next iteration
            integral_error = integral_error_nxt
            
    print(f"Collected {len(expert_buffer)} samples total.")
        
     # Compute H-feature scaling (RMS) to balance state/integral magnitudes
    zeta_pool = []
    for (x_aug, u, x_aug_nxt) in expert_buffer:
        zeta = np.concatenate([x_aug, u])
        zeta_pool.append(zeta)
        # We need u_nxt for H(z', u'). But for expert, u' = pi(z')
        u_nxt = -K_target @ x_aug_nxt
        zeta_nxt = np.concatenate([x_aug_nxt, u_nxt])
        zeta_pool.append(zeta_nxt)
    
    zeta_pool = np.array(zeta_pool)
    # Z-Score Standardization with CLAMPING
    # Prevent amplification of noise in invariant dimensions (null space)
    # If RMS is small (< 0.1), we treat it as 1.0 (no scaling needed, already small)
    H_scale_stats = np.sqrt(np.mean(zeta_pool**2, axis=0)) + 1e-6
    print(f"H-Feature Stats (RMS): Min={H_scale_stats.min():.2e}, Max={H_scale_stats.max():.2e}")
    
    # Clamp scale to avoid division by near-zero
    H_scale = np.maximum(H_scale_stats, 0.1) 
    print(f"H-Feature Scaling Enabled (Clamped > 0.1).")
    
    
    # 3. Build Phi_H (Feature Matrix) for H-matrix Regression
    Phi_H = []
    print("Building Phi_H matrix with scaled features...")
    
    # Assuming gamma = 0.98 for contraction and stability
    gamma = 0.98

    for t, (x_aug, u_noisy, x_aug_nxt) in enumerate(expert_buffer):
        # Bellman consistency terms for H-matrix
        zeta = np.concatenate([x_aug, u_noisy])
        
        # For expert data, the "next action" is the expert's policy on the next state
        u_nxt_nominal = -K_target @ x_aug_nxt 
        zeta_nxt = np.concatenate([x_aug_nxt, u_nxt_nominal])
        
        # Apply normalization
        zeta_scaled = zeta / H_scale
        zeta_nxt_scaled = zeta_nxt / H_scale
        
        # Phi_H uses these SCALED zetas
        Phi_H.append(get_vech_basis_47(zeta_scaled) - gamma * get_vech_basis_47(zeta_nxt_scaled))

    Phi_H = np.array(Phi_H)
    
    # Check Rank of H-features
    rank_H = np.linalg.matrix_rank(Phi_H, tol=1e-4) # Should be full rank now
    print(f"H-Feature Rank: {rank_H} / 1128")
    
    # Initial Estimate
    K_curr = K_target.copy() * 0.5 
    print(f"\nInitialized K_curr (6x41) as 0.5 * K_target")
    print(f"Initial K_error = {np.linalg.norm(K_curr - K_target):.2f}")

    # ==================================================
    # DUAL LOOP
    # ==================================================
    print("\n" + "="*50)
    print(" STARTING DUAL-LOOP DATA-DRIVEN IRL")
    print("="*50)

    K_prev = K_curr.copy()
    Q_prev = np.eye(41) # Dummy for first iteration
    
    # Initialize Q_curr and R_init
    Q_curr = np.zeros((41, 41))
    R_init = np.eye(6) * 0.1
    H = np.zeros((47, 47)) # Initialize H
    
    # History
    K_err_history = []
    Q_norm_history = []
    debug_history = {
        'H_matrices': [],
        'Q_matrices': [],
        'K_matrices': [],
        'Hp_matrices': [],
        'H_uu_cond': [],
        'Psi_Q_cond': [],
        'P_gain_norms': [],
        'I_gain_norms': [],
        'Max_Z_ratio': [],
        'Phi_H_cond': [], 
        'Psi_Q_cond': [], 
        'H_cond': []      
    }
    
    max_iters = 15
    for iter in range(max_iters):
        print(f"\n>>>> ITERATION {iter+1} <<<<")
        
        # --- SOLVE FOR H-MATRIX (SDP) ---
        # Omega_H = xQx + uRu based on current Q_curr.
        
        # Reconstruct Omega_H targets based on collected expert transitions
        Omega_H = []
        for (x_aug, u_noisy, x_aug_nxt) in expert_buffer:
             # Calculate stage cost r(z,u)
             stage_cost = x_aug.T @ Q_curr @ x_aug + u_noisy.T @ R_init @ u_noisy
             Omega_H.append(stage_cost)
             
        Omega_H = np.array(Omega_H)
        
        # Normalize targets for numerical stability
        omega_H_scale = np.linalg.norm(Omega_H)
        if omega_H_scale < 1e-6: omega_H_scale = 1.0
        
        Omega_H_normalized = Omega_H / omega_H_scale
        print(f"  Omega_H normalization: scale={omega_H_scale:.2e}, range=[{Omega_H.min():.2e}, {Omega_H.max():.2e}]")
        
        # Prepare CVXPY optimization
        H_var = cp.Variable((47, 47), symmetric=True)
        
        # Manual construction of vec_H expression
        coeffs_H = []
        for i in range(47):
            for j in range(i, 47):
                 if i == j:
                     coeffs_H.append(H_var[i, j])
                 else:
                     coeffs_H.append(2 * H_var[i, j])
        vec_H = cp.vstack(coeffs_H)
        
        if iter == 0:
            print("  Pre-calculating H-Matrix quadratics (A = Phi.T @ Phi)...")
            A_mat_H = Phi_H.T @ Phi_H
            
        b_vec_H = Phi_H.T @ Omega_H_normalized
        
        # Regularization
        reg_H = 1e-4 * cp.norm(H_var, "fro")
        
        # Minimize
        objective_H = cp.Minimize(cp.quad_form(vec_H, cp.psd_wrap(A_mat_H)) - 2 * b_vec_H @ vec_H + reg_H)
        
        # Constraints: PSD
        constraints_H = [H_var >> 1e-6 * np.eye(47)]
        
        prob_H = cp.Problem(objective_H, constraints_H)
        print("  Solving H-matrix with CVXPY Clarabel...")
        try:
             prob_H.solve(solver=cp.CLARABEL, verbose=False)
        except Exception as e:
             print(f"  WARNING: H-SDP solver raised exception: {e}")
             try:
                 print("  Retrying with SCS solver...")
                 prob_H.solve(solver=cp.SCS, verbose=False, max_iters=2500)
             except Exception as e2:
                 print(f"  SCS also failed: {e2}")

        if prob_H.status not in ["optimal", "optimal_inaccurate"]:
             print(f"  WARNING: H-SDP failed with status {prob_H.status}, using fallback")
             H = np.eye(47)
        else:
            H = H_var.value
            if H is None:
                 print("  CRITICAL: Solver status optimal but H is None. Fallback.")
                 H = np.eye(47)
            
            min_eig_H = np.min(np.linalg.eigvalsh(H))
            obj_val = prob_H.value if prob_H.value is not None else 0.0
            print(f"  H-SDP: status={prob_H.status}, obj={obj_val:.2e} (normalized), min_eig={min_eig_H:.2e}")
           
            # UN-SCALE H to physical units: H_phys = S^-1 @ H_norm @ S^-1 * Omega_scale
            S_inv = np.diag(1.0 / H_scale)
            H = S_inv @ H @ S_inv
            
            # Scale back by omega_H_scale to match physical cost magnitude
            H = H * omega_H_scale
            
            # Ensure symmetry
            H = (H + H.T) / 2.0
            
            print(f"  H-Matrix Un-scaled: Norm={np.linalg.norm(H):.2e}")
           
            # Extract gain from 47x47 H matrix
            # H = [[H_xx, H_xu], [H_ux, H_uu]]
            H_uu = H[41:, 41:]  # 6x6
           
            # DEBUG: Check H_uu singularity
            h_uu_cond = np.linalg.cond(H_uu)
            debug_history['H_uu_cond'].append(h_uu_cond)
            print(f"  [DEBUG] H_uu Condition Number: {h_uu_cond:.2e}")
            if h_uu_cond > 1e6:
                print("  [WARNING] H_uu is nearly singular! K jump likely.")
           
            H_xu = H[0:41, 41:]    # 41x6 (Corrected indexing)
            K_curr = np.linalg.pinv(H_uu) @ H_xu.T  # 6x41
           
            # DEBUG: Analyze P vs I Gains
            p_gain_norm = np.linalg.norm(K_curr[:, :35])
            i_gain_norm = np.linalg.norm(K_curr[:, 35:])
            debug_history['P_gain_norms'].append(p_gain_norm)
            debug_history['I_gain_norms'].append(i_gain_norm)
            print(f"  [DEBUG] P-Gain Norm: {p_gain_norm:.2f} | I-Gain Norm: {i_gain_norm:.2f}")
            if i_gain_norm > p_gain_norm * 2:
                 print("  [WARNING] I-Gain Dominating P-Gain! Oscillation Risk.")

            # Log Norms for Debugging
            k_norm_curr = np.linalg.norm(K_curr)
            k_norm_tgt = np.linalg.norm(K_target)
            print(f"  K-Norm: {k_norm_curr:.4f} / {k_norm_tgt:.4f} (Target)")
           
            # Calculate H_p (value function part) for Q-usage if needed
            # For Q-step we use H directly.
           
            debug_history['H_matrices'].append(H.copy())
            debug_history['K_matrices'].append(K_curr.copy())
           
            # 2. Update Q (using learner data with augmented state)
            print(f"  Collecting Learner data...")
            Q_states_buffer = [] # Store raw 41D states for scaling
            Q_targets_buffer = [] # Store targets
            Phi_Q_metrics = [] # Store unscaled features for rank check
            state = env.reset_state(states_des_ex[0, 3:9])
            integral_error_learner = np.zeros(6) 
            
            max_z_val = 0.0
            max_int_val = 0.0
            
            t = 0
            while True:
                if t >= 2000:  
                    print(f"    WARNING: Reached 2000 steps without full rank")
                    break
                    
                z = Psi_o(np.concatenate([state[:3], state[7:]]), net, xm, xs, device)
                z_ref = Psi_o(states_des_ex[t, :15], net, xm, xs, device)
                
                # DEBUG: Track magnitudes
                max_z_val = max(max_z_val, np.max(np.abs(z)))
                
                err = z - z_ref
                
                # Update integral error
                integral_error_learner += (z - z_ref)[:6] * dt
                
                max_int_val = max(max_int_val, np.max(np.abs(integral_error_learner)))
                
                x_aug = np.concatenate([err, integral_error_learner])  # 41D
                
                u_nom = -K_curr @ x_aug 
                u_probing = np.random.normal(0, 0.15, 6)
                
                u_noisy = u_nom + u_probing 
                u_pb = np.clip(u_noisy * us + um, -env.torque_limits, env.torque_limits)
                
                nxt = env.step(u_pb, mode="torque")
                if isinstance(nxt, tuple): nxt = nxt[0]
                
                z_nxt = Psi_o(np.concatenate([nxt[:3], nxt[7:]]), net, xm, xs, device)
                z_ref_nxt = Psi_o(states_des_ex[t+1, :15], net, xm, xs, device)
                
                integral_error_learner_nxt = integral_error_learner + (z_nxt - z_ref_nxt)[:6] * dt
                err_nxt = z_nxt - z_ref_nxt
                x_aug_nxt = np.concatenate([err_nxt, integral_error_learner_nxt])  
                
                # Construct features with NORMALIZED actions
                zeta = np.concatenate([x_aug, u_noisy])      # 47D
                u_nxt_policy = -K_curr @ x_aug_nxt
                zeta_nxt = np.concatenate([x_aug_nxt, u_nxt_policy]) # 47D
                
                # LHS of Bellman: x^T Q x
                # RHS = H(zeta) - gamma * H(zeta') - u^T R u
                val_diff = zeta.T @ H @ zeta - gamma * zeta_nxt.T @ H @ zeta_nxt
                rhs_scalar = val_diff - u_noisy.T @ R_init @ u_noisy
                
                nonphysical_indices = np.concatenate([np.arange(12, 35)]) 
                x_nonphys_sq = np.sum(x_aug[nonphysical_indices]**2)
                x_aug_nxt_nonphys_sq = np.sum(x_aug_nxt[nonphysical_indices]**2)
                padding_cost = 1e-6 * (x_nonphys_sq - x_aug_nxt_nonphys_sq)
                rhs_scalar_adjusted = rhs_scalar - padding_cost
                
                Q_states_buffer.append(x_aug)
                Q_targets_buffer.append(float(rhs_scalar_adjusted))
                Phi_Q_metrics.append(get_physical_vech_basis_18(x_aug))
                
                state = nxt
                integral_error_learner = integral_error_learner_nxt
                t += 1
                
                if t % 50 == 0:
                    rank_q = np.linalg.matrix_rank(np.array(Phi_Q_metrics))
                    if rank_q >= 171: 
                        print(f"    Q-Rank = {rank_q}/171 reached at step {t}")
                        break 
        
        # --- DIAGNOSTICS EXECUTION ---
        print("\n  Running Diagnostics...")
        kp_mse, kp_max = compute_koopman_prediction_error(expert_buffer, A_true, B_true, steps_per_ep=steps_per_ep-1)
        cond_metrics = analyze_data_conditioning(Phi_H, Phi_Q_metrics)
        h_metrics = analyze_H_matrix_quality(H)
        br_mean, br_max = compute_bellman_residual(expert_buffer, H, Q_curr, R_init)

        print("\n" + "="*60)
        print("  IRL DIAGNOSTICS SUMMARY")
        print("="*60)
        print(f"  [1] Koopman Prediction Error (Expert):")
        print(f"      Trajectory MSE (Open-Loop): {kp_mse:.4f} | Max: {kp_max:.4f}")
        print(f"      Status: {'✓ GOOD' if kp_mse < 10.0 else '⚠ MODEL MISMATCH'}")
        
        print(f"\n  [2] Data Conditioning:")
        print(f"      Phi_H (Expert): cond={cond_metrics['cond_H']:.1e}, rank={cond_metrics['rank_H']}/{cond_metrics['dim_H']}")
        print(f"      Psi_Q (Learner): cond={cond_metrics['cond_Q']:.1e}, rank={cond_metrics['rank_Q']}/{cond_metrics['dim_Q']}")
        
        print(f"\n  [3] H-Matrix Quality (H_uu):")
        print(f"      Status: {'✓ GOOD' if h_metrics['cond_ratio'] < 1e6 else '⚠ SINGULAR H_uu'}")
        print("="*60)

        # Solve Q using Direct Least Squares
        # 1. Compute Q-Feature Scaling (RMS) on collected buffer
        Q_states_pool = np.array(Q_states_buffer)
        Q_scale_stats = np.sqrt(np.mean(Q_states_pool**2, axis=0)) + 1e-6
        print(f"  Q-Feature Stats (RMS): Min={Q_scale_stats.min():.2e}, Max={Q_scale_stats.max():.2e}")
        
        # Column-Wise Feature Standardization for Q-Matrix
        Psi_Q_phys = []
        for x in Q_states_pool:
            Psi_Q_phys.append(get_physical_vech_basis_18(x))
        Psi_Q_phys = np.array(Psi_Q_phys, dtype=np.float64)
        Omega_Q_phys = np.array(Q_targets_buffer, dtype=np.float64)
        
        std_Psi = np.std(Psi_Q_phys, axis=0) + 1e-6
        print(f"  Q-Feature Std (Psi): Min={std_Psi.min():.2e}, Max={std_Psi.max():.2e}")
        std_Omega = np.std(Omega_Q_phys) + 1e-6
        print(f"  Q-Target Std (Omega): {std_Omega:.2e}")
        
        Psi_Q_norm = Psi_Q_phys / std_Psi
        Omega_Q_norm = Omega_Q_phys
        
        cond_psi_norm = np.linalg.cond(Psi_Q_norm)
        print(f"  Psi_Q_norm Condition: {cond_psi_norm:.2e}")
        debug_history['Psi_Q_cond'].append(cond_psi_norm)
        
        # Use pre-computed Bellman targets
        LHS_H_val = Omega_Q_phys
        
        # Solve for Q_phys (18x18 symmetric)
        Q_phys_var = cp.Variable((18, 18), symmetric=True)
        coefficients = []
        for i in range(18):
            for j in range(i, 18):
                if i == j: coefficients.append(Q_phys_var[i, j])
                else: coefficients.append(2 * Q_phys_var[i, j])
        vec_Q_var = cp.vstack(coefficients)
        
        # Objective: || Psi_Q_norm @ vec(Q_phys_scaled) - LHS ||^2 + RIDGE
        objective_Q = cp.Minimize(cp.sum_squares(Psi_Q_norm @ vec_Q_var - LHS_H_val) + 1e-3 * cp.norm(vec_Q_var, 2))
        constraints_Q = [Q_phys_var >> 0] # PSD
        
        prob_Q = cp.Problem(objective_Q, constraints_Q)
        print("  Solving Q-matrix with CVXPY Clarabel...")
        try:
             prob_Q.solve(solver=cp.CLARABEL, verbose=False)
        except Exception as e:
             print(f"  WARNING: Q-SDP solver raised exception: {e}")
             try:
                 prob_Q.solve(solver=cp.SCS, verbose=False)
             except: pass

        if prob_Q.status not in ["optimal", "optimal_inaccurate"]:
             print(f"  WARNING: Q-SDP failed with status {prob_Q.status}")
             Q_new = Q_prev
        else:
             # Extract weights w (which is Q_phys_var.value in this formulation)
             Q_w = Q_phys_var.value 
             
             # Reconstruct vector w from Q_w (18x18 matrix)
             w_coeffs = []
             for i in range(18):
                for j in range(i, 18):
                    val = Q_w[i, j]
                    if i != j: val *= 2
                    w_coeffs.append(val)
             w = np.array(w_coeffs)
             
             # Unscale: Divide by feature std
             vec_Q_final = w / std_Psi
             
             # Reconstruct Matrix from vec_Q_final (171D)
             Q_new_18x18 = np.zeros((18, 18))
             idx = 0
             for i in range(18):
                 for j in range(i, 18):
                     val = vec_Q_final[idx]
                     if i != j: val /= 2.0
                     Q_new_18x18[i, j] = val
                     Q_new_18x18[j, i] = val
                     idx += 1
                     
             # Expand to 41x41
             # Mapping: indices [0:3, 7:22] (18 dims) -> [0:41]
             physical_indices = np.concatenate([np.arange(0, 3), np.arange(7, 22), np.arange(35, 41)])
             Q_full = np.zeros((41, 41))
             
             # The physical_indices should be 18 elements long.
             # Let's re-verify the physical_indices for 18x18 Q.
             # Original Q_35 (35x35) has 0:6 and 6:12.
             # Original Q_int (6x6) is 35:41.
             # So the physical indices for the 18x18 Q are:
             # 0:6 (from Q_35) + 6:12 (from Q_35) + 35:41 (from Q_int)
             # This is 6 + 6 + 6 = 18 dimensions.
             # So physical_indices should be: np.concatenate([np.arange(0,12), np.arange(35,41)])
             physical_indices = np.concatenate([np.arange(0,12), np.arange(35,41)])

             for i_18, r_41 in enumerate(physical_indices):
                 for j_18, c_41 in enumerate(physical_indices):
                     Q_full[r_41, c_41] = Q_new_18x18[i_18, j_18]
             
             Q_new = (Q_full + Q_full.T) / 2.0
             
             # Enforce PSD on final result
             eigvals, eigvecs = np.linalg.eigh(Q_new)
             eigvals = np.maximum(eigvals, 1e-8)
             Q_new = eigvecs @ np.diag(eigvals) @ eigvecs.T

             print(f"  Q-Optimization Done. Min Eig={np.min(eigvals):.2e}")
            
            debug_history['Q_matrices'].append(Q_new.copy())
            
            update_alpha = 0.5 # Increased alpha
            if iter == 0:
                 Q_curr = Q_new
            else:
                 Q_curr = (1 - update_alpha) * Q_curr + update_alpha * Q_new
            print(f"  Q-Update (alpha={update_alpha}): Norm {np.linalg.norm(Q_curr):.2f}")
            
            print(f"  Resetting environment for next iteration...")
            state = env.reset_state(states_des_ex[0, 3:9])

            diff_K = np.linalg.norm(K_curr - K_prev)
            q_norm_curr = np.linalg.norm(Q_curr)
            diff_Q_rel = np.linalg.norm(Q_curr - Q_prev) / (q_norm_curr + 1e-6)
            
            h_norm_curr = np.linalg.norm(H)
            
            K_err_history.append(diff_K)
            Q_norm_history.append(q_norm_curr)
            
            print(f"  Iteration {iter+1}: K_diff={diff_K:.6f}, Q_rel_diff={diff_Q_rel:.6f}, H_norm={h_norm_curr:.2e}")
            
            if iter > 0 and diff_K < 1e-2 and diff_Q_rel < 1e-2:
                print(f"Converged at iteration {iter+1}")
                break
            
        if h_norm_curr > 1e8:
             print("  [WARNING] H-Matrix norm is growing very large. Solver might become unstable.")

        K_prev = K_curr.copy()
        Q_prev = Q_curr.copy()
            
    # Save Results
    save_path = os.path.join(file_dir, "IRL_DualLoop_Result.npz")
    np.savez(save_path, K_learned=K_curr, Q_learned=Q_curr, H_learned=H, K_target=K_target, K_err_history=K_err_history, Q_norm_history=Q_norm_history)
    print(f"\nFinal Results saved to {save_path}")

    # DEBUG: Save Detailed Debug Data
    debug_path = os.path.join(file_dir, "IRL_Debug_Data.npz")
    np.savez(debug_path, **debug_history)
    print(f"Detailed Debug Data saved to {debug_path}")
    
    # Plot convergence
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.semilogy(range(1, len(K_err_history)+1), K_err_history, 'b-o', linewidth=2)
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('||K - K_target||')
    ax1.set_title('Policy Error Convergence')
    ax1.grid(True, which='both', alpha=0.3)
    
    ax2.plot(range(1, len(Q_norm_history)+1), Q_norm_history, 'r-s', linewidth=2)
    ax2.set_xlabel('Iteration')
    ax2.set_ylabel('||Q||_F')
    ax2.set_title('Q-Matrix Frobenius Norm Evolution')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(file_dir, "IRL_Convergence.png")
    plt.savefig(plot_path, dpi=150)
    print(f"Convergence plot saved to {plot_path}")

if __name__ == "__main__":
    main()
