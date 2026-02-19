import os
import sys
import numpy as np
import torch
from scipy.linalg import solve_discrete_are
import pybullet as pb
import matplotlib.pyplot as plt

# Setup absolute paths
file_dir = os.path.dirname(os.path.abspath(__file__))
main_dir = os.path.dirname(os.path.dirname(file_dir))
if main_dir not in sys.path:
    sys.path.append(main_dir)

from UR5_env import UR5Env
import Learn_Koopman_with_Klinear_UR5_Torque_Fast as lka


def Psi_o(x, net, xm, xs, device):
    """Lift state x to Koopman observable z."""
    if not isinstance(x, torch.Tensor):
        x_n = (x - xm) / xs
        xt = torch.tensor(x_n, dtype=torch.double, device=device).unsqueeze(0)
    else:
        xt = ((x - xm) / xs).double().to(device)
        if xt.dim() == 1:
            xt = xt.unsqueeze(0)
    with torch.no_grad():
        z = net.encode(xt)
    return z.detach().cpu().numpy().reshape(-1)


def get_vech_basis(v):
    """Upper-triangular quadratic basis with 2x off-diagonal scaling."""
    v = v.flatten()
    n = len(v)
    out = []
    for i in range(n):
        for j in range(i, n):
            out.append(v[i] * v[j] if i == j else 2.0 * v[i] * v[j])
    return np.array(out)


def vech_to_sym(vec, n):
    """Inverse of get_vech_basis coefficient ordering."""
    M = np.zeros((n, n))
    idx = 0
    for i in range(n):
        for j in range(i, n):
            val = vec[idx]
            if i != j:
                val *= 0.5
            M[i, j] = val
            M[j, i] = val
            idx += 1
    return (M + M.T) / 2.0


def u_norm_to_phys(u_norm, um, us):
    return u_norm * us + um


def u_phys_to_norm(u_phys, um, us):
    return (u_phys - um) / us


def compute_damped_gain_from_H(H, n_x, eps_base=1e-2, cond_threshold=1e8, max_tries=8):
    """Robust K extraction from H with PSD clipping + adaptive damping.

    Corresponds to MATLAB K update after H is available (inverserl.m around H->K stage).
    """
    H_uu = (H[n_x:, n_x:] + H[n_x:, n_x:].T) / 2.0
    H_ux = H[n_x:, :n_x]

    eigvals, eigvecs = np.linalg.eigh(H_uu)
    clipped = bool(np.any(~np.isfinite(eigvals)) or np.any(eigvals < eps_base))
    eigvals = np.where(np.isfinite(eigvals), eigvals, -np.inf)
    eigvals = np.maximum(eigvals, eps_base)
    H_uu = eigvecs @ np.diag(eigvals) @ eigvecs.T
    H_uu = (H_uu + H_uu.T) / 2.0

    cond_uu = np.linalg.cond(H_uu)
    if not np.isfinite(cond_uu):
        cond_uu = np.inf

    eps_used = eps_base
    damping_applied = clipped or cond_uu > cond_threshold

    H_uu_reg = H_uu + eps_used * np.eye(H_uu.shape[0])
    tries = 0
    while tries < max_tries:
        cond_reg = np.linalg.cond(H_uu_reg)
        if np.isfinite(cond_reg) and cond_reg <= cond_threshold:
            break
        eps_used *= 10.0
        H_uu_reg = H_uu + eps_used * np.eye(H_uu.shape[0])
        damping_applied = True
        tries += 1

    cond_reg = np.linalg.cond(H_uu_reg)
    if not np.isfinite(cond_reg):
        cond_reg = np.inf

    try:
        K = np.linalg.solve(H_uu_reg, H_ux)
    except np.linalg.LinAlgError:
        damping_applied = True
        try:
            K, *_ = np.linalg.lstsq(H_uu_reg, H_ux, rcond=None)
        except Exception:
            K = np.linalg.pinv(H_uu_reg) @ H_ux

    return K, cond_uu, cond_reg, eps_used, damping_applied, clipped, np.min(eigvals)


def accurateIK(robotId, eeId, targetPos, threshold, maxIter, revIds):
    targetPos = np.array(targetPos, dtype=float).flatten()
    for _ in range(maxIter):
        jnts = pb.calculateInverseKinematics(robotId, eeId, targetPos)
        for i, jid in enumerate(revIds):
            pb.resetJointState(robotId, jid, jnts[i])
        newPos = np.array(pb.getLinkState(robotId, eeId)[4], dtype=float).flatten()
        if np.sum((targetPos - newPos) ** 2) < threshold:
            break
    return np.array([pb.getJointState(robotId, jid)[0] for jid in revIds])


def collect_expert_data(env, net, xm, xs, um, us, K_target, steps=2500):
    """Collect one expert trajectory in lifted augmented coordinates."""
    dt = env.dt
    t_ex = dt * np.arange(steps + 50)
    s_ex = np.linspace(0, 4 * np.pi, len(t_ex))
    states_des = np.column_stack(
        (
            0.5 + 0.09 * np.cos(s_ex),
            0.0 + 0.09 * np.sin(s_ex),
            0.5 + 0.08 * (s_ex / (2 * np.pi) - 2),
            np.zeros((len(t_ex), 12)),
        )
    )

    for i in range(len(t_ex)):
        states_des[i, 3:9] = accurateIK(
            env.robot,
            env.ee_id,
            states_des[i, :3],
            1e-4,
            500,
            env.revolute_joint_ids,
        )
    states_des[:, 9:15] = np.gradient(states_des[:, 3:9], axis=0) / dt

    device = torch.device("cpu")
    init_pos = states_des[0, 3:9] + np.random.normal(0, 0.01, 6)
    state = env.reset_state(init_pos)

    buffer = []
    integral_error = np.zeros(6)

    for k in range(steps - 1):
        z = Psi_o(np.concatenate([state[:3], state[7:]]), net, xm, xs, device)
        z_ref = Psi_o(states_des[k, :15], net, xm, xs, device)
        err = z - z_ref

        integral_error = integral_error + err[:6] * dt
        x_aug = np.concatenate([err, integral_error])

        u_norm = -K_target @ x_aug + np.random.normal(0, 0.10, 6)
        u_phys = np.clip(u_norm_to_phys(u_norm, um, us), -env.torque_limits, env.torque_limits)
        nxt = env.step(u_phys, mode="torque")
        if isinstance(nxt, tuple):
            nxt = nxt[0]

        z_nxt = Psi_o(np.concatenate([nxt[:3], nxt[7:]]), net, xm, xs, device)
        z_ref_nxt = Psi_o(states_des[k + 1, :15], net, xm, xs, device)
        err_nxt = z_nxt - z_ref_nxt
        integral_nxt = integral_error + err_nxt[:6] * dt
        x_aug_nxt = np.concatenate([err_nxt, integral_nxt])

        # Store physical-action tuple so cost/features use same units as applied torque
        buffer.append((x_aug, u_phys, x_aug_nxt))
        state = nxt
        integral_error = integral_nxt

    return buffer


def main():
    torch.set_default_dtype(torch.double)
    device = torch.device("cpu")

    model_path = os.path.join(main_dir, "Data", "eig_loss.pth")
    print(f"Loading Model: {model_path}")
    dicts = torch.load(model_path, map_location=device, weights_only=False)
    xm, xs, um, us = dicts["x_mean"], dicts["x_std"], dicts["u_mean"], dicts["u_std"]

    net = lka.Network(dicts["layer"], len(xm) + 20, 6)
    net.load_state_dict(dicts["model"])
    net.to(device).eval()

    A_true = net.lA.weight.detach().numpy()
    B_true = net.lB.weight.detach().numpy()

    env = UR5Env(render=False)
    dt = env.dt

    C_int = np.zeros((6, 35))
    C_int[0:6, 0:6] = np.eye(6)
    A_aug = np.block([[A_true, np.zeros((35, 6))], [-C_int * dt, np.eye(6)]])
    B_aug = np.block([[B_true], [np.zeros((6, 6))]])
    # Use physical-action dynamics for learner rollout: u_phys -> x_next
    B_aug_phys = B_aug @ np.diag(1.0 / us)

    Q_35 = np.zeros((35, 35))
    Q_35[0:6, 0:6] = np.eye(6) * 100.0
    Q_35[6:12, 6:12] = np.eye(6) * 25.0
    Q_int = np.eye(6) * 50.0
    Q_gt = np.block([[Q_35, np.zeros((35, 6))], [np.zeros((6, 35)), Q_int]])
    R_gt = np.eye(6) * 0.015

    P_gt = solve_discrete_are(A_aug, B_aug, Q_gt, R_gt)
    K_target = np.linalg.inv(R_gt + B_aug.T @ P_gt @ B_aug) @ (B_aug.T @ P_gt @ A_aug)

    print("Collecting expert data in Koopman-lifted coordinates...")
    expert_buffer = collect_expert_data(env, net, xm, xs, um, us, K_target, steps=2500)
    print(f"Expert samples: {len(expert_buffer)}")

    n_x = 41
    n_u = 6
    n_zeta = n_x + n_u
    n_h = n_zeta * (n_zeta + 1) // 2
    n_q = n_x * (n_x + 1) // 2

    K = 0.5 * K_target
    Q = np.eye(n_x)
    R = np.eye(n_u) * 0.1

    H = np.eye(n_zeta)
    Hp = np.eye(n_zeta)

    x_expert = np.array([x for x, _, _ in expert_buffer])
    u_expert = np.array([u for _, u, _ in expert_buffer])

    # MATLAB-like state machine (inverserl.m around lines ~88-103, ~108-130)
    hconverged = False
    Phi_accum = []
    Omega_accum = []

    K_error_history = []
    damping_eps = 1e-2
    h_cond_threshold = 1e8
    h_ridge = 1e-6
    q_ridge = 1e-6

    max_iters = 25
    for it in range(max_iters):
        print(f"\nIteration {it + 1}/{max_iters}")

        if not hconverged:
            # H-step from expert transitions only (MATLAB-style expert dataset)
            for x, u, x_next in expert_buffer:
                # MATLAB-like pair consistency: z uses stored action, z_next uses current-policy next action
                u_next_nom = -K @ x_next
                z = np.concatenate([x, u])
                z_next = np.concatenate([x_next, u_next_nom])
                Phi_accum.append(get_vech_basis(z) - get_vech_basis(z_next))
                Omega_accum.append(x.T @ Q @ x + u.T @ R @ u)

            Phi = np.array(Phi_accum, dtype=np.float64)
            Omega = np.array(Omega_accum, dtype=np.float64)
            rank_phi = np.linalg.matrix_rank(Phi)
            print(f"  H-step rank(Phi)={rank_phi}/{n_h}")

            if rank_phi < n_h:
                print("  [WARN] Phi rank-deficient; using ridge to regularize H solve.")

            A_h = Phi.T @ Phi + h_ridge * np.eye(n_h)
            b_h = Phi.T @ Omega
            try:
                vecH = np.linalg.solve(A_h, b_h)
            except np.linalg.LinAlgError:
                vecH, *_ = np.linalg.lstsq(A_h, b_h, rcond=None)

            if not np.all(np.isfinite(vecH)):
                print("  [WARN] vecH contains NaN/Inf; replacing non-finite values with 0.")
                vecH = np.nan_to_num(vecH, nan=0.0, posinf=0.0, neginf=0.0)
            print(f"  ||vecH||={np.linalg.norm(vecH):.3e}")

            H = vech_to_sym(vecH, n_zeta)
            H = (H + H.T) / 2.0
            if not np.all(np.isfinite(H)):
                print("  [WARN] H contains NaN/Inf; sanitizing.")
                H = np.nan_to_num(H, nan=0.0, posinf=0.0, neginf=0.0)

            Hp = H - np.block([[Q, np.zeros((n_x, n_u))], [np.zeros((n_u, n_x)), R]])
            K, cond_huu, cond_huu_reg, eps_used, damping_applied, psd_clipped, min_eig_huu = compute_damped_gain_from_H(
                H, n_x, eps_base=damping_eps, cond_threshold=h_cond_threshold
            )
            print(
                f"  H_uu min_eig={min_eig_huu:.3e}, cond={cond_huu:.3e}, "
                f"reg_cond={cond_huu_reg:.3e}, eps={eps_used:.1e}, damping={damping_applied}, psd_clip={psd_clipped}"
            )

            Phi_accum = []
            Omega_accum = []
            hconverged = True
            print("  H update completed.")

        # Q-step from learner rollout (MATLAB-style learner trajectory, not expert replay)
        x = x_expert[0].copy() if len(x_expert) > 0 else np.random.randn(n_x) * 1e-2
        xx_rows = []
        qr_vals = []
        max_q_steps = 6000

        for _ in range(max_q_steps):
            u_curr_phys = -K @ x
            x_next = A_aug @ x + B_aug_phys @ u_curr_phys
            u_next_phys = -K @ x_next

            z_curr = np.concatenate([x, u_curr_phys])
            z_next = np.concatenate([x_next, u_next_phys])

            theta = -u_next_phys.T @ R @ u_next_phys + z_curr.T @ Hp @ z_curr - z_next.T @ Hp @ z_next
            xx_rows.append(get_vech_basis(x_next))
            qr_vals.append(theta)

            if len(xx_rows) >= n_q and np.linalg.matrix_rank(np.array(xx_rows)) >= n_q:
                break
            x = x_next

        x_next_vech = np.array(xx_rows, dtype=np.float64)
        theta_vec = np.array(qr_vals, dtype=np.float64)
        rank_xx = np.linalg.matrix_rank(x_next_vech) if len(x_next_vech) > 0 else 0
        print(f"  Q-step rank(xx)={rank_xx}/{n_q}, samples={len(xx_rows)}")

        if len(xx_rows) == 0:
            print("  [WARN] No Q-step samples collected; skipping Q update.")
        else:
            A_q = x_next_vech.T @ x_next_vech + q_ridge * np.eye(n_q)
            b_q = x_next_vech.T @ theta_vec
            try:
                vecQ = np.linalg.solve(A_q, b_q)
            except np.linalg.LinAlgError:
                vecQ, *_ = np.linalg.lstsq(A_q, b_q, rcond=None)

            if not np.all(np.isfinite(vecQ)):
                print("  [WARN] vecQ contains NaN/Inf; sanitizing.")
                vecQ = np.nan_to_num(vecQ, nan=0.0, posinf=0.0, neginf=0.0)
            print(f"  ||vecQ||={np.linalg.norm(vecQ):.3e}")

            Q = vech_to_sym(vecQ, n_x)
            Q = (Q + Q.T) / 2.0
            eigvals, eigvecs = np.linalg.eigh(Q)
            eigvals = np.maximum(eigvals, 1e-8)
            print(f"  Q min_eig(before clip)={np.min(np.linalg.eigvalsh(Q)):.3e}, after_clip={np.min(eigvals):.3e}")
            Q = eigvecs @ np.diag(eigvals) @ eigvecs.T
            Q = (Q + Q.T) / 2.0
            if not np.all(np.isfinite(Q)):
                print("  [WARN] Q contains NaN/Inf after PSD projection; sanitizing.")
                Q = np.nan_to_num(Q, nan=0.0, posinf=0.0, neginf=0.0)

            print("  Q update completed.")

        # Reset hconverged like MATLAB after a Q update cycle
        hconverged = False

        k_err = np.linalg.norm(K - K_target)
        K_error_history.append(k_err)
        print(f"  ||K - K_target|| = {k_err:.6f}")
        if k_err < 1e-2:
            print("Converged.")
            break

    save_path = os.path.join(file_dir, "IRL_gpt_Result.npz")
    np.savez(
        save_path,
        K_learned=K,
        Q_learned=Q,
        H_learned=H,
        K_target=K_target,
        K_err_history=np.array(K_error_history),
    )
    print(f"Saved results to {save_path}")

    fig = plt.figure(figsize=(6, 4))
    plt.semilogy(np.arange(1, len(K_error_history) + 1), K_error_history, "b-o")
    plt.xlabel("Iteration")
    plt.ylabel("||K - K_target||")
    plt.title("Inverse RL convergence (inverserl.m-style loop)")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plot_path = os.path.join(file_dir, "IRL_gpt_Convergence.png")
    fig.savefig(plot_path, dpi=150)
    print(f"Saved convergence plot to {plot_path}")


if __name__ == "__main__":
    main()
