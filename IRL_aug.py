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




def compute_damped_gain_from_H(H, n_x, eps_base=1e-6, cond_threshold=1e8, max_tries=6):
    """Compute K from H blocks with adaptive damping and PSD clipping on H_uu."""
    H_uu = (H[n_x:, n_x:] + H[n_x:, n_x:].T) / 2.0
    H_ux = H[n_x:, :n_x]

    eigvals, eigvecs = np.linalg.eigh(H_uu)
    clipped = bool(np.any(eigvals < eps_base))
    if clipped:
        eigvals = np.maximum(eigvals, eps_base)
        H_uu = eigvecs @ np.diag(eigvals) @ eigvecs.T
        H_uu = (H_uu + H_uu.T) / 2.0

    cond_uu = np.linalg.cond(H_uu)
    eps_used = eps_base
    damping_applied = clipped or cond_uu > cond_threshold

    H_uu_reg = H_uu + eps_used * np.eye(H_uu.shape[0])
    while np.linalg.cond(H_uu_reg) > cond_threshold and max_tries > 0:
        eps_used *= 10.0
        H_uu_reg = H_uu + eps_used * np.eye(H_uu.shape[0])
        max_tries -= 1
        damping_applied = True

    K = np.linalg.solve(H_uu_reg, H_ux)
    return K, np.linalg.cond(H_uu), np.linalg.cond(H_uu_reg), eps_used, damping_applied, clipped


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

        u = -K_target @ x_aug + np.random.normal(0, 0.10, 6)
        u_pb = np.clip(u * us + um, -env.torque_limits, env.torque_limits)
        nxt = env.step(u_pb, mode="torque")
        if isinstance(nxt, tuple):
            nxt = nxt[0]

        z_nxt = Psi_o(np.concatenate([nxt[:3], nxt[7:]]), net, xm, xs, device)
        z_ref_nxt = Psi_o(states_des[k + 1, :15], net, xm, xs, device)
        err_nxt = z_nxt - z_ref_nxt
        integral_nxt = integral_error + err_nxt[:6] * dt
        x_aug_nxt = np.concatenate([err_nxt, integral_nxt])

        buffer.append((x_aug, u, x_aug_nxt))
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

    x_batch = np.array([b[0] for b in expert_buffer])
    u_batch = np.array([b[1] for b in expert_buffer])
    x_next_batch = np.array([b[2] for b in expert_buffer])

    # Expert next action for H-step (inverserl.m style z_{k+1} uses expert behavior)
    u_next_expert_batch = np.vstack([u_batch[1:], -K_target @ x_next_batch[-1]])

    x_next_vech = np.array([get_vech_basis(xn) for xn in x_next_batch])

    K_error_history = []
    damping_eps = 1e-6
    h_cond_threshold = 1e8

    max_iters = 25
    for it in range(max_iters):
        print(f"\nIteration {it + 1}/{max_iters}")

        # H-step (inverserl.m style Bellman linear regression on expert data)
        z_batch = np.hstack([x_batch, u_batch])
        z_next_expert_batch = np.hstack([x_next_batch, u_next_expert_batch])
        Phi = np.array([
            get_vech_basis(z) - get_vech_basis(z_next)
            for z, z_next in zip(z_batch, z_next_expert_batch)
        ])
        Omega = np.einsum("bi,ij,bj->b", x_batch, Q, x_batch) + np.einsum("bi,ij,bj->b", u_batch, R, u_batch)
        rank_phi = np.linalg.matrix_rank(Phi)
        svals_phi = np.linalg.svd(Phi, compute_uv=False)
        min_sv_phi = float(svals_phi[-1]) if svals_phi.size else 0.0
        cond_phi = float(svals_phi[0] / max(min_sv_phi, 1e-12)) if svals_phi.size else np.inf
        print(f"  H-step rank(Phi)={rank_phi}/{n_h}, min_sv={min_sv_phi:.3e}, cond~={cond_phi:.3e}")

        vecH, *_ = np.linalg.lstsq(Phi, Omega, rcond=None)
        H = vech_to_sym(vecH, n_zeta)
        Hp = H - np.block([[Q, np.zeros((n_x, n_u))], [np.zeros((n_u, n_x)), R]])

        K, cond_huu, cond_huu_reg, eps_used, damping_applied, psd_clipped = compute_damped_gain_from_H(
            H, n_x, eps_base=damping_eps, cond_threshold=h_cond_threshold
        )
        print(
            f"  H_uu cond={cond_huu:.3e}, reg_cond={cond_huu_reg:.3e}, "
            f"eps={eps_used:.1e}, damping={damping_applied}, psd_clip={psd_clipped}"
        )
        print("  H update completed.")

        # Q-step (inverserl.m theta regression)
        u_curr_batch = -(K @ x_batch.T).T
        u_next_batch = -(K @ x_next_batch.T).T

        z_curr_batch = np.hstack([x_batch, u_curr_batch])
        z_next_batch = np.hstack([x_next_batch, u_next_batch])

        theta = (
            -np.einsum("bi,ij,bj->b", u_next_batch, R, u_next_batch)
            + np.einsum("bi,ij,bj->b", z_curr_batch, Hp, z_curr_batch)
            - np.einsum("bi,ij,bj->b", z_next_batch, Hp, z_next_batch)
        )

        rank_xx = np.linalg.matrix_rank(x_next_vech)
        print(f"  Q-step rank(xx)={rank_xx}/{n_q}")
        vecQ, *_ = np.linalg.lstsq(x_next_vech, theta, rcond=None)
        Q = vech_to_sym(vecQ, n_x)
        Q = (Q + Q.T) / 2.0
        eigvals, eigvecs = np.linalg.eigh(Q)
        eigvals = np.maximum(eigvals, 1e-8)
        Q = eigvecs @ np.diag(eigvals) @ eigvecs.T
        print("  Q update completed.")

        k_err = np.linalg.norm(K - K_target)
        K_error_history.append(k_err)
        print(f"  ||K - K_target|| = {k_err:.6f}")
        if k_err < 1e-2:
            print("Converged.")
            break

    save_path = os.path.join(file_dir, "IRL_DualLoop_Result.npz")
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
    plot_path = os.path.join(file_dir, "IRL_Convergence.png")
    fig.savefig(plot_path, dpi=150)
    print(f"Saved convergence plot to {plot_path}")


if __name__ == "__main__":
    main()
