from ntpath import join
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import random
from collections import OrderedDict
from copy import copy
import argparse
import os
from torch.utils.tensorboard import SummaryWriter
from scipy.io import loadmat, savemat

# =========================
# Utils
# =========================
def Obs(o):
    return o[7:]

# =========================
# Scaler
# =========================
class Scaler:
    def __init__(self, data, u_dim, eps=1e-6):
        flat_data = data.reshape(-1, data.shape[-1])
        u_data = flat_data[:, :u_dim]
        self.u_mean = np.mean(u_data, axis=0)
        self.u_std = np.std(u_data, axis=0)
        self.u_std = np.where(self.u_std < eps, 1.0, self.u_std)

        x_data = flat_data[:, u_dim:]
        self.x_mean = np.mean(x_data, axis=0)
        self.x_std = np.std(x_data, axis=0)
        self.x_std = np.where(self.x_std < eps, 1.0, self.x_std)
        self.u_dim = u_dim

    def transform(self, data):
        u = (data[..., :self.u_dim] - self.u_mean) / self.u_std
        x = (data[..., self.u_dim:] - self.x_mean) / self.x_std
        return np.concatenate([u, x], axis=-1)

# =========================
# Network
# =========================
def gaussian_init_(n_units, std=1):
    sampler = torch.distributions.Normal(torch.tensor([0.0]), torch.tensor([std / n_units]))
    return sampler.sample((n_units, n_units))[..., 0]

class Network(nn.Module):
    def __init__(self, encode_layers, Nkoopman, u_dim):
        super(Network, self).__init__()
        Layers = OrderedDict()
        for i in range(len(encode_layers) - 1):
            Layers[f"linear_{i}"] = nn.Linear(encode_layers[i], encode_layers[i + 1])
            if i != len(encode_layers) - 2:
                Layers[f"relu_{i}"] = nn.GELU()
        self.encode_net = nn.Sequential(Layers)
        self.Nkoopman = Nkoopman
        self.u_dim = u_dim

        self.lA = nn.Linear(Nkoopman, Nkoopman, bias=False)
        A = gaussian_init_(Nkoopman, std=1.0)
        U, _, V = torch.svd(A)
        self.lA.weight.data = torch.mm(U, V.t()) * 0.95
        self.lB = nn.Linear(u_dim, Nkoopman, bias=False)
        nn.init.normal_(self.lB.weight, mean=0.0, std=0.1)

    def encode(self, x):
        # x: (..., 12) -> return (..., Nkoopman)
        return torch.cat([x, self.encode_net(x)], dim=-1)

    def forward(self, x, u):
        # x: (Batch, Nkoopman), u: (Batch, u_dim)
        return F.linear(x, self.lA.weight) + F.linear(u, self.lB.weight)

# =========================
# Optimized Loss (Vectorized)
# =========================
def Klinear_loss_vectorized(data, net, mse_loss, u_dim, gamma, Nstate, all_loss):
    """
    Vectorized Koopman Linear Loss.
    data shape: (T, Batch, 18)
    """
    steps, batch_size, _ = data.shape
    device = next(net.parameters()).device
    data = torch.as_tensor(data, dtype=torch.float64, device=device)

    # Initial lifted state z0: (Batch, Nkoopman)
    z = net.encode(data[0, :, u_dim:])
    
    A = net.lA.weight # (Nkoopman, Nkoopman)
    B = net.lB.weight # (Nkoopman, u_dim)
    
    # Store all predicted lifted states
    zs = [z]
    
    # We still need a loop for the recurrence z_{k+1} = A z_k + B u_k
    # BUT we do it with optimized F.linear calls.
    # The bottleneck is often the Python-side orchestration.
    for i in range(steps - 1):
        u_i = data[i, :, :u_dim] # Current control u_k (Note: index matches z_k)
        # z_{k+1} = A@z_k + B@u_k
        z = F.linear(z, A) + F.linear(u_i, B)
        zs.append(z)
        
    z_pred = torch.stack(zs[1:], dim=0) # (T-1, Batch, Nkoopman)
    
    # Target states/lifted states
    if all_loss:
        # Predict all Koopman states
        z_target = net.encode(data[1:, :, u_dim:]) # (T-1, Batch, Nkoopman)
        diff = z_pred - z_target
    else:
        # Predict only physical states
        x_target = data[1:, :, u_dim:] # (T-1, Batch, 12)
        diff = z_pred[:, :, :Nstate] - x_target

    # Discount factor
    discounts = (gamma ** torch.arange(steps - 1, device=device, dtype=torch.float64)).view(-1, 1, 1)
    
    # Weighted MSE
    squared_error = (diff ** 2) * discounts
    loss = squared_error.mean()
    
    return loss

def Eig_loss(net):
    A = net.lA.weight
    eig = torch.linalg.eigvals(A).abs()
    return torch.clamp(eig - 1.0, min=0.0).sum()

# =========================
# TRAIN
# =========================
def train(env_name, train_steps=300000, suffix="", all_loss=1,
          encode_dim=20, layer_depth=4, e_loss=0, gamma=0.99,
          data_dir="./Data/Data_simulation/Trajectory_Data"):

    np.random.seed(98)
    u_dim = 6
    Ksteps = 64  # Vectorized mode handles longer steps better, but let's keep it reasonable
    Kbatch_size = 128 # Significantly increased batch size

    import glob
    # data_dir is passed as argument now
    
    files = glob.glob(os.path.join(data_dir, "**", "*SimData.mat"), recursive=True)
    
    if not files:
        raise FileNotFoundError(f"No .mat files found in {data_dir}")

    list_traj_data = []
    print(f"[DATA] Found {len(files)} trajectory files in {data_dir}")
    
    for fpath in files:
        try:
            mat = loadmat(fpath)
            if 'controls_u' not in mat or 'states_KoopmanU' not in mat: continue
            u = mat['controls_u']
            x = mat['states_KoopmanU']
            
            # [MODIFIED] Threshold lowered from 2000 to 70 (for Ksteps=64)
            if u.shape[0] < 70: continue
            
            min_T = min(u.shape[0], x.shape[0])
            traj_data = np.concatenate([u[:min_T], x[:min_T]], axis=-1)
            list_traj_data.append(traj_data)
        except: continue

    # [MODIFIED] List based handling
    if not list_traj_data:
        raise ValueError("No valid data loaded!")

    traj_total = len(list_traj_data)
    perm = np.random.permutation(traj_total)
    n_test = max(1, int(traj_total * 0.1))
    
    # Split lists
    test_idx = perm[:n_test]
    train_idx = perm[n_test:]
    
    raw_train_data = [list_traj_data[i] for i in train_idx]
    raw_test_data  = [list_traj_data[i] for i in test_idx]

    # Normalize
    # Concatenate for scaler fitting
    scaler = Scaler(np.concatenate(raw_train_data, axis=0), u_dim=u_dim)
    
    # Transform
    Ktrain_data = [scaler.transform(d) for d in raw_train_data]
    Ktest_data  = [scaler.transform(d) for d in raw_test_data]

    def sample_windows(data_list, win_len, batch):
        batch_windows = []
        n_traj = len(data_list)
        for _ in range(batch):
            k = np.random.randint(n_traj)
            traj = data_list[k]
            T_traj = traj.shape[0]
            
            max_start = T_traj - win_len - 1
            if max_start < 0: s0 = 0
            else: s0 = np.random.randint(0, max_start + 1)
            
            batch_windows.append(traj[s0 : s0 + win_len + 1])
            
        return np.stack(batch_windows, axis=1) # (Time, Batch, Dim)

    in_dim = Ktrain_data[0].shape[-1] - u_dim
    Nstate = in_dim
    layers = [in_dim] + [128] * layer_depth + [encode_dim]
    Nkoopman = in_dim + encode_dim

    net = Network(layers, Nkoopman, u_dim).double()
    if torch.cuda.is_available(): net.cuda()
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4) # Slightly lower LR for larger batch

    subsuffix = suffix + f"Fast_KK_{env_name}_Torque_layer{layer_depth}_edim{encode_dim}"
    writer = SummaryWriter(log_dir="Data/" + subsuffix)
    best_loss = 1e9

    print(f"Start Optimized Training: {subsuffix} | Batch: {Kbatch_size}")

    for i in range(train_steps):
        X = sample_windows(Ktrain_data, Ksteps, Kbatch_size)
        Kloss = Klinear_loss_vectorized(X, net, nn.MSELoss(), u_dim, gamma, Nstate, all_loss)
        Eloss = Eig_loss(net)
        loss = Kloss + (Eloss if e_loss else 0.0)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0) # [NEW] Gradient Clipping
        optimizer.step()

        if (i + 1) % 100 == 0:
            writer.add_scalar("Train/Kloss", Kloss.item(), i)
            print(f"[{i+1}] Kloss={Kloss.item():.6f} | Total={loss.item():.6f}")
            if Kloss.item() < best_loss:
                best_loss = Kloss.item()
                torch.save({"model": net.state_dict(), "layer": layers, "u_mean": scaler.u_mean, "u_std": scaler.u_std, "x_mean": scaler.x_mean, "x_std": scaler.x_std}, f"Data/{subsuffix}.pth")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="UR5")
    parser.add_argument("--suffix", type=str, default="")
    parser.add_argument("--all_loss", type=int, default=1)
    parser.add_argument("--eloss", type=int, default=0)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--encode_dim", type=int, default=20)
    parser.add_argument("--layer_depth", type=int, default=4)
    parser.add_argument("--train_steps", type=int, default=300000)
    # [NEW] Data Directory Argument
    parser.add_argument("--data_dir", type=str, 
                        default="../../Data/Data_simulation/Trajectory_Data",
                        help="Path to folder containing .mat trajectory files")
    
    args = parser.parse_args()
    train(args.env, train_steps=args.train_steps, suffix=args.suffix, 
          all_loss=args.all_loss, encode_dim=args.encode_dim, 
          layer_depth=args.layer_depth, e_loss=args.eloss, 
          gamma=args.gamma, data_dir=args.data_dir)

if __name__ == "__main__":
    main()
