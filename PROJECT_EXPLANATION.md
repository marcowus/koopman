# UR5 机器人控制项目详解：基于 Koopman 算子与逆强化学习

该项目利用 Koopman 算子理论 (Koopman Operator Theory) 和逆强化学习 (Inverse Reinforcement Learning, IRL) 技术，实现了对 UR5 机械臂的高级控制。该方法通过将非线性动力学系统提升到高维线性空间，结合线性二次型调节器 (LQR) 实现最优控制，并能够从专家演示中学习控制策略。

## 1. 项目概述 (Project Overview)

本项目的核心目标是解决复杂非线性系统（如 UR5 机械臂）的控制问题。传统的非线性控制方法通常较为复杂且难以保证全局最优性。Koopman 算子理论提供了一种全新的视角，将非线性系统映射到一个无穷维的线性空间中，从而可以使用成熟的线性控制理论（如 LQR）进行处理。此外，项目还包含逆强化学习模块，用于从专家数据中恢复最优控制权重和策略。

---

## 2. 数学原理 (Mathematical Principles)

### 2.1 Koopman 算子理论 (Koopman Operator Theory)

考虑一个离散时间的非线性动力系统：
$$ x_{k+1} = f(x_k, u_k) $$
其中 $x_k \in \mathbb{R}^n$ 是系统状态，$u_k \in \mathbb{R}^m$ 是控制输入。

Koopman 算子 $\mathcal{K}$ 是一个作用在观测函数空间上的无穷维线性算子。对于任意观测函数 $g: \mathbb{R}^n \to \mathbb{R}$，Koopman 算子定义为：
$$ \mathcal{K}g(x_k) = g(f(x_k, u_k)) = g(x_{k+1}) $$

为了在实际中应用，我们需要寻找一个有限维的不变子空间，或者使用深度学习来近似这个子空间。我们定义一个提升函数 (Lifting Function) $\Psi: \mathbb{R}^n \to \mathbb{R}^N$ ($N \gg n$)，使得提升后的状态 $z_k = \Psi(x_k)$ 遵循近似线性动力学：

$$ z_{k+1} \approx A z_k + B u_k $$

其中：
-   $z_k \in \mathbb{R}^N$ 是提升后的高维状态。
-   $A \in \mathbb{R}^{N \times N}$ 是系统矩阵。
-   $B \in \mathbb{R}^{N \times m}$ 是控制矩阵。

**神经网络实现 (Neural Network Implementation):**
在 `Learn_Koopman_with_Klinear_UR5_Torque_Fast.py` 中，使用神经网络来学习提升函数 $\Psi(x)$ 以及矩阵 $A$ 和 $B$。
-   **编码器 (Encoder)**: 网络将原始状态 $x$ 映射到提升状态 $z$。
    $$ z = \text{Encoder}(x) $$
    通常，$z$ 包含原始状态 $x$ 作为其一部分，即 $z = [x^T, \phi(x)^T]^T$。
-   **线性演化 (Linear Evolution)**:
    网络同时学习矩阵 $A$ 和 $B$（在代码中为 `lA` 和 `lB` 层）。
-   **损失函数 (Loss Function)**:
    为了训练网络，我们最小化多步预测误差 (K-step prediction error)：
    $$ L = \sum_{t=0}^{T-1} \| z_{t+1} - (A z_t + B u_t) \|^2 $$
    此外，可能还会引入特征值正则化项 (Eigenvalue Regularization) 以保证系统的稳定性：
    $$ L_{reg} = \lambda \sum_{i} \max(0, |\lambda_i(A)| - 1) $$

### 2.2 线性二次型调节器 (LQR Control)

一旦获得了线性模型 $(A, B)$，我们就可以设计最优控制器。LQR 的目标是找到一个控制律 $u_k$，使得以下无限视界代价函数 (Infinite Horizon Cost Function) 最小化：

$$ J = \sum_{k=0}^{\infty} (z_k^T Q z_k + u_k^T R u_k) $$

其中：
-   $Q \succeq 0$ 是状态代价矩阵 (State Cost Matrix)。
-   $R \succ 0$ 是控制代价矩阵 (Control Cost Matrix)。

最优控制律为线性状态反馈形式：
$$ u_k = -K z_k $$

其中 $K$ 是反馈增益矩阵。$K$ 可以通过求解离散代数黎卡提方程 (Discrete Algebraic Riccati Equation, DARE) 得到：
$$ P = A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A + Q $$
$$ K = (R + B^T P B)^{-1} B^T P A $$

### 2.3 逆强化学习 (Inverse Reinforcement Learning - IRL)

IRL 的目标是在已知系统动力学 $(A, B)$ 和专家演示轨迹 $\mathcal{D} = \{(x_t, u_t)\}$ 的情况下，反向推导出专家所优化的代价函数参数（主要是 $Q$ 矩阵）以及相应的最优控制增益 $K$。

本项目采用了基于 **对偶循环 (Dual-Loop)** 的迭代算法（参见 `IRL_aug.py` 和 `inverserl.m`）：

**1. 内层循环：策略评估 (Inner Loop: Policy Evaluation / H-step)**
给定当前的控制策略 $K$ 和代价参数 $Q, R$，我们需要估计值函数 (Value Function)。在线性二次型调节器问题中，值函数是二次型的。这里我们直接估计 Q-函数 (Action-Value Function) 的参数矩阵 $H$。
设 Q-函数为：
$$ Q(z, u) = \begin{bmatrix} z \\ u \end{bmatrix}^T H \begin{bmatrix} z \\ u \end{bmatrix} $$
根据贝尔曼方程 (Bellman Equation)：
$$ Q(z_k, u_k) = z_k^T Q z_k + u_k^T R u_k + V(z_{k+1}) $$
其中 $V(z_{k+1}) = Q(z_{k+1}, u_{k+1}^*)$，而在当前策略下 $u_{k+1}^* = -K z_{k+1}$。
通过收集专家轨迹数据，构造最小二乘问题求解 $H$ 矩阵，使得上述等式对所有样本尽可能成立。

**2. 策略更新 (Policy Update / K-step)**
根据估计出的 $H$ 矩阵，更新控制增益 $K$ 以最小化 Q-函数。
对于二次型 Q-函数，最优控制 $u^*$ 满足：
$$ \frac{\partial Q(z, u)}{\partial u} = 0 \implies 2 H_{uu} u + 2 H_{uz} z = 0 $$
$$ u = - H_{uu}^{-1} H_{uz} z $$
因此，新的控制增益为：
$$ K_{new} = H_{uu}^{-1} H_{uz} $$

**3. 外层循环：代价估计 (Outer Loop: Cost Estimation / Q-step)**
这一步旨在更新状态代价矩阵 $Q$，使得观测到的专家行为在该代价函数下是最优的。算法通过匹配贝尔曼残差或其他特征来调整 $Q$。在代码实现中，这通常涉及求解另一个最小二乘问题，试图找到一个 $Q$ 使得专家的状态-动作对与当前的 $H$ 和 $K$ 一致。

---

## 3. 代码结构与功能 (Code Structure)

*   **`UR5_env.py`**
    -   **功能**: 基于 PyBullet 的 UR5 机器人仿真环境。
    -   **细节**: 定义了机器人的物理参数、关节限制、动力学接口。提供了 `step` 函数用于执行控制指令（支持力矩控制 `torque` 和速度控制 `velocity`），以及 `get_state` 获取当前状态。
    -   **重要**: 包含 `get_inverse_dynamics` 方法，用于计算逆动力学力矩，这在某些控制策略中作为前馈项非常重要。

*   **`Learn_Koopman_with_Klinear_UR5_Torque_Fast.py`**
    -   **功能**: Koopman 算子的学习模块。
    -   **细节**:
        -   `Network` 类：定义了提升网络 $\Psi(x)$ 以及线性演化层 $A, B$。
        -   `Klinear_loss_vectorized`：实现了向量化的多步预测损失函数，用于高效训练。
        -   `train` 函数：数据加载、预处理、网络训练的主循环。

*   **`IRL_aug.py`**
    -   **功能**: 逆强化学习主程序。
    -   **细节**:
        -   `collect_expert_data`：利用已知的最优控制器（作为“专家”）在仿真环境中生成轨迹数据。
        -   `main` 函数：实现了上述的 IRL 双层循环算法。
            -   **H-step**: 利用最小二乘法估计 $H$ 矩阵。
            -   **K-update**: 根据 $H$ 更新 $K$。
            -   **Q-step**: 更新代价矩阵 $Q$。
        -   最终输出收敛的 $K$ 和 $Q$，并绘制误差收敛曲线。

*   **`inverserl.m`**
    -   **功能**: MATLAB 版本的 IRL 算法实现。
    -   **细节**: 提供了算法的原始逻辑参考，包括数据生成、H-step、K-update 和 Q-step 的具体矩阵运算实现。Python 版本 (`IRL_aug.py`) 很大程度上复现了该文件的逻辑。

---

## 4. 总结 (Summary)

本项目通过结合 Koopman 算子理论将非线性控制问题转化为线性控制问题，极大地简化了控制器设计。同时，引入逆强化学习使得系统能够从专家数据中自适应地学习控制目标，避免了手动调节代价函数权重的繁琐过程。这种框架特别适用于像机械臂这样具有复杂动力学的机器人系统。
