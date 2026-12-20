"""状态奖励、转移奖励和累计事件数分布。"""
from copy import deepcopy
from typing import Hashable, Literal, Mapping, Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from GGanalysis.state_distribution import StateDist, StateKernel
from .state_space import StateSpace
from .transition import MarkovTransition, prepare_event_matrices, validate_probability_vector, validate_steps

__all__ = ["group_mass", "StateRewards", "TransitionRewards", "event_count_state_dist"]

_VectorLike = Sequence[float] | np.ndarray
_MatrixLike = np.ndarray | sp.spmatrix | Sequence[Sequence[float]]
_EventInput = Sequence[_MatrixLike] | StateKernel


def group_mass(mass: np.ndarray | Sequence[float],
               labels: np.ndarray | Sequence[Hashable]) -> dict[Hashable, float]:
    """按同形状标签汇总有限非负质量，保留标签首次出现顺序。

    不要求总质量为 1，不归一化。每个位置只能有一个可哈希标签；重叠事件
    应分别使用掩码或 ``StateRewards`` 的不同奖励行表示。
    """
    values = np.asarray(mass, dtype=float)
    keys = np.asarray(labels, dtype=object)
    if values.shape != keys.shape:
        raise ValueError("mass and labels must have the same shape.")
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("mass must be finite and nonnegative.")
    result = {}
    for key, value in zip(keys.flat, values.flat):
        result[key] = result.get(key, 0.0) + float(value)
    return result


class StateRewards:
    """状态条件下的一步事件次数或奖励数量的期望。

    ``space`` 定义起点编号；``weights`` 将奖励名称映射到长度为 ``space.N``
    的有限非负向量。向量元素表示从该状态出发执行一步的期望奖励。
    事件可以重叠、奖励可以超过 1，因此不要求各奖励之和为 1。
    输入被复制；公开空间及权重返回副本，构造后无需维护失效缓存。

    可用于计算不同星级道具带来的抽数返还、兑换资源或额外奖励的期望。
    将各状态下的事件概率乘对应奖励量作为权重，再对抽前平稳分布加权，
    即得到长期每抽平均奖励；传入指定初态则得到下一抽的期望。
    """

    def __init__(self, space: StateSpace,
                 weights: Mapping[str, Sequence[float] | np.ndarray]) -> None:
        self._space = deepcopy(space)
        self._names = tuple(weights)
        if any(not isinstance(name, str) for name in self._names):
            raise TypeError("reward names must be strings.")
        rows = []
        for name in self._names:
            row = np.array(weights[name], dtype=float, copy=True)
            if row.shape != (space.N,) or not np.all(np.isfinite(row)) or np.any(row < 0):
                raise ValueError(f"reward {name!r} must have {space.N} finite nonnegative weights.")
            rows.append(row)
        self._weights = np.stack(rows) if rows else np.empty((0, space.N))

    @property
    def space(self) -> StateSpace:
        """奖励起点空间的副本。"""
        return deepcopy(self._space)

    @property
    def weights(self) -> dict[str, np.ndarray]:
        """各奖励权重的独立副本。"""
        return {name: row.copy() for name, row in zip(self._names, self._weights)}

    def expectation(self, distribution: Sequence[float] | np.ndarray,
                    *, atol: float = 1e-12) -> dict[str, float]:
        """给定归一化起点分布，返回各项一步期望，不修改或归一化输入。

        传入逐抽稳态分布时结果为长期每抽奖励率；事件指示量的结果为事件率。
        ``atol`` 是总概率为 1 的绝对检查容差。条件概率需另以相应事件率为分母，
        本方法不自动推断事件包含关系。
        """
        vector = validate_probability_vector(
            distribution, self._space.N, "distribution", normalized=True, atol=atol,
        )
        return dict(zip(self._names, map(float, self._weights @ vector)))


def event_count_state_dist(
    event_matrices: _EventInput, initial: Sequence[float] | np.ndarray, steps: int,
    *, strategy: Literal["step", "power"] = "step", method: str = "auto",
) -> StateDist:
    """计算固定步数的累计事件数量与结束状态联合分布。

    需预先按单步可能获得的数量 0、1、2、…、n 分别构造矩阵 K_r；每个元素
    表示从某隐状态出发，本步获得 r 件且转移到对应隐状态的联合概率。
    不可能的数量用零矩阵占位直到单步能获取的最高位置。
    递推时用各 K_r 传播状态概率，并将结果沿数量轴平移 r 后累加。
    默认逐步稀疏递推；power 策略复用矩阵多项式快速幂，在数量轴卷积、状态轴相乘。

    可用于计算固定抽数内获得道具的件数、棋盘行走中触发奖励的次数，
    或有限步内累计整数资源的分布。允许保底、模式切换等状态依赖和单步多件，
    并保留预算结束时的内部状态；累计量须为非负整数，未编码的历史不能影响规则。

    Parameters
    ----------
    event_matrices : sequence of matrices or StateKernel
        第 r 个矩阵 K_r[end, start] 表示本步计 r 次事件及状态转移的联合概率。
        可使用稀疏矩阵；所有 K_r 之和必须列归一化。核的累计轴解释为数量。
    initial : array_like
        归一化状态初态。
    steps : int
        非负执行次数，不是累计事件数量。
    strategy : {'step', 'power'}
        step 使用稀疏矩阵批量顺序传播；power 显式转为稠密 StateKernel 并快速幂。
        大状态空间不宜选择 power；不自动选择策略。
    method : {'auto', 'direct', 'fft'}
        power 策略的卷积方法，step 策略不执行卷积后端选择。

    Returns
    -------
    StateDist
        coeff[count, state]，边缘数量分布通过 marginal_cost() 获取。
    """
    validate_steps(steps)
    if strategy not in ("step", "power") or method not in ("auto", "direct", "fft"):
        raise ValueError("invalid strategy or convolution method.")
    matrices = event_matrices.coeff if isinstance(event_matrices, StateKernel) else event_matrices
    blocks = prepare_event_matrices(matrices)
    joint = validate_probability_vector(initial, blocks[0].shape[0], normalized=True, flatten=True)[None, :]
    if steps == 0:
        return StateDist(joint)
    if strategy == "power":
        kernel = StateKernel(np.stack([block.toarray() for block in blocks]))
        return kernel.apply_power(int(steps), StateDist(joint), method=method)
    active = [(r, block) for r, block in enumerate(blocks) if block.nnz]
    maximum = max(r for r, _ in active)
    for _ in range(steps):
        output = np.zeros((len(joint) + maximum, joint.shape[1]))
        for reward, block in active:
            output[reward:reward + len(joint)] += (block @ joint.T).T
        joint = output
    return StateDist(joint)


class TransitionRewards:
    """一个标量奖励的转移联合一阶、二阶矩，支持随机及非整数奖励。

    可用于计算固定抽数内资源返还、棋盘奖励或货币收益的累计均值和方差，
    衡量不同玩家收益的波动；配合 ChainAnalysis 还可分析长期每步平均收益
    及累计收益方差的增长率。只递推矩，不生成完整奖励分布；若仅需一步或
    长期平均奖励而不关心波动，可使用更简单的 StateRewards。

    Parameters
    ----------
    transition : MarkovTransition
        奖励对应的状态转移。
    first, second : matrix
        first[j,i]=E[R 1(next=j)|start=i]，second 使用 R**2。
        需提供真实联合矩，不可仅用一步均值平方代替随机奖励二阶矩。
        支持稀疏输入；矩阵和转移均被复制。
    """
    def __init__(self, transition: MarkovTransition, first: _MatrixLike, second: _MatrixLike) -> None:
        transition.validate()
        self._P = sp.csr_matrix(transition.P, dtype=float, copy=True)
        self._A = sp.csr_matrix(first, dtype=float, copy=True)
        self._B = sp.csr_matrix(second, dtype=float, copy=True)
        for matrix in (self._A, self._B):
            if matrix.shape != self._P.shape or not np.all(np.isfinite(matrix.data)):
                raise ValueError("reward moment matrices must match the finite transition.")
        if np.any(self._B.data < 0):
            raise ValueError("second moments must be nonnegative.")
        # 零概率边不能带奖励；联合矩的 Cauchy 不等式是必要条件。
        if ((self._A - self._A.multiply(self._P != 0)).nnz or
                (self._B - self._B.multiply(self._P != 0)).nnz or
                np.any((self._A.multiply(self._A) - self._P.multiply(self._B)).data > 1e-12)):
            raise ValueError("reward moments are inconsistent with transition probabilities.")

    @classmethod
    def from_events(cls, event_matrices: _EventInput) -> "TransitionRewards":
        """从计数事件矩阵 K_r 构造奖励 R=r 的一阶和二阶转移矩。"""
        matrices = event_matrices.coeff if isinstance(event_matrices, StateKernel) else event_matrices
        blocks = prepare_event_matrices(matrices)
        P = sum(blocks)
        return cls(MarkovTransition(StateSpace.from_shape([P.shape[0]]), P),
                   sum(r * block for r, block in enumerate(blocks)),
                   sum(r*r * block for r, block in enumerate(blocks)))

    def cumulative_moments(self, initial: _VectorLike, steps: int) -> tuple[float, float]:
        """返回固定非负步数的累计奖励 (均值, 方差)，包含全部 steps 步。

        初态归一化；只递推概率和矩，不构建完整奖励分布。奖励的条件分布
        由当前状态和下一状态确定，不额外依赖过去。
        """
        validate_steps(steps)
        p = validate_probability_vector(initial, self._P.shape[0], normalized=True, flatten=True)
        return self._propagate_moments(p, np.zeros_like(p), np.zeros_like(p), steps)

    def _propagate_moments(self, p: np.ndarray, m: np.ndarray, s: np.ndarray,
                           steps: int) -> tuple[float, float]:
        """从已有状态概率及各状态上的联合一、二阶矩继续传播。"""
        for _ in range(steps):
            p, m, s = (self._P @ p, self._P @ m + self._A @ p,
                       self._P @ s + 2 * (self._A @ m) + self._B @ p)
        mean = float(m.sum())
        variance = float(s.sum() - mean**2)
        if variance < -1e-10 * max(1, mean**2):
            raise RuntimeError("negative variance; check reward moments or numerical precision.")
        return mean, max(0.0, variance)

    def _long_run(self, classes: tuple[np.ndarray, ...], stationaries: tuple[np.ndarray, ...],
                  weights: np.ndarray) -> dict[str, np.ndarray | float]:
        """按闭合类求解奖励的泊松方程，再按各类的到达概率合并。"""
        means, variances = [], []
        for states, pi in zip(classes, stationaries):
            P = self._P[states][:, states]
            A, B = self._A[states][:, states], self._B[states][:, states]
            g = np.asarray(A.sum(axis=0)).ravel()
            mean = float(g @ pi)
            size = len(states)
            augmented = sp.bmat([[sp.eye(size) - P.T, np.ones((size, 1))],
                                 [pi[None, :], sp.csr_matrix((1, 1))]], format="csc")
            h = spla.spsolve(augmented, np.r_[g - mean, 0])[:size]
            # 鞅差 R-mean+h[next]-h[start] 的稳态二阶矩。
            edges = P.tocoo()
            delta = h[edges.row] - h[edges.col] - mean
            a = np.asarray(A[edges.row, edges.col]).ravel()
            b = np.asarray(B[edges.row, edges.col]).ravel()
            variance = float(pi[edges.col] @ (b + 2 * delta * a + delta**2 * edges.data))
            if variance < -1e-10:
                raise ValueError("reward moments produced a negative variance.")
            means.append(mean)
            variances.append(max(0.0, variance))  # 仅清除零附近的浮点误差。
        means = np.array(means)
        mean = float(weights @ means)
        return {"class_weights": weights, "mean_rates": means,
                "variance_rates": np.array(variances), "mean_rate": mean,
                "between_class_variance": float(weights @ (means - mean)**2)}
