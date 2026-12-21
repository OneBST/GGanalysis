"""抽卡层：完整重置和当前条件分别传播，底层后续周期须独立同分布。"""
from typing import Callable, Union

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from GGanalysis.distribution_1d import FiniteDist, _conditional_wait, _geometric_sum, p2dist
from GGanalysis.markov.absorption import first_hitting_time
from GGanalysis.markov.transition import MarkovTransition
from GGanalysis.markov.state_space import StateSpace

__all__ = [
    'GachaLayer', 'PityLayer', 'BernoulliLayer', 'MarkovLayer',
    'DynamicProgrammingLayer', 'CouponCollectorLayer',
]

_Moments = tuple[float, float]
_Input = tuple[FiniteDist, FiniteDist] | None


def _sum_moments(count: _Moments, full: _Moments, first: _Moments,
                 zero: float = 0.) -> _Moments:
    """按全方差公式传播随机和。次数为零时，首次花费也不发生。"""
    if zero == 1:
        return 0., 0.
    mean, variance = count
    if mean == 1 and variance == 0:
        return first
    positive = 1-zero
    if zero:
        # 先条件于 N>0，最后与零花费分支混合。
        mean /= positive
        variance = max(0., variance/positive - zero*mean**2)
    cost = first[0] + (mean-1)*full[0]
    var = first[1] + (mean-1)*full[1] + variance*full[0]**2
    if not zero:
        return cost, var
    return positive*cost, positive*(var + zero*cost**2)


def _random_sum(count: FiniteDist, full: FiniteDist, first: FiniteDist) -> FiniteDist:
    """按次数混合首次条件花费与后续 IID 花费，保留未表示的质量。"""
    mean, variance = _sum_moments((count.exp, count.var), (full.exp, full.var),
                                  (first.exp, first.var), float(count[0]))
    values = np.zeros(1 + (len(first)-1) + max(0, len(count)-2)*(len(full)-1))
    values[0] = count[0]
    term = first
    for i in range(1, len(count)):
        if i > 1:
            term = term * full
        if count[i]:
            values[:len(term)] += count[i] * term.dist
    tail = count.tail_mass
    if first.tail_mass or full.tail_mass:
        # 至少一次底层花费落在表外。避免用 1-总和 消去微小尾部。
        missing = first.tail_mass or 0.
        tail = tail or 0.
        for weight in count.dist[1:]:
            tail += weight * missing
            missing += (1-missing) * (full.tail_mass or 0.)
    return FiniteDist(values, exp=mean, var=variance, tail_mass=tail)


class GachaLayer:
    """抽卡层的输出依次为完整重置分布和当前条件分布。"""
    def __init__(self) -> None:
        self.dist = FiniteDist([1])
        self.exp = 0
        self.var = 0

    def __call__(self, input: _Input = None, *args, **kwds) -> tuple[FiniteDist, FiniteDist]:
        return self._forward(input, True), self._forward(input, False, *args, **kwds)

    def _forward(self, input: _Input, full_mode: bool, *args, **kwds) -> FiniteDist:
        raise NotImplementedError

    def __str__(self) -> str:
        return "Gacha Layer\n"


class _RandomSumLayer(GachaLayer):
    """只需给出底层命中次数分布的抽卡层。"""
    def _count_dist(self, *args, **kwargs) -> FiniteDist:
        raise NotImplementedError

    def _count_moments(self, *args, **kwargs) -> tuple[float, float, float]:
        d = self._count_dist(*args, **kwargs)
        return d.exp, d.var, float(d[0])

    def _forward(self, input: _Input, full_mode: bool, *args, **kwargs) -> FiniteDist:
        count = self._count_dist(*args, **kwargs)
        if input is None:
            return count
        return _random_sum(count, input[0], input[0] if full_mode else input[1])


class PityLayer(_RandomSumLayer):
    """以保底表或等待分布定义底层命中次数。

    给定保底表时，从指定垫抽之后的下一次判定起算。
    给定等待分布时，按前若干次未命中计算条件分布。
    """
    def __init__(self, pity_info: Union[list, np.ndarray, FiniteDist]) -> None:
        super().__init__()
        if isinstance(pity_info, FiniteDist):
            self.pity_p = None
            self.dist = pity_info
        else:
            self.pity_p = np.array(pity_info, dtype=float, copy=True)
            self.dist = p2dist(self.pity_p)
        self.exp = self.dist.exp
        self.var = self.dist.var

    def __str__(self) -> str:
        return f"Pity Layer E={round(self.exp, 2)} V={round(self.var, 2)}"

    def _count_dist(self, item_pity: int = 0) -> FiniteDist:
        if self.pity_p is not None and 0 < item_pity < len(self.pity_p) - 1:
            # 切片首项仍是占位，避免用已下溢或提前封顶的生存概率做除数。
            return p2dist(self.pity_p[item_pity:])
        return _conditional_wait(self.dist, item_pity)


class BernoulliLayer(GachaLayer):
    """每次底层命中独立地以概率 p 成功。"""
    def __init__(self, p: float, e_error: float = 1e-8, max_dist_len: int = 100_000) -> None:
        super().__init__()
        self.p = p
        self.e_error = e_error
        self.max_dist_len = max_dist_len
        self.exp = 1/p
        self.var = (1-p)/p**2

    def __str__(self) -> str:
        return f"Bernoulli Layer E={round(self.exp, 2)} V={round(self.var, 2)}"

    def _count_moments(self) -> tuple[float, float, float]:
        return self.exp, self.var, 0.

    def _forward(self, input: _Input, full_mode: bool) -> FiniteDist:
        if input is None:
            if self.p == 1:
                return FiniteDist.delta(1)
            length = int(self.exp * 10)
            # 几何尾部的一阶矩为 P(N>n) * (n + E[N])。
            while (1-self.p)**length * (1 + length*self.p) >= self.e_error and length <= self.max_dist_len:
                length *= 2
            pmf = np.r_[0., self.p * (1-self.p)**np.arange(length)]
            return FiniteDist(pmf, exp=self.exp, var=self.var, tail_mass=(1-self.p)**length)
        return _geometric_sum(input[0], input[0] if full_mode else input[1],
                              [self.p], self.e_error, self.max_dist_len)


class MarkovLayer(_RandomSumLayer):
    """由马尔可夫首次返回分布构造抽卡层。

    Parameters
    ----------
    M : ndarray or MarkovTransition
        守恒的一步矩阵，编号 0 为目标及完整周期起点。一步可以代表一次
        高稀有度获得，实际抽数由前层组合；多轮组合仍要求周期独立。
    p_error : float or None
        首次命中剩余质量停止阈值；None 计算满 max_steps。
    max_steps : int
        最大转移步数；剩余质量保留为 FiniteDist.tail_mass，不归一化。
    """
    # 马尔科夫抽卡层,对于不能在有限次数内移动到目标态的情况采用截断的方法处理
    def __init__(self, M: np.ndarray | MarkovTransition, p_error=1e-8,
                 *, max_steps: int = 10000) -> None:
        super().__init__()
        # 输入矩阵中，零状态为末态
        self.transition = (M if isinstance(M, MarkovTransition)
                           else MarkovTransition(StateSpace.from_shape([M.shape[0]]), M))
        self.transition.validate()
        self.M = self.transition.P
        self.p_error = p_error
        self.max_steps = max_steps
        self.state_len = self.M.shape[0]
        self.dist = self._count_dist()
        self.exp = self.dist.exp
        self.var = self.dist.var
    def __str__(self) -> str:
        return f"Markov Layer E={round(self.exp, 2)} V={round(self.var, 2)}"
    # 通过转移矩阵计算分布
    def _count_dist(self, begin_pos: int = 0) -> FiniteDist:
        # 从一个位置开始的转移的分布情况
        initial = np.zeros(self.state_len)
        initial[begin_pos] = 1
        dist, remaining = first_hitting_time(
            self.transition, initial, [0] * self.transition.space.dims,
            self.max_steps, tail_tol=self.p_error,
        )
        if remaining == 0:
            return FiniteDist(dist, tail_mass=0.)
        mean, variance, _ = self._count_moments(begin_pos)
        return FiniteDist(dist, exp=mean, var=variance, tail_mass=remaining)

    def _count_moments(self, begin_pos: int = 0) -> tuple[float, float, float]:
        # 去掉进入目标的边，保留从目标出发的第一步（首次返回）。
        miss = sparse.csr_matrix(self.M.T, dtype=float, copy=True)
        miss.eliminate_zeros()
        reachable = sparse.csgraph.breadth_first_order(
            miss.T.tocsr(), 0, return_predecessors=False)
        miss.data[miss.indices == 0] = 0
        miss.eliminate_zeros()
        active = sparse.csgraph.breadth_first_order(miss, begin_pos, return_predecessors=False)
        if not np.all(np.isin(active, reachable)):
            return np.inf, np.nan, 0.
        # 只分解当前起点可达的子链，避免无关闭合类使方程奇异。
        q = miss[active][:, active]
        system = splu(sparse.eye(len(active), format='csc') - q.tocsc())
        mean = system.solve(np.ones(len(active)))
        # Var(T) = Q Var(T) + Var(E[T_next | next])，用中心化公式避免相消。
        row, col = q.nonzero()
        centered = np.bincount(row, weights=q.data*(mean[col] - (mean[row]-1))**2,
                               minlength=len(active))
        hit = np.asarray(sparse.csr_matrix(self.M)[[0], :].toarray()).ravel()[active]
        var = system.solve(centered + hit*(mean-1)**2)
        return float(mean[0]), float(var[0]), 0.


class DynamicProgrammingLayer(_RandomSumLayer):
    """由可带默认参数的 DP 函数给出次数分布，允许零次命中。"""
    def __init__(self, dp_function: Callable) -> None:
        super().__init__()
        self.dp_function = dp_function

    def __str__(self) -> str:
        return f"DP Layer {self.dp_function}"

    def _count_dist(self, *args, **kwargs) -> FiniteDist:
        values = self.dp_function(*args, **kwargs)
        return _conditional_wait(values, 0) if isinstance(values, FiniteDist) else FiniteDist(values)


class CouponCollectorLayer(GachaLayer):
    """等概率集齐。每次底层命中以 group_p 的概率获得组内物品，组内各类等概率。

    group_p 默认为 1。目标总种数含已有种类，组外结果不增加种数。
    """
    def __init__(self, item_types: int, target_types: int | None = None,
                 e_error: float = 1e-6, max_dist_len: int = 100_000, *, group_p: float = 1.) -> None:
        super().__init__()
        if not 0 < group_p <= 1:
            raise ValueError("group_p 应在 (0, 1] 内")
        self.group_p = group_p
        self.types = item_types
        self.target_types = target_types
        self.e_error = e_error
        self.max_dist_len = max_dist_len
        self.exp, self.var, _ = self._count_moments()

    def __str__(self) -> str:
        return f"Coupon Collector Layer E={round(self.exp, 2)} V={round(self.var, 2)}"

    def _stages(self, initial_types: int, target_types: int | None) -> list[float]:
        target = self.target_types if target_types is None else target_types
        if target is None:
            target = self.types
        if self.types <= 0 or not 0 <= initial_types <= self.types or not 0 <= target <= self.types:
            raise ValueError('已有种数和目标种数必须在 0 至总种数之间')
        return [self.group_p * (self.types-j) / self.types for j in range(initial_types, target)]

    def _count_moments(self, initial_types: int = 0,
                       target_types: int | None = None) -> tuple[float, float, float]:
        stages = self._stages(initial_types, target_types)
        return sum(1/p for p in stages), sum((1-p)/p**2 for p in stages), float(not stages)

    def _forward(self, input: _Input, full_mode: bool, initial_types: int = 0,
                 target_types: int | None = None) -> FiniteDist:
        stages = self._stages(initial_types, target_types)
        if input is None:
            full = first = FiniteDist.delta(1)
        else:
            full, first = input[0], input[0] if full_mode else input[1]
        return _geometric_sum(full, first, stages, self.e_error, self.max_dist_len)
