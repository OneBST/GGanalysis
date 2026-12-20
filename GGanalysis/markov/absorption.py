"""首次命中、闭合类与吸收概率。"""
from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property
from numbers import Real
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .rewards import StateRewards, TransitionRewards
from .state_space import Selector, StateSpace
from .stationary import stationary_solve
from .transition import MarkovTransition, validate_probability_vector

__all__ = ["first_hitting_time", "AbsorptionResult", "ChainAnalysis"]

_VectorLike = Sequence[float] | np.ndarray


def first_hitting_time(
    tm: MarkovTransition,
    init_dist: np.ndarray,
    hit_selector: Selector,
    steps: int,
    include_t0: bool = False,
    return_pos: bool = False,
    *,
    tail_tol: Optional[float] = None,
) -> Tuple[np.ndarray, float] | Tuple[np.ndarray, float, np.ndarray]:
    """
    计算指定初始分布下，首次到达 hit_selector 所定义吸收态的抽数分布。

    Parameters
    ----------
    tm : MarkovTransition
        马尔可夫转移算子。
    init_dist : np.ndarray
        长度为 tm.N 的初始概率分布向量。
    hit_selector
        定义吸收态的 selector，格式同 ``StateSpace.select_ids()``。
        例如 ``[0, None]`` 表示第一维取 0、第二维全选。
    steps : int
        最大转移步数。
    include_t0 : bool
        是否计入 t=0 的命中（初始分布落在吸收态的部分）。为 False 时，初始
        命中部分不会被删除，而是和其他初始概率一样先执行一步转移；这适合“刚从
        命中边界开始，计算下一次命中”的更新过程。
    return_pos : bool
        若为 True，额外返回 ``pos_after`` 矩阵：
        ``pos_after[t, k]`` = 在第 t 步命中时落在第 k 个吸收态的条件概率。
        默认为 False 以节省计算。
    tail_tol : float or None, optional
        非负且有限的剩余质量阈值。每次吸收命中质量后，若剩余质量不大于
        阈值则提前结束；默认 None 计算满 steps 步。启用 include_t0 时也
        检查零步吸收后的质量。提前结束只截短输出，不归一化或补全尾部；
        该阈值不保证尾部期望、方差的误差。

    Returns
    -------
    f : np.ndarray, shape (实际计算步数+1,)
        f[t] = P(首次在 t 步命中)。tail_tol=None 时长度固定为 steps+1。
    surv : float
        实际计算结束仍未命中的质量，可能包含以后命中和永不命中的质量。
    pos_after : np.ndarray, shape (实际计算步数+1, n_hit)
        命中时落在各吸收态的条件分布；仅 ``return_pos=True`` 时返回。
    """
    p = validate_probability_vector(init_dist, tm.N, "init_dist", flatten=True)
    if not isinstance(steps, (int, np.integer)) or steps < 0:
        raise ValueError("steps must be a non-negative integer.")
    if tail_tol is not None and (
        isinstance(tail_tol, (bool, np.bool_)) or not isinstance(tail_tol, Real)
        or not np.isfinite(tail_tol) or tail_tol < 0
    ):
        raise ValueError("tail_tol must be None or a finite nonnegative real number.")

    space = tm.space
    P = tm.P
    f = np.zeros(steps + 1, dtype=np.float64)

    # 不需要hit位置分布，走 compile_hit_and_clear 的 block accessor
    if not return_pos:
        hitter = space.compile_hit_and_clear(hit_selector)
        if include_t0:
            f[0] = hitter(p)
            if tail_tol is not None and p.sum() <= tail_tol:
                return f[:1].copy(), float(p.sum())
        for t in range(1, steps + 1):
            p = P @ p
            f[t] = hitter(p)
            if tail_tol is not None and p.sum() <= tail_tol:
                return f[:t + 1].copy(), float(p.sum())
        surv = float(p.sum())
        return f, surv

    # 需要返回逐位置分布
    hit_ids = space.select_ids(hit_selector)
    n_hit = len(hit_ids)

    pos_after = np.zeros((steps + 1, n_hit), dtype=np.float64)

    if include_t0:
        hit_vals = p[hit_ids]
        win_mass = float(hit_vals.sum())
        f[0] = win_mass
        if win_mass > 0:
            pos_after[0, :] = hit_vals / win_mass
        p[hit_ids] = 0.0
        if tail_tol is not None and p.sum() <= tail_tol:
            return f[:1].copy(), float(p.sum()), pos_after[:1].copy()

    for t in range(1, steps + 1):
        p = P @ p
        hit_vals = p[hit_ids]
        win_mass = float(hit_vals.sum())
        f[t] = win_mass
        if win_mass > 0:
            pos_after[t, :] = hit_vals / win_mass
        p[hit_ids] = 0.0
        if tail_tol is not None and p.sum() <= tail_tol:
            return f[:t + 1].copy(), float(p.sum()), pos_after[:t + 1].copy()

    surv = float(p.sum())
    return f, surv, pos_after


@dataclass(frozen=True)
class AbsorptionResult:
    """互斥目标的最终首次命中概率，以及永不命中其并集的概率。"""
    probabilities: dict[str, float]
    never_hit: float


class _TransientSystem:
    """固定继续状态的一次分解，同时服务不同初态和边界统计。"""
    def __init__(self, matrix: sp.csr_matrix, states: np.ndarray):
        self.states = states
        if len(states):
            self._factor = spla.splu(sp.eye(len(states), format="csc") - matrix[states][:, states].tocsc())

    def visits(self, initial: np.ndarray) -> np.ndarray:
        return self._factor.solve(initial[self.states]) if len(self.states) else np.empty(0)


class ChainAnalysis:
    """有限链的结构、最终吸收、长期平均及奖励分析。

    支持查询可达状态和闭合互通类，计算多目标竞争首次命中概率、永不命中概率、
    吸收前累计奖励期望，以及给定初态下的长期平均状态占用、奖励率和渐近方差增长率。

    以棋盘抽奖为例：“哪些格子能到达”对应可达状态，“哪些区域内部互通且进入后无法离开”
    对应闭合互通类；“先到大奖格还是惩罚格，各有多大概率”对应多目标竞争首次
    命中概率，“始终不到任何目标格的概率”对应永不命中概率。“到任一终点停止前，
    平均获得多少代币”对应吸收前累计奖励期望。游戏持续运行时，“长期各位置占用
    的步数比例”对应长期平均状态占用，“每步平均获得多少代币”对应奖励率，
    “累计收益的方差每步约增加多少”对应渐近方差增长率。结果考虑指定起点，
    各闭合类的奖励率和方差增长率分别计算，不默认所有起点的长期行为相同。

    Parameters
    ----------
    transition : MarkovTransition
        列为起点的守恒转移。构造时复制矩阵和空间，后续外部修改不影响分析。

    Notes
    -----
    结构由严格正概率边决定。只缓存最近一次继续状态划分的线性分解，
    不构造全状态对的访问次数矩阵；不同目标可能需要重新分解。
    """
    def __init__(self, transition: MarkovTransition) -> None:
        transition.validate()
        self._space = deepcopy(transition.space)
        self._P = sp.csr_matrix(transition.P, dtype=float, copy=True)
        self._P.eliminate_zeros()
        self._forward = self._P.T.tocsr()
        self._last_system = None

    @cached_property
    def _classes(self):
        count, labels = sp.csgraph.connected_components(self._forward, directed=True, connection="strong")
        edges = self._P.tocoo()
        outgoing = np.unique(labels[edges.col[labels[edges.row] != labels[edges.col]]])
        return tuple(np.flatnonzero(labels == label) for label in range(count)
                     if label not in outgoing)

    @property
    def closed_classes(self) -> tuple[np.ndarray, ...]:
        """各闭合互通类的状态编号副本，不包含临时互通类。"""
        return tuple(states.copy() for states in self._classes)

    @staticmethod
    def _reach(graph, states, stop=()):
        seen = np.zeros(graph.shape[0], dtype=bool)
        terminal = np.zeros_like(seen)
        terminal[list(stop)] = True
        pending = list(states)
        seen[pending] = True
        while pending:
            state = pending.pop()
            if terminal[state]:
                continue
            neighbors = graph.indices[graph.indptr[state]:graph.indptr[state + 1]]
            new = neighbors[~seen[neighbors]]
            seen[new] = True
            pending.extend(new.tolist())
        return np.flatnonzero(seen)

    def reachable_from(self, states: Sequence[int]) -> np.ndarray:
        """返回从给定状态编号可达的编号，包含起点自身。"""
        states = np.asarray(states, dtype=int)
        if np.any(states < 0) or np.any(states >= self._space.N):
            raise ValueError("state IDs out of bounds.")
        return self._reach(self._forward, states)

    def _system(self, states):
        if self._last_system is None or not np.array_equal(self._last_system.states, states):
            self._last_system = _TransientSystem(self._P, states)
        return self._last_system

    def _targets(self, targets: Mapping[str, Selector]):
        groups = {name: self._space.select_ids(selector) for name, selector in targets.items()}
        ids = np.concatenate(list(groups.values())) if groups else np.empty(0, dtype=int)
        if len(np.unique(ids)) != len(ids):
            raise ValueError("target groups must be disjoint.")
        return groups

    def _prepare_system(self, groups: Mapping[str, np.ndarray]) -> tuple[np.ndarray, _TransientSystem]:
        """显式返回目标并集和继续状态系统；缓存仅用于复用线性分解。"""
        targets = np.concatenate(list(groups.values())) if groups else np.empty(0, dtype=int)
        continuing = np.setdiff1d(self._reach(self._P, targets), targets)
        return targets, self._system(continuing)

    def _absorb(self, initial, groups):
        _, system = self._prepare_system(groups)
        continuing = system.states
        visits = system.visits(initial)
        probabilities = {
            name: float(initial[ids].sum() + (self._P[ids][:, continuing] @ visits).sum())
            for name, ids in groups.items()
        }
        return AbsorptionResult(probabilities, float(1 - sum(probabilities.values())))

    def absorption(self, initial: _VectorLike, targets: Mapping[str, Selector],
                   *, include_t0: bool = True) -> AbsorptionResult:
        """计算互斥目标的竞争首次吸收；未进入任何目标的概率为 never_hit。

        initial 为归一化初态；targets 将名称映射到 StateSpace 的 selector。
        include_t0=True 计入初始命中，False 先传播一步，可计算首次返回。
        不要求原目标是吸收态，不截断无限时间，也不归一化结果。
        """
        vector = validate_probability_vector(initial, self._space.N, normalized=True, flatten=True)
        if not include_t0:
            vector = self._P @ vector
        return self._absorb(vector, self._targets(targets))

    def _class_weights(self, initial):
        groups = {str(i): states for i, states in enumerate(self._classes)}
        return np.array(list(self._absorb(initial, groups).probabilities.values()))

    @cached_property
    def _stationaries(self):
        return tuple(stationary_solve(MarkovTransition(StateSpace.from_shape([len(states)]),
                                                      self._P[states][:, states]))
                     for states in self._classes)

    def long_run_state(self, initial: _VectorLike) -> np.ndarray:
        """给定归一化初态，返回长期平均占用比例；周期链不承诺逐步分布收敛。"""
        weights = self._class_weights(validate_probability_vector(initial, self._space.N, normalized=True, flatten=True))
        result = np.zeros(self._space.N)
        for weight, states, stationary in zip(weights, self._classes, self._stationaries):
            result[states] = weight * stationary
        return result

    def expected_reward_until(self, initial: _VectorLike, targets: Mapping[str, Selector], rewards: StateRewards,
                              *, include_t0: bool = True) -> dict[str, float]:
        """直到任意目标首次命中的累计一步奖励期望。

        奖励包含进入目标的最后一步；初始命中且 include_t0=True 时奖励为零。
        要求从该初态几乎必然终止。存在非终止路径时拒绝计算，不隐式改成
        成功条件期望或进入无望区域即终止的期望。
        """
        if rewards.space.shape != self._space.shape:
            raise ValueError("reward state space does not match the chain.")
        vector = validate_probability_vector(initial, self._space.N, normalized=True, flatten=True)
        prefix = rewards.expectation(vector) if not include_t0 else {}
        if not include_t0:
            vector = self._P @ vector
        groups = self._targets(targets)
        targets, system = self._prepare_system(groups)
        reached = self._reach(self._forward, np.flatnonzero(vector), stop=targets)
        # 用可达结构判断非终止，不把极小失败概率当作零。
        if len(np.setdiff1d(reached, np.union1d(targets, system.states))):
            raise ValueError("termination is not almost sure; specify an explicit failure target.")
        visits = system.visits(vector)
        return {name: float(row[system.states] @ visits) + prefix.get(name, 0.0)
                for name, row in rewards.weights.items()}

    def long_run_rewards(self, rewards: "TransitionRewards", initial: _VectorLike) -> dict[str, np.ndarray | float]:
        """返回各闭合类的平均奖励率、渐近方差增长率及进入权重。

        rewards 必须描述同一转移矩阵。between_class_variance 是各类平均率
        的混合方差，即 Var(累计奖励)/n**2 的极限；非零时不能用单一线性
        方差增长率描述整体波动。每类方差用泊松方程计算，允许周期类。
        """
        if rewards._P.shape != self._P.shape or (rewards._P - self._P).nnz:
            raise ValueError("rewards must describe the same transition matrix.")
        weights = self._class_weights(validate_probability_vector(initial, self._space.N, normalized=True, flatten=True))
        return rewards._long_run(self._classes, self._stationaries, weights)
