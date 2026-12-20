"""高低星联合保底。默认卷积长期目标间隔，精算时逐抽传递全部进度。"""

from functools import cached_property
from typing import Literal, Sequence

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import SuperLU, splu

from GGanalysis.basic_models import GachaModel
from GGanalysis.distribution_1d import FiniteDist
from GGanalysis.markov.priority_pity import PriorityPityChain, _waiting_dist
from GGanalysis.markov.transition import validate_steps

__all__ = ["JointPityModel"]

_MAX_STEPS = 100_000
_TAIL_TOL = 1e-15


def _outside_budget(pulls: int, mean: float | None = None,
                    variance: float | None = None) -> FiniteDist:
    """每抽最多获得一件，预算少于目标件数时全部质量都在表外。"""
    return FiniteDist(np.zeros(pulls + 1), trim_tail_zeros=False, tail_mass=1.,
                      exp=mean, var=variance)


def _arrival_dists(
    miss: sparse.csr_matrix, hit: sparse.csr_matrix, initial: np.ndarray,
    count: int, multi: bool, max_steps: int, tail_tol: float,
) -> FiniteDist | list[FiniteDist]:
    """第 k 列保留已获得 k 件的未完成质量。命中只改变列号，不丢失抽后状态。"""
    if count == 0:
        zero = FiniteDist.delta(0)
        return [zero] if multi else zero
    if count > max_steps:
        if not multi:
            return _outside_budget(max_steps)
        reached = _arrival_dists(miss, hit, initial, max_steps, True, max_steps, tail_tol)
        return reached + [_outside_budget(max_steps) for _ in range(count - max_steps)]
    if count == 1:
        hit_p = np.asarray(hit.sum(axis=0)).ravel()
        dist = _waiting_dist(miss, hit_p, initial, max_steps, tail_tol)
        return [FiniteDist.delta(0), dist] if multi else dist
    live = np.zeros((len(initial), count))
    live[:, 0] = initial
    pmf = [np.zeros(count) if multi else 0.]
    for _ in range(max_steps):
        earned = hit @ live
        pmf.append(earned.sum(axis=0) if multi else earned[:, -1].sum())
        live = miss @ live
        live[:, 1:] += earned[:, :-1]
        if tail_tol and live.sum() <= tail_tol:
            break
    if not multi:
        return FiniteDist(pmf, tail_mass=float(live.sum()), trim_tail_zeros=bool(tail_tol))
    tails = live.sum(axis=0).cumsum()
    return [FiniteDist.delta(0)] + [
        FiniteDist(p, tail_mass=float(tail), trim_tail_zeros=bool(tail_tol))
        for p, tail in zip(np.asarray(pmf).T, tails)
    ]


class _JointWaitingTime(GachaModel):
    """同一组逐抽转移的长期近似与联合等待时间。子类给出事件矩阵和起点。"""

    @property
    def _events(self) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
        raise NotImplementedError

    def _initial(self, item_pity: int, up_pity: int,
                 high_pity: int | Sequence[int] | None) -> np.ndarray:
        raise NotImplementedError

    @cached_property
    def _system(self) -> SuperLU:
        miss, _ = self._events
        return splu(sparse.eye(miss.shape[0], format="csc") - miss.T)

    def _moments(self, count: int, initial: np.ndarray) -> list[tuple[float, float]]:
        """从还缺 k−1 件的矩求还缺 k 件的矩，保留命中时的高星进度。"""
        _, hit = self._events
        solve = self._system.solve
        next_hit = hit.T
        first = second = np.zeros_like(initial)
        out = [(0., 0.)]
        for _ in range(count):
            first = solve(1 + next_hit @ first)
            second = solve(2 * first - 1 + next_hit @ second)
            mean = float(initial @ first)
            out.append((mean, max(0., float(initial @ second) - mean**2)))
        return out

    def _joint_start(self, item_pity: int, up_pity: int, high_pity: int | Sequence[int],
                     start: str) -> np.ndarray:
        if start == "after_target":
            if item_pity or up_pity or np.any(high_pity):
                raise ValueError("长期命中起点不能同时指定垫抽或 UP 保底")
            return self._initial(0, 0, None)
        if start != "zero":
            raise ValueError("start 应为 'zero' 或 'after_target'")
        return self._initial(item_pity, up_pity, high_pity)

    def joint_moments(self, item_num: int = 1, item_pity: int = 0, up_pity: int = 0, *,
                      high_pity: int | Sequence[int] = 0,
                      start: Literal["zero", "after_target"] = "zero") -> tuple[float, float]:
        """返回联合模型第 item_num 件的完整期望和方差，起点参数同 joint。"""
        validate_steps(item_num)
        if item_num == 0:
            return 0., 0.
        initial = self._joint_start(item_pity, up_pity, high_pity, start)
        return self._moments(item_num, initial)[-1]

    def joint(self, item_num: int = 1, multi_dist: bool = False, item_pity: int = 0,
              up_pity: int = 0, *, high_pity: int | Sequence[int] = 0,
              start: Literal["zero", "after_target"] = "zero",
              max_steps: int = _MAX_STEPS, tail_tol: float = _TAIL_TOL) -> FiniteDist | list[FiniteDist]:
        """逐抽精算第 item_num 件目标的累计抽数，跨次保留联合状态。

        默认从零进度开始。item_pity、high_pity 分别为当前低星、最高星进度。
        有多档高星时，high_pity 也可按优先级传入所有更高档进度。
        有 UP 组保底时，up_pity=1 表示下一件该星级物品必在 UP 组内。
        ``start="after_target"`` 从长期刚得到目标后的状态出发。

        返回 FiniteDist，multi_dist=True 返回第 0 至 item_num 件的分布列表。
        到总抽数 max_steps 或未完成质量不超过 tail_tol 时停止，tail_tol=0
        计算至指定步数。tail_mass 保留各自未达标质量，期望和方差不受截断影响。
        """
        validate_steps(item_num)
        validate_steps(max_steps)
        if not 0 <= tail_tol < 1:
            raise ValueError("tail_tol 应在 [0, 1) 内")
        if item_num == 0:
            zero = FiniteDist.delta(0)
            return [zero] if multi_dist else zero
        initial = self._joint_start(item_pity, up_pity, high_pity, start)
        moments = self._moments(item_num, initial)
        result = _arrival_dists(*self._events, initial, item_num, multi_dist, max_steps, tail_tol)
        if multi_dist:
            for dist, (mean, variance) in zip(result, moments):
                dist.exp, dist.var = mean, variance
        else:
            result.exp, result.var = moments[-1]
        return result

    def _interval(self, item_pity: int, up_pity: int) -> FiniteDist:
        initial = self._initial(item_pity, up_pity, None)
        dist = _arrival_dists(*self._events, initial, 1, False, _MAX_STEPS, _TAIL_TOL)
        dist.exp, dist.var = self._moments(1, initial)[1]
        return dist

    @cached_property
    def _steady_moments(self) -> tuple[float, float]:
        return self.joint_moments(start="after_target")

    @cached_property
    def _steady(self) -> FiniteDist:
        return self._interval(0, 0)

    def moments(self, item_num: int = 1, item_pity: int = 0,
                up_pity: int = 0) -> tuple[float, float]:
        """IID 近似下的总抽数期望和方差，条件只作用于首件。"""
        validate_steps(item_num)
        if item_num == 0:
            return 0., 0.
        m, v = self._steady_moments
        if not item_pity and not up_pity:
            return m * item_num, v * item_num
        a, b = self._moments(1, self._initial(item_pity, up_pity, None))[1]
        return a + m * (item_num - 1), b + v * (item_num - 1)

    def __call__(self, item_num: int = 1, multi_dist: bool = False,
                 item_pity: int = 0, up_pity: int = 0, *,
                 calc_pull: int | None = None) -> FiniteDist | list[FiniteDist]:
        """默认将长期相邻目标间隔视作 IID，返回第 item_num 件的总抽数分布。

        item_pity、up_pity 只影响首件。非零低星进度按该进度下的平稳状态起算。
        multi_dist=True 返回第 0 至 item_num 件的 FiniteDist 列表。
        单个间隔计算至未完成质量不超过 1e-15 或 100000 抽。
        calc_pull 限制输出抽数，未收录概率保存在 tail_mass。
        """
        validate_steps(item_num)
        # 原固定综合率模型的第二个位置参数为 calc_pull。
        if isinstance(multi_dist, (int, np.integer)) and not isinstance(multi_dist, bool):
            calc_pull, multi_dist = multi_dist, False
        zero = FiniteDist.delta(0)
        if item_num == 0:
            return [zero] if multi_dist else zero
        if calc_pull is not None:
            validate_steps(calc_pull)
            if item_num > calc_pull and not multi_dist:
                return _outside_budget(calc_pull, *self.moments(item_num, item_pity, up_pity))
        first = self._interval(item_pity, up_pity) if item_pity or up_pity else self._steady
        full = self._steady if item_num > 1 else first

        def output(dist: FiniteDist, n: int) -> FiniteDist:
            tail = dist.tail_mass or 0.
            p = dist.dist
            if calc_pull is not None:
                tail += float(p[calc_pull + 1:].sum())
                p = np.pad(p[:calc_pull + 1], (0, max(0, calc_pull + 1 - len(p))))
            return FiniteDist(p, trim_tail_zeros=False, tail_mass=tail,
                              exp=first.exp + (n - 1) * full.exp,
                              var=first.var + (n - 1) * full.var)

        if multi_dist:
            results = [zero]
            dist = first
            for n in range(1, item_num + 1):
                if calc_pull is not None and n > calc_pull:
                    results.append(_outside_budget(calc_pull, first.exp + (n - 1) * full.exp,
                                                   first.var + (n - 1) * full.var))
                    continue
                if n > 1:
                    dist = dist * full
                results.append(output(dist, n))
            return results
        if item_num == 1:
            return output(first, 1)
        dist = full ** item_num if first is full else first * full ** (item_num - 1)
        return output(dist, item_num)


class JointPityModel(_JointWaitingTime):
    """固定卡池的低星物品等待时间，支持长期 IID 近似与联合精算。

    Parameters
    ----------
    chain : PriorityPityChain
        星级优先级、保底表以及高星是否重置低星。建议用 extra_state=0。
    item_type : int
        目标星级在保底表列表中的下标，默认 1 表示第二档。
    target_share : float
        目标占该星级的比例。有 UP 组保底时，表示目标在 UP 组内的比例。
    up_rate : float or None
        该星级小保底进入 UP 组的概率。歪后下一件同星级必为 UP。
        无此机制时省略，所有同星级结果按 target_share 独立选取。

    Notes
    -----
    各初始进度下均须能最终抽到目标。组别抽签独立于星级进度。
    同星级非目标也重置该星级进度，其他 UP 同样清除组保底。
    高星是否重置低星进度由 chain 决定，高星不会清除低星 UP 组保底。
    """

    def __init__(self, chain: PriorityPityChain, item_type: int = 1, *,
                 target_share: float = 1., up_rate: float | None = None) -> None:
        if not 0 < target_share <= 1 or (up_rate is not None and not 0 <= up_rate <= 1):
            raise ValueError("目标份额应在 (0, 1]，UP 率应在 [0, 1]")
        self.chain = chain
        self.item_type = item_type
        self.target_share = target_share
        self.up_rate = up_rate

    def featured(self, rate: float, count: int, *, guarantee: bool = True
                 ) -> tuple["JointPityModel", "JointPityModel"]:
        """返回任意 UP、指定 UP 两个模型。rate 为组占比，组内 count 件等权。

        guarantee=True 表示歪后下一件同星级物品必为 UP，否则每次独立抽签。
        """
        if count < 1:
            raise ValueError("UP 数量须为正")
        share, up = (1., rate) if guarantee else (rate, None)
        return (JointPityModel(self.chain, self.item_type, target_share=share, up_rate=up),
                JointPityModel(self.chain, self.item_type, target_share=share / count, up_rate=up))

    @cached_property
    def _events(self) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
        other, low = self.chain._event_matrices(self.item_type)
        if low.nnz == 0:
            raise ValueError("该星级在所有保底状态下的概率均为零")
        q, u = self.target_share, self.up_rate
        if u is None:
            return (other, low) if q == 1 else (other + (1 - q) * low, q * low)
        # 行是抽后、列是抽前。两组状态依次是普通和下一件同星级必为 UP。
        miss = sparse.bmat([
            [other + u * (1 - q) * low, (1 - q) * low],
            [(1 - u) * low, other],
        ], format="csr")
        hit = sparse.bmat([
            [u * q * low, q * low],
            [None, sparse.csr_matrix(low.shape)],
        ], format="csr")
        miss.eliminate_zeros()
        hit.eliminate_zeros()
        return miss, hit

    def _initial(self, item_pity: int, up_pity: int,
                 high_pity: int | Sequence[int] | None) -> np.ndarray:
        validate_steps(item_pity)
        if up_pity not in (0, 1) or (up_pity and self.up_rate is None):
            raise ValueError("只有带 UP 组保底的模型可以传入 up_pity=1")
        chain, kind = self.chain, self.item_type
        pity = min(item_pity, chain.pity_state_list[kind] - 1)
        if high_pity is not None:
            state = [0] * chain.item_types
            if isinstance(high_pity, (int, np.integer)):
                state[0] = high_pity
            else:
                state[:kind] = high_pity
            state[kind] = pity
            start = chain.space.delta(state)
        elif not pity:
            # 星级序列与同星级内的抽签独立，目标命中后的星级状态与低星命中后相同。
            start = chain.post_hit_state(kind)
        else:
            # 只知道低星计数时，按观察到该计数的条件平稳分布混合高星进度。
            selector = [None] * chain.item_types
            selector[kind] = pity
            ids = chain.space.select_ids(selector)
            start = np.zeros(chain.space.N)
            start[ids] = chain.stationary_distribution[ids]
            if not start.sum():
                raise ValueError("该低星进度在平稳状态下不可达")
            start /= start.sum()
        if self.up_rate is None:
            return start
        grouped = np.zeros((2, len(start)))
        grouped[int(up_pity)] = start
        return grouped.ravel()
