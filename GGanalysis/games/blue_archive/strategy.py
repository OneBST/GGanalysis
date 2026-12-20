"""日服与国际服的两期招募。积分、里程、十连券和自付预算分别结算。"""

from bisect import bisect_right
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

import numpy as np
from scipy import sparse

from GGanalysis.distribution_1d import FiniteDist
from .gacha_model import CHARGE_TICKET_MILESTONES, PITY_3STAR_CHARGE, _charge_events, up_3star_charge

__all__ = ["ChargePlan", "charge_mixed_cost", "optimal_charge_strategy"]

_N = len(PITY_3STAR_CHARGE) - 1
_Action = Literal["switch", "single", "ticket", "ten"]
_ACTIONS = ("switch", "single", "ticket", "ten")


def _paid_schedule(mileage: int, tickets: int, ten_only: bool) -> np.ndarray:
    """最后一期只追一份。券优先，返回能抽到各位置所需的自付抽数。"""
    costs = np.zeros(_N + 1, dtype=int)
    i = 0
    while i < _N:
        step = 10 if tickets or ten_only else 1
        costs[i + 1:i + step + 1] = costs[i] + (0 if tickets else step)
        if tickets:
            tickets -= 1
        tickets += (bisect_right(CHARGE_TICKET_MILESTONES, mileage + i + step)
                    - bisect_right(CHARGE_TICKET_MILESTONES, mileage + i))
        i += step
    return costs


def charge_mixed_cost(item_pity: int = 0, *, mileage: int = 0, tickets: int = 0) -> FiniteDist:
    """只追本期一名三星 UP，优先用十连券，自付部分单抽，获得即停。

    Parameters
    ----------
    item_pity : int
        同类招募现有积分，0～199。
    mileage : int
        本期已有里程。此前里程所发的券不重复发放。
    tickets : int
        手上仍可使用的十连券张数，包含此前已领未用的里程券。

    Returns
    -------
    FiniteDist
        下标为新增自付抽数。券内命中按整张券结算，可在零自付时达成。
    """
    if mileage < 0 or tickets < 0:
        raise ValueError("里程和券数不能为负")
    dist = up_3star_charge(item_pity=item_pity)
    cost = _paid_schedule(mileage, tickets, False)
    return FiniteDist(np.bincount(cost[:len(dist)], weights=dist.dist))


@lru_cache(maxsize=24)
def _next_pool(tickets: int, ten_only: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """下期各初始积分、各实抽位置的获得概率和到停手为止的平均自付。"""
    cost = _paid_schedule(0, tickets, ten_only)
    survival = np.r_[1., np.cumprod(1 - PITY_3STAR_CHARGE[1:])]
    pos = np.arange(_N + 1)[:, None] + np.arange(_N)
    miss = survival[np.minimum(pos, _N)] / survival[:-1]
    # 只有此前所有位置都未命中，才支付这一轮的费用。
    paid = np.zeros_like(miss)
    paid[1:] = np.cumsum(miss[:-1] * np.diff(cost)[:, None], axis=0)
    return cost, 1 - miss, paid


@lru_cache(maxsize=1)
def _backward_steps() -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """前后两组状态分别为未持有和已持有本期目标。整批结束后才可决策。"""
    miss, hit = _charge_events()
    step = sparse.bmat([[miss, None], [hit, miss + hit]], format="csr")
    return step.T.tocsr(), (step ** 10).T.tocsr()


@dataclass(frozen=True)
class ChargePlan:
    """两期最优策略及给定起点的结果。

    first_action 为本期下一步。current_probability、next_probability、
    both_probability 分别为最终拥有本期、下期、两人同时拥有的概率。
    mean_current_paid、mean_next_paid 为各期平均新增自付抽数，不含十连券。
    """

    first_action: _Action
    current_probability: float
    next_probability: float
    both_probability: float
    mean_current_paid: float
    mean_next_paid: float
    _policy: dict[tuple[int, int], np.ndarray] = field(repr=False, compare=False)

    @property
    def mean_paid(self) -> float:
        """两期合计平均自付抽数。"""
        return self.mean_current_paid + self.mean_next_paid

    def action(self, item_pity: int, *, owned: bool = False, pulls: int = 0,
               tickets_used: int = 0) -> _Action:
        """按本期最新状态查询下一步。十连抽完再查，含十连内重置后重新累计的积分。

        Parameters
        ----------
        item_pity : int
            当前积分，0～199。
        owned : bool
            是否已经持有本期目标。
        pulls, tickets_used : int
            从创建策略起，本期累计新增实抽数、已使用十连券张数。用券一张计 10 抽。

        Returns
        -------
        str
            single 自付单抽，ticket 用券十连，ten 自付十连，switch 结束本期。
        """
        code = self._policy[pulls, tickets_used][int(owned), item_pity]
        return _ACTIONS[code]


def _prefer(option: np.ndarray, best: np.ndarray, weights: tuple[float, float] | None) -> np.ndarray:
    """按目标、次要收益、少付抽数、下期获得率依次打破平局，忽略浮点舍入差。"""
    current, upcoming, both, cost_a, cost_b = (option - best).T
    if weights is None:
        primary, secondary = both, current + upcoming
    else:
        primary, secondary = weights[0] * current + weights[1] * upcoming, both
    # 从最低优先级向上合并，只有高优先级持平时才沿用已作出的选择。
    better = upcoming > 1e-13
    for gain, tol in ((-cost_a - cost_b, 1e-11), (secondary, 1e-13), (primary, 1e-13)):
        better = (gain > tol) | ((np.abs(gain) <= tol) & better)
    return better


def optimal_charge_strategy(
    budget: int, item_pity: int = 0, *, mileage: int = 0, tickets: int = 0,
    expiring_tickets: int = 0, carry_tickets: bool = True, next_income: int = 0,
    second_pity: int | None = None, owned: bool = False,
    weights: tuple[float, float] | None = None, ten_only: bool = False,
) -> ChargePlan:
    """优化两期各一名三星 UP 的停手和用券时机。两池互不出对方，只计首份。

    Parameters
    ----------
    budget : int
        当前可自付的抽数，未用部分留到下期。
    item_pity, mileage : int
        本池已有积分、当期里程。积分范围 0～199。下期里程从零开始。
    tickets, expiring_tickets : int
        当前十连券总张数及其中下期前到期的张数，优先使用先到期的券。
    carry_tickets : bool
        默认本期新发及其余已有券下期仍能用。下期开始时券已全部失效则设为 False。
    next_income : int
        下期额外得到的自付抽数。
    second_pity : int or None
        默认同类池继承积分。不同类池填下期那一类已有的积分。
    owned : bool
        是否已持有本期目标。下期目标尚未持有。
    weights : tuple of float or None
        默认最大化两人集齐概率，同概率优先平均获得更多人。传入本期、下期的
        正权重时，改为最大化加权获得概率，同分优先集齐。再持平则优先节省
        自付抽数，最后优先提高下期获得率。
    ten_only : bool
        默认自付用单抽，十连券整张使用。True 限制两期均只十连。

    Returns
    -------
    ChargePlan
        起点的获得概率、期望自付和本期逐步决策。下期有券先用，无券按设定
        自付，取得下期目标即停。只优化三星目标，不计二星、重复和期末余券价值。
    """
    if min(budget, mileage, next_income, expiring_tickets, tickets - expiring_tickets) < 0:
        raise ValueError("抽数和券数不能为负，到期券数不能超过已有券数")
    if not 0 <= item_pity < _N or (second_pity is not None and not 0 <= second_pity < _N):
        raise ValueError("招募积分应在 0～199 之间")
    if weights is not None:
        if min(weights) <= 0:
            raise ValueError("两期权重都应为正")
        scale = max(weights)
        weights = weights[0] / scale, weights[1] / scale

    single, ten = _backward_steps()
    policy = {}
    # 只存下一抽、下一十连会用到的各层。其余状态由实抽数和用券张数唯一确定。
    layers = {}
    before = bisect_right(CHARGE_TICKET_MILESTONES, mileage)
    limit = budget + 10 * (tickets + len(CHARGE_TICKET_MILESTONES) - before)
    step = 10 if ten_only else 1
    for pulls in range(limit - limit % step, -1, -step):
        earned = bisect_right(CHARGE_TICKET_MILESTONES, mileage + pulls) - before
        layers[pulls] = {}
        for used in range(max(0, (pulls - budget + 9) // 10), min(tickets + earned, pulls // 10) + 1):
            left = budget - pulls + 10 * used
            stock = tickets + earned - used
            carry = min(stock, tickets + earned - expiring_tickets) if carry_tickets else 0
            cost, success, paid = _next_pool(carry, ten_only)
            k = np.searchsorted(cost, left + next_income, side="right") - 1
            idx = slice(None) if second_pity is None else second_pity
            # 各列为 P(A)、P(B)、P(AB)、本期自付、下期自付。先比较立即换期。
            best = np.zeros((2 * _N, 5))
            best[_N:, 0] = 1.
            best[:_N, 1] = best[_N:, 1] = best[_N:, 2] = success[k, idx]
            best[:_N, 4] = best[_N:, 4] = paid[k, idx]
            choice = np.zeros(2 * _N, dtype=np.uint8)

            # 三星目标下，自付单抽逐次决定可复现任意自付十连。
            moves = []
            if stock:
                moves.append((2, ten, 10, 1, 0))
            if left >= step and not (ten_only and stock):
                moves.append((3 if ten_only else 1, ten if ten_only else single, step, 0, step))
            for code, transition, size, coupon, price in moves:
                alt = transition @ layers[pulls + size][used + coupon]
                alt[:, 3] += price
                better = _prefer(alt, best, weights)
                best[better] = alt[better]
                choice[better] = code

            layers[pulls][used] = best
            policy[pulls, used] = choice.reshape(2, _N)
        layers.pop(pulls + 10, None)

    first = _ACTIONS[policy[0, 0][int(owned), item_pity]]
    result = layers[0][0][int(owned) * _N + item_pity]
    return ChargePlan(first, *map(float, result), policy)
