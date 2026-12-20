"""角色活动唤取的回音频段兑换。按单抽推进五星、四星和实际余波珊瑚余额。"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterator, Literal

import numpy as np

from .gacha_model import UP_5STAR_RATE, common_4star

__all__ = ["CoralPlan", "optimal_coral_strategy"]

_PULL = 8
_BAND = 360
_LIMIT = 2
_FIVE, _FOUR = 15, 3
_MAX_FIVE, _MAX_FOUR = 40, 8
_OFF_BONUS = 30

# 抽取转移同时传播两期成本、各期抽数与兑换数、保底的跨期价值。
_NET, _DRAWS, _BUYS, _NEXT_DRAWS, _NEXT_BUYS, _CARRY = range(6)
_FIELDS = _CARRY + 1
_H, _L = common_4star.chain.pity_state_list


@dataclass(frozen=True)
class CoralPlan:
    """最优操作及成本，金额以余波珊瑚计。下期各项均已乘以追抽概率。

    action 为 pull（单抽后重算）、exchange（兑换剩余份数）或 done（已完成）。
    exchange_now 为现在兑换的份数。pull_cost、exchange_cost 分别为先抽一发再最优
    行动、直接换齐后进入下期的两期净成本。不具备对应选项时为 None。
    net_cost 为最优策略下两期合计的平均净消耗。current_pulls、current_exchanges、
    next_pulls、next_exchanges 是各期平均抽数与兑换数。carry_value 是按最优策略
    结束本期后，相比保留相同余额但清空全部保底，下期平均能节省的珊瑚。
    """

    action: Literal["pull", "exchange", "done"]
    exchange_now: int
    pull_cost: float | None
    exchange_cost: float | None
    net_cost: float
    current_pulls: float
    current_exchanges: float
    next_pulls: float
    next_exchanges: float
    carry_value: float

    @property
    def mean_refund(self) -> float:
        """两期从抽卡中获得的平均余波珊瑚。"""
        return (_PULL * (self.current_pulls + self.next_pulls)
                + _BAND * (self.current_exchanges + self.next_exchanges) - self.net_cost)


@lru_cache(maxsize=1)
def _rates() -> tuple[np.ndarray, np.ndarray]:
    """复用联合保底链已扣除高星占位的五星、四星绝对概率。"""
    chain = common_4star.chain
    high, low = (np.asarray(chain.hit_matrix(i).sum(axis=0)).reshape(_H, _L) for i in (0, 1))
    return high[:, 0], low


def _refund(row: np.ndarray, gain: int, extra: int = 0, maxed: float = 0.) -> np.ndarray:
    """先按实际返还数移动余额，再对分支取期望。超过可兑换上限的返还仍冲抵成本。"""
    idx = np.arange(len(row)) + gain
    result = row.take(idx, axis=0, mode="clip")
    if maxed:
        result *= 1 - maxed
        result += maxed * row.take(idx + extra, axis=0, mode="clip")
    result[:, _NET] -= gain + maxed * extra
    return result


def _rows(need: int, owned: bool, limit: int, coral: int, future: np.ndarray,
          maxed_four: float, maxed_standard: float
          ) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """从缺一份推到缺 need 份，逐行给出大保底、五星进度、最优结果和先抽成本。"""
    high, low = _rates()
    # 仅兑换时扣减余额，抽卡按等价成本记账。足够换完两期后更多余额不再影响决策。
    cap = future.shape[3] - 1 + _BAND * min(limit, need - int(not owned))
    balance = np.arange(min(coral, cap), cap + 1)
    next_low = np.minimum(np.arange(_L) + 1, _L - 1)
    reset = future[0, 0, 0].take(balance, axis=0, mode="clip")

    for missing in range(1, need + 1):
        price = missing * _BAND
        # 部分兑换可以推迟到最后一次自然出货后，兑换不消耗保底，也不产生返还。
        can_buy = missing <= limit and (owned or missing < need)
        first = int(np.searchsorted(balance, price)) if can_buy else len(balance)
        win = _refund(reset, _FIVE)
        for guaranteed in (1, 0):
            if guaranteed:
                gold = win
            else:
                lose = _refund(reset, _FIVE + _OFF_BONUS, _MAX_FIVE - _FIVE, maxed_standard)
                gold = UP_5STAR_RATE * win + (1 - UP_5STAR_RATE) * lose

            # 五星重置两项进度。歪五星转入已求好的大保底零水位。
            row = np.zeros((_L, len(balance), _FIELDS))
            for h in range(_H - 1, -1, -1):
                p = high[h]
                q = low[h, :, None, None]
                purple = _refund(row[0], _FOUR, _MAX_FOUR - _FOUR, maxed_four)
                row = p * gold + q * purple + (1 - p - q) * row[next_low]
                row[..., _NET] += _PULL
                row[..., _DRAWS] += 1
                if missing == need:
                    pull_cost = row[:, 0, _NET].copy()
                if first < len(balance):
                    end = future[guaranteed, h].take(balance[first:] - price, axis=1, mode="clip")
                    end[..., _NET] += price
                    end[..., _BUYS] += missing
                    buy = end[..., _NET] <= row[:, first:, _NET] + 1e-11
                    np.copyto(row[:, first:], end, where=buy[..., None])
                if missing == need:
                    yield guaranteed, h, row, pull_cost
            reset = row[0]


@lru_cache(maxsize=2)
def _future(item_num: int, maxed_four: float, maxed_standard: float) -> np.ndarray:
    """新角色必须先自然获得一份。将下期起始价值按三项进度及余额列表。"""
    cap = _BAND * min(_LIMIT, max(0, item_num - 1))
    table = np.zeros((2, _H, _L, cap + 1, _FIELDS))
    if item_num:
        terminal = np.zeros((2, _H, _L, 1, _FIELDS))
        for g, h, row, _ in _rows(item_num, False, _LIMIT, 0, terminal, maxed_four, maxed_standard):
            table[g, h, ..., _NET] = row[..., _NET]
            table[g, h, ..., _NEXT_DRAWS] = row[..., _DRAWS]
            table[g, h, ..., _NEXT_BUYS] = row[..., _BUYS]
        # 相同余额下，比较带入已有进度和清空保底的下期成本。
        table[..., _CARRY] = table[0, 0, 0, :, _NET] - table[..., _NET]
    return table


def optimal_coral_strategy(
    coral: int, item_num: int = 1, *, item_pity: int = 0, up_pity: int = 0,
    four_star_pity: int = 0, owned: bool = True, exchange_limit: int = _LIMIT,
    next_item_num: int = 1, next_probability: float = 1.,
    maxed_four_star_rate: float = 0., maxed_standard_rate: float = 0.,
) -> CoralPlan:
    """最小化本期补齐及以后追一名新 UP 的期望净消耗。一次决策后按实际结果重算。

    Parameters
    ----------
    coral : int
        当前余波珊瑚余额。假设另有充足的抽卡资源，每抽按 8 枚珊瑚计价。
        珊瑚优先留给兑换，实际返还逐抽入账。期末剩余珊瑚按原值保留。
    item_num : int
        本期还需的份数。默认已拥有，补一份。
    item_pity, up_pity, four_star_pity : int
        五星垫抽 0～78、五星大保底标记 0 或 1、四星垫抽 0～9。三项同类跨期继承。
    owned : bool
        本期角色是否已拥有。未拥有时须先自然获得首份，计入 item_num。
    exchange_limit : int
        本期角色还可兑换的次数，0～2。每份 360 枚，兑换不返还、不重置保底。
    next_item_num, next_probability : int, float
        下一名同类新 UP 所需的总份数及会追抽的概率。默认一定追一份。
        任一参数设为零时只计本期。换期继承余额，下期角色另有两次兑换额度。
    maxed_four_star_rate, maxed_standard_rate : float
        四星中满链重复角色的占比、歪五星中满链重复角色的占比。默认均为零。
        各次独立判定，四星返 3 或 8 枚，歪五星合计返 45 或 70 枚。自然获得目标每份返 15 枚。

    Returns
    -------
    CoralPlan
        最优操作、两种选择的期望净成本及抽取与兑换统计。两期目标均在满链范围内，
        不计其他商店物品、期间额外收入及联动池。下期各项为无条件期望。
    """
    if not (0 <= item_num <= 7 - int(owned) and 0 <= next_item_num <= 7
            and 0 <= exchange_limit <= _LIMIT and coral >= 0):
        raise ValueError("请检查目标份数、剩余兑换次数与珊瑚余额")
    if not (0 <= item_pity < _H and 0 <= four_star_pity < _L and up_pity in (0, 1)):
        raise ValueError("保底进度超出角色活动池范围")
    if not all(0 <= p <= 1 for p in (next_probability, maxed_four_star_rate, maxed_standard_rate)):
        raise ValueError("追抽概率与满链占比应在 0～1 之间")

    rates = maxed_four_star_rate, maxed_standard_rate
    future = _future(next_item_num if next_probability else 0, *rates)
    if 0 < next_probability < 1:
        future = next_probability * future
    end = future[int(up_pity), item_pity, four_star_pity]
    if item_num == 0:
        return CoralPlan("done", 0, None, None, *map(float, end[min(coral, len(end)-1)]))

    price = _BAND * item_num
    exchange_cost = None
    if owned and exchange_limit >= item_num and coral >= price:
        exchange_cost = price + float(end[min(coral - price, len(end)-1), _NET])

    for g, h, row, cost in _rows(item_num, owned, exchange_limit, coral, future, *rates):
        if g == up_pity and h == item_pity:
            draw = float(cost[four_star_pity])
            buy = exchange_cost is not None and exchange_cost <= draw + 1e-11
            return CoralPlan("exchange" if buy else "pull", item_num if buy else 0,
                             draw, exchange_cost, *map(float, row[four_star_pity, 0]))
