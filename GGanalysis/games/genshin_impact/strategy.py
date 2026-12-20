"""5.0 起双 UP 武器活动祈愿的单抽定轨策略。"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np

from GGanalysis.distribution_1d import FiniteDist
from GGanalysis.gacha_layers import _random_sum
from .gacha_model import WEAPON_UP_RATE, common_5star_weapon

__all__ = ["WeaponPlan", "optimal_weapon_strategy"]

_Weapon = Literal["A", "B"]


@dataclass(frozen=True)
class WeaponPlan:
    """action 为 set（定轨）、keep（保留）、reset（取消后重设）或 stop（已集齐）。

    target 是下一步要定轨的武器。stars 和 pulls 分别是还需的五星数和总抽数分布。
    keep_cost、reset_cost 为有命定值时两种选择的平均剩余抽数，其余情况为 None。
    """

    action: Literal["set", "keep", "reset", "stop"]
    target: _Weapon | None
    stars: FiniteDist
    pulls: FiniteDist
    keep_cost: float | None = None
    reset_cost: float | None = None

    @property
    def mean_pulls(self) -> float:
        """采取最优策略所需的平均新增抽数。"""
        return self.pulls.exp


def _mean(p: np.ndarray) -> float:
    return float(np.arange(len(p)) @ p)


def _keep(a: int, b: int, target: _Weapon) -> np.ndarray:
    """保留命定值，下一把五星确定为 target，之后回到普通保底。"""
    if target == "A":
        a = max(0, a - 1)
    else:
        b = max(0, b - 1)
    return np.r_[0., _fresh(a, b, False)[1]]


@lru_cache(maxsize=256)
def _fresh(a: int, b: int, guaranteed: bool) -> tuple[_Weapon | None, np.ndarray]:
    """无命定值时逐把五星决策。先比较平均五星数，同分优先定轨还需把数更多的一方。"""
    if a == b == 0:
        return None, np.ones(1)
    p = .5 if guaranteed else WEAPON_UP_RATE / 2
    if not a or not b:
        target = "A" if a else "B"
        # 只缺一种时，第一金未中就保留命定值。
        remaining = _fresh(max(0, a - 1), max(0, b - 1), False)[1]
        return target, np.convolve([0., p, 1 - p], remaining)

    def after_miss(x: int, y: int, group_pity: bool, target: _Weapon) -> np.ndarray:
        keep = _keep(x, y, target)
        reset = _fresh(x, y, group_pity)[1]
        return keep if _mean(keep) <= _mean(reset) else reset

    def choose(target: _Weapon) -> np.ndarray:
        direct = _fresh(a - (target == "A"), b - (target == "B"), False)[1]
        other = after_miss(a - (target == "B"), b - (target == "A"), False, target)
        out = np.zeros(2 * (a + b) + 1)
        out[1:1 + len(direct)] += p * direct
        out[1:1 + len(other)] += p * other
        if not guaranteed:
            off = after_miss(a, b, True, target)
            out[1:1 + len(off)] += (1 - 2 * p) * off
        return np.trim_zeros(out, "b")

    order = ("A", "B") if a >= b else ("B", "A")
    return min(((t, choose(t)) for t in order), key=lambda pair: _mean(pair[1]))


def optimal_weapon_strategy(
    need_a: int, need_b: int, *, item_pity: int = 0, up_pity: int = 0,
    ep_pity: int = 0, course: _Weapon | None = None,
) -> WeaponPlan:
    """在同一期武器池内最小化抽齐两种武器的平均抽数，每次出五星后可重新决策。

    Parameters
    ----------
    need_a, need_b : int
        两把 UP 武器各还需要几把，通常为 0～5。
    item_pity : int
        距上一把五星的垫抽数，只影响下一金。
    up_pity : int
        上一金为非 UP 时填 1，下一金必在两把 UP 中产生。
    ep_pity, course : int, str or None
        现有命定值和定轨目标。有 1 点命定值时必须指定 A 或 B。
        取消定轨只清命定值，保留五星垫抽和 UP 保底。

    Returns
    -------
    WeaponPlan
        下一步操作、定轨目标和剩余花费分布。保留与重设等价时优先保留。
    """
    if min(need_a, need_b) < 0 or up_pity not in (0, 1) or ep_pity not in (0, 1):
        raise ValueError("需求不能为负，保底标记和命定值为 0 或 1")
    if need_a + need_b == 0:
        return WeaponPlan("stop", None, FiniteDist.delta(0), FiniteDist.delta(0))
    if course not in (None, "A", "B") or (ep_pity and course is None):
        raise ValueError("有命定值时须指定当前定轨武器 A 或 B")
    full = common_5star_weapon()
    first = common_5star_weapon(item_pity=item_pity)
    target, probs = _fresh(need_a, need_b, bool(up_pity))
    if not ep_pity and course and need_a == need_b:
        target = course
    action = "keep" if course == target else "set"
    keep_cost = reset_cost = None
    if ep_pity:
        keep = _keep(need_a, need_b, course)
        keep_cost = first.exp + (_mean(keep) - 1) * full.exp
        reset_cost = first.exp + (_mean(probs) - 1) * full.exp
        if _mean(keep) <= _mean(probs):
            action, target, probs = "keep", course, keep
        else:
            action = "reset"
    stars = FiniteDist(probs, tail_mass=0.)
    return WeaponPlan(action, target, stars, _random_sum(stars, full, first), keep_cost, reset_cost)
