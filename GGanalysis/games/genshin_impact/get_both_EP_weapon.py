"""双 UP 武器池一直保留命定值，计算两种武器都抽够时的五星总数。"""

from functools import cache

import numpy as np

from GGanalysis.distribution_1d import FiniteDist

# 定轨武器到手就结束一轮。各项为本轮五星总数、顺带拿到另一把 UP 的数量、概率。
_CLASSIC = ((1, 0, 3/8), (2, 1, 9/64), (2, 0, 1/8), (3, 2, 9/64), (3, 1, 7/32))
_SIMPLE = ((1, 0, 3/8), (2, 1, 3/8), (2, 0, 1/4))


def _both(a: int, b: int, outcomes: tuple[tuple[int, int, float], ...]) -> FiniteDist:
    """每轮定轨还差把数较多的一边。两把武器出率对称，只记录两边的剩余需求。"""
    if min(a, b) < 0:
        raise ValueError("武器需求不能为负")
    longest = max(cost for cost, _, _ in outcomes)

    @cache
    def solve(target: int, other: int) -> np.ndarray:
        if target == 0:
            return np.ones(1)
        p = np.zeros(longest * (target + other) + 1)
        for cost, extra, probability in outcomes:
            x, y = target - 1, max(0, other - extra)
            rest = solve(max(x, y), min(x, y))
            p[cost:cost + len(rest)] += probability * rest
        return p

    return FiniteDist(solve(max(a, b), min(a, b)))


def calc_ep_weapon_classic(a: int, b: int) -> FiniteDist:
    """2.0 至 5.0 前，命定值上限为 2。返回抽够 A、B 各 a、b 把所需的五星数分布。"""
    return _both(a, b, _CLASSIC)


def calc_ep_weapon_simple(a: int, b: int) -> FiniteDist:
    """5.0 起，命定值上限为 1。按不主动清空命定值的抽法计算五星数分布。"""
    return _both(a, b, _SIMPLE)
