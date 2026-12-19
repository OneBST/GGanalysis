"""五星限定阁的顺序判定模型。两个保底计数跨抽保留。"""

from functools import lru_cache
from numbers import Integral

import numpy as np

from GGanalysis.markov import MarkovTransition, StateSpace, TransitionBuilder, stationary_solve
from .gacha_model import PITY_5STAR

__all__ = ["PITY_SUB_4STAR", "next_pull", "stationary_rates", "joint_cdf"]

# 已知本抽未出五星时，副四星的条件概率（索引 0 占位）。
PITY_SUB_4STAR = np.array([0.0] + [0.035] * 9 + [1.0])
PITY_SUB_4STAR.setflags(write=False)
_H5 = len(PITY_5STAR) - 1
_H4 = len(PITY_SUB_4STAR) - 1


def _count(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} 必须是非负整数")
    return int(value)


def _state(pity5: int, pity4: int) -> tuple[int, int]:
    i = _count(pity5, "pity5")
    j = _count(pity4, "pity4")
    if i >= _H5:
        raise ValueError(f"pity5 不能超过 {_H5 - 1}")
    return i, min(j, _H4 - 1)


def next_pull(*, pity5: int = 0, pity4: int = 0) -> tuple[float, float, float]:
    """返回五星阁下一抽的五星、四星、三星绝对概率，按此顺序排列。

    :param pity5: 已连续未出五星的抽数，0～19。
    :param pity4: 已连续未出四星的抽数，含期间的五星，9 及以上等待补发。
    :raises ValueError: 垫抽不是非负整数或五星垫抽越界。
    """
    i, j = _state(pity5, pity4)
    p = float(PITY_5STAR[i + 1])
    q = float(PITY_SUB_4STAR[j + 1])
    return p, (1 - p) * q, (1 - p) * (1 - q)


@lru_cache(maxsize=1)
def _chain() -> MarkovTransition:
    space = StateSpace.from_shape((_H5, _H4))
    builder = TransitionBuilder(space)
    for src in range(space.N):
        i, j = space.id_to_state(src)
        probs = next_pull(pity5=i, pity4=j)
        # 只在本星级出现时清零。五星优先，四星到期后可连续顺延。
        destinations = ((0, min(j + 1, _H4 - 1)), (i + 1, 0), (i + 1, j + 1))
        for dst, prob in zip(destinations, probs):
            if prob > 0:
                builder.add(src, space.state_to_id(dst), prob)
    return builder.build(check=True)


def stationary_rates() -> tuple[float, float, float]:
    """返回五星阁长期每抽获得五星、四星、三星的综合概率，按此顺序排列。"""
    chain = _chain()
    weights = stationary_solve(chain)
    states = chain.space.ids_to_states(np.arange(chain.space.N))
    # 任一抽之后，只有当次命中的星级计数为零。初始 (0, 0) 无入边。
    p5 = float(weights[states[:, 0] == 0].sum())
    p4 = float(weights[states[:, 1] == 0].sum())
    return p5, p4, 1 - p5 - p4


def joint_cdf(
    need5: int, need4: int, pulls: int, *, pity5: int = 0, pity4: int = 0
) -> np.ndarray:
    """计算五星限定阁两种星级的累计达标概率。

    :param need5: 还需获得的五星件数。每轮保新时可直接填缺件数。
    :param need4: 还需获得的副四星件数。只查一个星级时另一项填零。
    :param pulls: 最大新增抽数，非负整数，不含已有垫抽。
    :param pity5: 距上件五星的连续未中抽数，0～19。
    :param pity4: 距上件四星的连续未中抽数，含五星，9 及以上等价。
    :returns: 形状为 (pulls + 1, 3) 的数组。第 k 行依次为 k 抽内
        五星达标、副四星达标、两者同时达标的概率。零目标立即达成。
    :raises ValueError: 计数不是非负整数或五星垫抽越界。
    """
    budget = _count(pulls, "pulls")
    n = _count(need5, "need5")
    m = _count(need4, "need4")
    initial = _state(pity5, pity4)
    # 预算内不可能达成的目标无需跟踪件数，最后单独置零。
    unreachable5, unreachable4 = n > budget, m > budget
    n = 0 if unreachable5 else n
    m = 0 if unreachable4 else m
    chain = _chain()
    space = chain.space
    states = space.ids_to_states(np.arange(space.N))
    hit5 = states[:, 0] == 0
    hit4 = states[:, 1] == 0
    mass = np.zeros((space.N, n + 1, m + 1))
    mass[space.state_to_id(initial), 0, 0] = 1
    result = np.empty((budget + 1, 3))
    for k in range(budget + 1):
        result[k] = mass[:, n, :].sum(), mass[:, :, m].sum(), mass[:, n, m].sum()
        if k == budget:
            break
        mass = (chain.P @ mass.reshape(space.N, -1)).reshape(mass.shape)
        # 按到达状态识别本次命中，将已达标的质量合并到最后一格。
        if n:
            mass[hit5, n - 1, :] += mass[hit5, n, :]
            mass[hit5, 1:, :] = mass[hit5, :-1, :]
            mass[hit5, 0, :] = 0
        if m:
            mass[hit4, :, m - 1] += mass[hit4, :, m]
            mass[hit4, :, 1:] = mass[hit4, :, :-1]
            mass[hit4, :, 0] = 0
    if unreachable5:
        result[:, 0] = 0
    if unreachable4:
        result[:, 1] = 0
    if unreachable5 or unreachable4 or n + m > budget:
        result[:, 2] = 0
    return result
