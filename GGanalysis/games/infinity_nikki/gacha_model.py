"""无限暖暖常规单套限定共鸣。软保底曲线为录屏推测，详见游戏文档。"""

from numbers import Integral
from typing import Literal

import numpy as np

from GGanalysis.basic_models import PityModel
from GGanalysis.distribution_1d import FiniteDist, linear_p_increase

__all__ = ["PITY_5STAR", "PITY_4STAR", "common_5star", "common_4star", "complete_outfit", "outfit_4star", "outfit_5star"]

# 索引 0 占位。两张表各自描述对应限定阁的最高星级。
PITY_5STAR = linear_p_increase(base_p=0.015, pity_begin=18, step=0.35, hard_pity=20)
PITY_4STAR = np.array([0.0, 0.10, 0.10, 0.10, 0.20, 1.0])
PITY_5STAR.setflags(write=False)
PITY_4STAR.setflags(write=False)

common_5star = PityModel(PITY_5STAR)
common_4star = PityModel(PITY_4STAR)


def complete_outfit(
    rarity: Literal[4, 5],
    pieces: int,
    *,
    owned: int = 0,
    copies: int = 1,
    item_pity: int = 0,
) -> FiniteDist:
    """计算集齐指定套数的最高星套装还需要多少抽。

    假设同一限定阁的最高星部件都来自目标套装，每轮集齐前保新。
    每次获得最高星后保底清零，后续周期独立同分布。

    :param rarity: 限定阁最高星级，4 或 5。
    :param pieces: 每套所需的共鸣部件总数，正整数，不计累计奖励。
    :param owned: 已获得的有效部件总数，含已集齐的整套，非负整数。
    :param copies: 目标总套数，非负整数。例如已有一套并想再收集一套时传 2。
    :param item_pity: 当前已连续未出最高星的抽数，四星阁 0～4，五星阁 0～19。
    :returns: 新增抽数的分布。已达目标时概率全部落在零抽。
    :raises ValueError: 星级、部件数、套数或垫抽不合法。
    """
    for name, value in (("rarity", rarity), ("pieces", pieces), ("owned", owned),
                        ("copies", copies), ("item_pity", item_pity)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(f"{name} 必须是非负整数")
    if rarity not in (4, 5):
        raise ValueError("rarity 必须为 4 或 5")
    if pieces == 0:
        raise ValueError("pieces 必须大于零")
    model = common_5star if rarity == 5 else common_4star
    pity = PITY_5STAR if rarity == 5 else PITY_4STAR
    if item_pity >= len(pity) - 1:
        raise ValueError(f"item_pity 不能超过 {len(pity) - 2}")
    remaining = max(0, int(pieces) * int(copies) - int(owned))
    return model(item_num=remaining, item_pity=int(item_pity))


def outfit_5star(
    pieces: int, *, owned: int = 0, copies: int = 1, item_pity: int = 0
) -> FiniteDist:
    """五星限定阁集齐最高星套装的新增抽数分布。

    参数与 :func:`complete_outfit` 相同，星级固定为 5。垫抽为 0～19。
    例如十件套从零收集两套用 ``outfit_5star(10, copies=2)``。
    """
    return complete_outfit(5, pieces, owned=owned, copies=copies, item_pity=item_pity)


def outfit_4star(
    pieces: int, *, owned: int = 0, copies: int = 1, item_pity: int = 0
) -> FiniteDist:
    """四星限定阁集齐最高星套装的新增抽数分布。

    参数与 :func:`complete_outfit` 相同，星级固定为 4。垫抽为 0～4。
    仅适用于四星阁，不适用于五星阁的副四星。
    """
    return complete_outfit(4, pieces, owned=owned, copies=copies, item_pity=item_pity)
