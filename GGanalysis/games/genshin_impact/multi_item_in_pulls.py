"""原神固定抽数内五星数量分布。"""

from numbers import Integral

from GGanalysis.distribution_1d import calc_item_num_dist
from GGanalysis.markov import stationary_item_count_distribution

from .gacha_model import PITY_5STAR, common_5star

__all__ = ["five_star_count_distribution", "five_star_count_report"]


def five_star_count_distribution(pulls: int = 10, *, item_pity: int | None = None):
    """返回固定抽数内恰好获得 0 至 pulls 个五星的概率。

    item_pity 省略时使用五星过程的稳态起点，传入后从指定五星水位开始。
    """
    if isinstance(pulls, bool) or not isinstance(pulls, Integral) or pulls < 0:
        raise ValueError("pulls 必须是非负整数")
    pulls = int(pulls)
    if item_pity is None:
        return stationary_item_count_distribution(PITY_5STAR, pulls)
    if isinstance(item_pity, bool) or not isinstance(item_pity, Integral) or not 0 <= item_pity < len(PITY_5STAR) - 1:
        raise ValueError("item_pity 超出五星保底范围")
    waits = common_5star(1, multi_dist=True, item_pity=int(item_pity))
    return calc_item_num_dist(waits, pulls).dist


def five_star_count_report(pulls: int = 10, *, item_pity: int | None = None) -> dict:
    """返回五星数量分布和恰好 k 金的长期事件间隔。"""
    if type(pulls) is not int or pulls < 1:
        raise ValueError("pulls 必须为正整数")
    probabilities = five_star_count_distribution(pulls, item_pity=item_pity)
    intervals = [float("inf") if p <= 0 else pulls / float(p) for p in probabilities]
    return {"probability": probabilities, "mean_pull_interval": intervals}

