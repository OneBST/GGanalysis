"""原神固定抽数内五星数量分布。"""

from numbers import Integral

from GGanalysis.distribution_1d import independent_item_num_dist
from GGanalysis.markov import stationary_item_count_distribution

from .gacha_model import PITY_5STAR, PITY_W5STAR, common_5star, common_5star_weapon

__all__ = ["five_star_count_distribution", "five_star_count_report"]


def five_star_count_distribution(
    pulls: int = 10, *, item_pity: int | None = None, pool: str = "character",
):
    """返回固定抽数内恰好获得 0 至 pulls 个五星的概率。

    item_pity 省略时使用五星过程的稳态起点，传入后从指定五星水位开始。
    """
    if pool not in ("character", "weapon"):
        raise ValueError("pool 必须为 character 或 weapon")
    if isinstance(pulls, bool) or not isinstance(pulls, Integral) or pulls < 0:
        raise ValueError("pulls 必须是非负整数")
    pulls = int(pulls)
    pity_table = PITY_5STAR if pool == "character" else PITY_W5STAR
    model = common_5star if pool == "character" else common_5star_weapon
    if item_pity is None:
        return stationary_item_count_distribution(pity_table, pulls)
    if isinstance(item_pity, bool) or not isinstance(item_pity, Integral) or not 0 <= item_pity < len(pity_table) - 1:
        raise ValueError("item_pity 超出五星保底范围")
    # 只有第一金继承垫抽，此后每一金都从零水位开始。
    first = model(1, item_pity=int(item_pity))
    return independent_item_num_dist(model(1), pulls, c_dist=first).dist


def five_star_count_report(pulls: int = 10, *, item_pity: int | None = None, pool: str = "character") -> dict:
    """返回五星数量分布和 pulls / P(恰好 k 金) 的比值。

    仅在稳态起点、连续分组且组间不重叠时，该比值表示长期平均事件间隔。
    指定 item_pity 时，请直接使用 probability 判断这一组的概率。
    """
    if type(pulls) is not int or pulls < 1:
        raise ValueError("pulls 必须为正整数")
    probabilities = five_star_count_distribution(pulls, item_pity=item_pity, pool=pool)
    intervals = [float("inf") if p <= 0 else pulls / float(p) for p in probabilities]
    return {"probability": probabilities, "mean_pull_interval": intervals}

