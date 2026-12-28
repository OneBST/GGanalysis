"""绝区零固定抽数内 S/A 级数量分布的统一入口。"""

from .gacha_model import common_4star

__all__ = ["item_count_distribution"]


def item_count_distribution(kind: str = "S", pulls: int = 10):
    """返回固定抽数内恰好获得 0 至 pulls 个 S 或 A 级信号的概率。"""
    if kind not in ("S", "A") or type(pulls) is not int or pulls < 0:
        raise ValueError("kind 必须为 S/A，pulls 必须为非负整数")
    return common_4star.chain.item_num_dist(0 if kind == "S" else 1, pulls).dist

