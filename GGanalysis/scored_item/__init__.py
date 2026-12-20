"""词条评分与装备组合。首次请求绘图类时再加载 Matplotlib。"""

from .scored_item import ScoredItem, ScoredItemSet
from .scored_item_tools import (
    __all__ as _tools, combine_items, get_mix_dist, max_item, max_item_set,
    remove_worst_combination, select_best_combination, sim_select_best_k,
)

__all__ = ["ScoredItem", "ScoredItemSet", *_tools, "ScoredItemDistribution"]


def __getattr__(name: str) -> object:
    if name == "ScoredItemDistribution":
        from .scored_item_plot import ScoredItemDistribution
        globals()[name] = ScoredItemDistribution
        return ScoredItemDistribution
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
