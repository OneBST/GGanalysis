"""常驻池下一金的角色类别概率。"""
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

from GGanalysis.games.genshin_impact import PITY_5STAR, common_5star
from GGanalysis.games.genshin_impact.standard_pity import standard_5star_type_probability


def calc_type_probability(item_pity: int, not_met: int | np.ndarray) -> float | np.ndarray:
    """按下一金的等待时间加权。not_met 为距上个目标类别的抽数。"""
    wait = common_5star(item_pity=item_pity).dist[1:]
    elapsed = np.arange(len(wait))
    p = standard_5star_type_probability(np.asarray(not_met)[..., None] + elapsed, item_pity + elapsed)
    return p @ wait


def draw_probability_map(ax: "Axes | None" = None) -> "Figure":
    """横轴为距上次出目标类别的抽数，纵轴为五星垫抽。"""
    from GGanalysis.plot_tools import plot_axes

    x = np.arange(50, 181)
    y = np.arange(len(PITY_5STAR) - 1)
    values = np.array([calc_type_probability(i, x) for i in y])
    levels = [0.5001, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    fig, ax = plot_axes(ax, (15, 5), dpi=150)
    ax.set_xticks(range(50, 181, 5))
    ax.grid(visible=True, which="major", color="k", alpha=0.2, linewidth=1)
    ax.grid(visible=True, which="minor", color="k", alpha=0.2, linewidth=0.5)
    ax.minorticks_on()
    ax.contourf(x, y, values, [*levels, 1.], cmap="PuBu")
    ax.contour(x, y, values, levels, colors="k", linestyles="--", linewidths=1)
    return fig


if __name__ == "__main__":
    from matplotlib import pyplot as plt

    draw_probability_map()
    plt.show()
