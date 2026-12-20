"""活动盲盒首次获得指定奖品的花费分布。"""
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np

from GGanalysis.gacha_plot import plot_cost_distribution
from GGanalysis.plot_tools import export_figure
from .gacha_data import BLIND_BOX_CONFIGS
from .gacha_model import blind_boxes


def _title(version: str) -> str:
    return f"异环{version}「{BLIND_BOX_CONFIGS[version]['name']}」盲盒花费分布"


def plot_blind_box(version: str = "1.1", target: int = 0, *,
                   axes: tuple[Axes, Axes] | None = None) -> Figure:
    """返回指定期次和奖品的环石花费双图。target 为奖品索引，默认主载具。"""
    model = blind_boxes[version]
    means = model.expectations(target)
    dist = model(target)
    pulls = np.flatnonzero(dist.dist)
    costs = np.r_[0, np.cumsum(model.costs["annulith"])][pulls]
    description = (
        f"目标为{BLIND_BOX_CONFIGS[version]['prizes'][target]}，从完整奖池开始\n"
        f"加权不放回，平均开 {means['pull']:.2f} 次，最多 {model.total} 次\n"
        f"全用环石平均花费 {means['annulith']:.2f} 环石\n"
        f"全用方斯平均花费 {means['fons_10k']:.2f} 万方斯\n"
        "两种货币分别计算，未扣奖励返还\n"
        "@一棵平衡树 2026-10-31"
    )
    return plot_cost_distribution(costs, dist.dist[pulls], axes, title=_title(version),
                                  cost_name="环石", description=description, pulls=pulls)


def draw_figures(save_path: str | Path = "figure", dpi: int = 300) -> None:
    """导出各期主载具的花费图，保留中文 PNG 和原有英文 PNG、SVG 文件名。"""
    for version in blind_boxes:
        name = f"nte_blind_box_{version}_0"
        export_figure(plot_blind_box(version), save_path, (_title(version), name+".png", name+".svg"), dpi)


if __name__ == "__main__":
    draw_figures()
