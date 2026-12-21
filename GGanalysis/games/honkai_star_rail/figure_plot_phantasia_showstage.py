"""幻乐秀场「群星乐透」时装的星琼花费分布。"""
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np

from GGanalysis.gacha_plot import plot_cost_distribution
from GGanalysis.plot_tools import export_figure
from .gacha_model import phantasia_showstage

STELLAR_JADE_PER_WARP = 160
_TITLE = '星穹铁道「群星乐透」时装获取星琼消耗分布'


def plot_phantasia_showstage(axes: tuple[Axes, Axes] | None = None) -> Figure:
    """返回从未参与开始至获得时装的花费双图，首抽免费。"""
    dist = phantasia_showstage('stellar_jade')
    costs = np.flatnonzero(dist.dist)
    description = (
        '4.7 活动，首抽免费，100 星琼兑换 1 张时装邀请函\n'
        f'平均花费 {dist.exp:.2f} 星琼，最多 {costs[-1]} 星琼\n'
        f'按每张 {STELLAR_JADE_PER_WARP} 星琼折算，平均相当于 '
        f'{dist.exp / STELLAR_JADE_PER_WARP:.2f} 张星轨专票\n'
        '@一棵平衡树 2026-10-30'
    )
    return plot_cost_distribution(costs, dist.dist[costs], axes, title=_TITLE, cost_name='星琼',
                                  description=description, digits=3)


def draw_figures(save_path: str | Path = 'figure', dpi: int = 300) -> None:
    """导出皮肤池星琼花费图。"""
    name = 'phantasia_showstage_star_lotto'
    export_figure(plot_phantasia_showstage(), save_path, (_TITLE, name+'.png', name+'.svg'), dpi)


if __name__ == '__main__':
    draw_figures()
