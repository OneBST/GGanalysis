"""鸣潮五星和限定角色抽数图。"""
from datetime import date
from pathlib import Path

import matplotlib.cm as cm
import numpy as np

from GGanalysis.gacha_plot import DrawDistribution, QuantileFunction
from GGanalysis.plot_tools import export_figure
import GGanalysis.games.wuthering_waves as WW


def WW_item(x: int) -> str:
    return f"抽取{x}个"


def draw_figures(save_path: str | Path = "figure", dpi: int = 300) -> None:
    """从零垫抽开始绘制五星分布和多件分位图。"""
    tail = f"@一棵平衡树 {date.today()}"
    chart = DrawDistribution(
        WW.common_5star(), title="鸣潮获取五星物品抽数分布", item_name="五星物品",
        text_head="1.0 后统计模型", text_tail=tail,
        quantile_pos=[0.1, 0.2, 0.3, 0.4, 0.5, 0.9, 0.99],
    )
    export_figure(chart.plot_pmf(), save_path, chart.title, dpi)
    for model, name, limit, colors in (
        (WW.common_5star, "五星道具", 575, cm.Oranges(np.linspace(0.5, 0.9, 8))),
        (WW.up_5star_character, "UP五星角色", 1150, cm.YlOrBr(np.linspace(0.4, 0.9, 8))),
    ):
        dists = model(7, multi_dist=True)
        chart = QuantileFunction(
            dists, title=f"鸣潮获取{name}概率", item_name=name,
            text_head="1.0 后统计模型",
            text_tail=tail, max_pull=limit, line_colors=colors,
            mark_func=WW_item if model is WW.common_5star else lambda n: f"{n - 1}链",
            y_base_gap=25, y2x_base=2 if model is WW.up_5star_character else 4/3,
        )
        export_figure(chart.plot(), save_path, chart.title, dpi)


if __name__ == "__main__":
    draw_figures()
