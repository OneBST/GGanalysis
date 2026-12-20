"""白夜极光六星光灵抽数图。"""
from datetime import date
from pathlib import Path

import matplotlib.cm as cm
import numpy as np

from GGanalysis.gacha_plot import DrawDistribution, QuantileFunction
from GGanalysis.plot_tools import export_figure
import GGanalysis.games.alchemy_stars as AS


def AS_character(x: int) -> str:
    return f"抽取{x}个"


def draw_figures(save_path: str | Path = "figure", dpi: int = 300) -> None:
    """绘制六星、UP 六星和满破分布。"""
    tail = f"@一棵平衡树 {date.today()}"
    dists = AS.up_6star(5, multi_dist=True)
    chart = QuantileFunction(
        dists, title="白夜极光UP六星光灵抽取概率", item_name="UP六星光灵",
        text_head="限时单 UP 池，五张满破", text_tail=tail,
        max_pull=1400, mark_func=AS_character, line_colors=cm.YlOrBr(np.linspace(0.4, 0.9, 6)),
        y_base_gap=25, y2x_base=2,
    )
    export_figure(chart.plot(), save_path, chart.title, dpi)
    for dist, name, note, pos in (
        (AS.common_6star(), "六星光灵", "常驻标准召集", 0),
        (dists[1], "UP六星光灵", "连续歪两次后，下个六星必出 UP", 180),
    ):
        chart = DrawDistribution(
            dist, title=f"白夜极光获取{name}", text_head=note, text_tail=tail, item_name=name,
            description_pos=pos,
        )
        export_figure(chart.plot_pmf(), save_path, chart.title, dpi)


if __name__ == "__main__":
    draw_figures()
