"""从项目根目录执行 python -m GGanalysis.games.tower_of_fantasy.figure_plot [输出目录]。"""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

from GGanalysis.distribution_1d import FiniteDist
from GGanalysis.gacha_plot import QuantileFunction
from .gacha_model import matrix_set, weapon_with_exchange


def draw_figures(save_path: str | Path = "figure", dpi: int = 220) -> None:
    """保存限定武器和意志套装的抽数分位图，均从零进度开始。"""
    weapons = weapon_with_exchange(7, multi_dist=True, sr_maxed=True)
    plot = QuantileFunction(
        weapons, title="幻塔限定武器抽取概率", item_name="限定武器",
        save_path=save_path, mark_func=lambda n: f"{n-1}星", y_force_gap=50,
        text_head="每 120 铸金补一把，按 SR 全满计算\nSSR 重置 SR 水位，歪出 SSR 无额外返还",
        line_colors=plt.cm.OrRd(np.linspace(.42, .95, len(weapons))),
    )
    plot.quantile_pos = [.1, .5, .9, .99]
    plot.show_figure(dpi=dpi, savefig=True)
    plt.close()

    for name, ban, box in [("不封禁", False, False), ("动态封禁", True, False),
                           ("动态封禁并使用自选箱", True, True)]:
        dists = [FiniteDist.delta(0)] + [
            matrix_set(i, ban=ban, weapon_box=box) for i in range(4)
        ]
        plot = QuantileFunction(
            dists, title=f"幻塔限定意志套装（{name}）", item_name="零星套装",
            save_path=save_path, mark_func=lambda n: f"全{n-1}星", y_base_gap=100,
            text_head="每 80 晶片补一件，凑够后统一兑换" + ("\n自选箱另耗 50 武器铸金" if box else ""),
            line_colors=plt.cm.Blues(np.linspace(.40, .92, len(dists))),
        )
        plot.show_figure(dpi=dpi, savefig=True)
        plt.close()


if __name__ == "__main__":
    draw_figures(sys.argv[1] if len(sys.argv) > 1 else "figure")
