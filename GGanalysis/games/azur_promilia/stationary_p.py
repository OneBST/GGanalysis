"""公测前瞻五星曲线与四星工作模型的综合概率。

报告默认采用五星重置四星、四星基础6%、10抽四星或以上。
exact_four_star_rate保留旧接口默认值，供三测反推脚本兼容使用。
"""
from GGanalysis.games.azur_promilia.gacha_model import PITY_5STAR, PITY_4STAR
from GGanalysis.markov import PriorityPityChain
from .analysis_tools import four_star_statistics

# 三测公示值，仅用于旧反推工具的诊断目标，不强制拟合新模型。
AVG_P_4STAR = 0.12
__all__ = ['exact_four_star_rate', 'four_star_report', 'four_star_statistics']


def exact_four_star_rate(pity5_p=None, pity4_p=None, reset_by_five_star=False):
    """旧接口：自定义概率表的四星稳态概率，保留默认不被五星重置。

    本期视频与新统计接口采用reset_by_five_star=True，请显式传入。
    """
    chain = PriorityPityChain(
        [PITY_5STAR if pity5_p is None else pity5_p,
         PITY_4STAR if pity4_p is None else pity4_p],
        extra_state=0, remove_pity=reset_by_five_star,
    )
    return float(chain.stationary_rates()[1])


def four_star_report() -> None:
    """打印两池综合概率；UP数量未知时只给任意UP，不暗定指定UP比例。"""
    for pool, label in [('character', '角色池'), ('anima', '灵子池')]:
        print(label, four_star_statistics(pool, reset_by_five_star=True))
    print('指定均分UP若共n个：长期平均间隔 = n / (四星综合率 × UP总占比)。')


if __name__ == '__main__':
    four_star_report()
