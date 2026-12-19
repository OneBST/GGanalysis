"""运行 python -m GGanalysis.games.blue_archive.figure_plot [输出目录] 生成招募概率图。"""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from GGanalysis.distribution_1d import FiniteDist, cdf2dist
from GGanalysis.gacha_plot import DrawDistribution, QuantileFunction
import GGanalysis.games.blue_archive as BA
from GGanalysis.games.blue_archive.gacha_model import _dual_probabilities


def BA_character(x: int) -> str:
    return f'{x}个'


def _cn_first() -> FiniteDist:
    """国服从零点数抽到首份或可兑换即停。"""
    cdf = BA.up_3star(1, calc_pull=BA.EXCHANGE_PULL).cdf.copy()
    cdf[-1] = 1.
    return cdf2dist(cdf)


def _finish(fig: plt.Figure, title: str, dpi: int, path: str | Path | None) -> None:
    if path is None:
        plt.show()
        return
    folder = Path(path)
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f'{title}.png', dpi=dpi, bbox_inches='tight', pad_inches=.22)
    plt.close(fig)


def plot_charge_comparison(save_path: str | Path | None = None, dpi: int = 220) -> None:
    """单目标比较两种规则，双目标比较积分制下单抽、十连与返券成本。"""
    title = '蔚蓝档案招募机制对比'
    first = BA.up_3star_charge()
    old = _cn_first()
    single = BA.charge_dual_collection()
    ten = BA.charge_dual_collection(ten_pull=True)
    paid = BA.charge_ten_pull_cost(ten)
    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(12, 5.5))
    fig.subplots_adjust(left=.075, right=.97, top=.78, bottom=.19, wspace=.12)
    fig.suptitle('蔚蓝档案  /  招募积分与抽数预算', x=.075, y=.98, ha='left', weight='bold', size=19)
    fig.text(.075, .875, f'零进度开始，指定 UP 三星基础率 {BA.P_3UP:.1%}。图例中的数字为平均抽数。', color='#48586b', size=12)
    blue, amber, teal = '#1d5f99', '#ba5716', '#008373'
    left.set_title('首份 UP   /   单抽出货即停', loc='left', pad=12, weight='bold')
    right.set_title('同类池集齐两人   /   日服与国际服', loc='left', pad=12, weight='bold')
    for ax, step in [(left, 50), (right, 100)]:
        ax.set(xlim=(0, 4*step+2), ylim=(0, 1.025), xlabel='抽数', xticks=np.arange(5)*step)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis='y', color='#dce4ed', lw=.75)
        ax.spines[['top', 'right']].set_visible(False)
    left.set_ylabel('达成概率')
    for ax, d, label, color, style in [
        (left, first, '日服与国际服积分制', blue, '-'),
        (left, old, '国服点数兑换', amber, '--'),
        (right, paid, '十连，扣已使用的赠券', teal, '-'),
        (right, ten, '十连，实际招募', amber, '-'),
        (right, single, '单抽，实际招募', blue, '--'),
    ]:
        x = np.arange(int(ax.get_xlim()[1])+1)
        ax.step(x, d.cdf[np.minimum(x, len(d)-1)], where='post', color=color, lw=2.1,
                linestyle=style, label=f'{label}   {d.exp:.2f} 抽')
    for ax in (left, right):
        ax.legend(loc='lower right', frameon=True, edgecolor='none', framealpha=.95, fontsize=10)
    left.scatter(100, first.cdf[100], s=30, color=blue, zorder=3)
    left.annotate(f'100 抽内  {first.cdf[100]:.2%}', (100, first.cdf[100]),
                  xytext=(-105, 7), textcoords='offset points', color=blue)
    fig.text(.075, .03, '双目标假设 A 池不会歪出 B。十连结束后才换池，返券从下一轮起使用。', color='#48586b')
    fig.text(.97, .03, '@一棵平衡树', ha='right', color='#48586b')
    _finish(fig, title, dpi, save_path)


def plot_dual_collection_p(title: str = '蔚蓝档案200抽内集齐两个UP学生概率',
                           other_charactors: int = BA.STANDER_3STAR, dpi: int = 300,
                           save_fig: bool = False, *, save_path: str | Path = 'figure') -> None:
    """国服第一井前自然集齐的概率，比较固定池与单抽换池。"""
    states = BA.SimpleDualCollection(other_charactors=other_charactors).get_dist()
    x = np.arange(BA.EXCHANGE_PULL+1)
    a, b = BA.P_3UP, (BA.P_3-BA.P_3UP)/other_charactors
    none, one = _dual_probabilities(a, b, BA.EXCHANGE_PULL, 1, True)
    both = 1 - none - one
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.stackplot(x, *states, labels=['集齐两人', '只有 A', '只有 B', '两人均无'],
                 colors=['#23679a', '#619cca', '#98c0e0', '#e0ecf7'])
    ax.plot(x, both, color='#ec781c', ls='--', lw=2.6, label='单抽换池集齐')
    ax.set(xlim=(0, BA.EXCHANGE_PULL), ylim=(0, 1), xlabel='抽数', ylabel='概率')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title(title, weight='bold', pad=30, fontsize=17)
    ax.text(0, 1.025, f'国服示例，不含兑换。色块为只抽 A 池的结果，非 UP 三星共 {other_charactors} 人。',
            transform=ax.transAxes, color='#48586b')
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1), frameon=False)
    _finish(fig, title, dpi, save_path if save_fig else None)


def get_dual_description(item_name='学生', cost_name='十连', text_head=None, mark_exp=None,
                         direct_exchange=None, show_max_pull=None, is_finite=None, text_tail=None) -> str:
    """十连分布的图注按实际抽数展示。"""
    lines = [text_head]
    if mark_exp is not None:
        lines.append(f'集齐两人平均 {mark_exp*10:.2f} 抽，最多 {2*BA.EXCHANGE_PULL} 抽')
    return '\n'.join(filter(None, lines+[text_tail]))


def plot_refund(title: str = '蔚蓝档案招募神名精髓返还', dots: int = 100, dpi: int = 300,
                save_fig: bool = False, *, save_path: str | Path = 'figure') -> None:
    """国服整井兑换的神名精髓返还。"""
    x = np.linspace(0, 1, dots+1)
    fig, ax = plt.subplots(figsize=(8, 5))
    for owned, color in [(False, '#23679a'), (True, '#ba5716')]:
        refund = [BA.get_common_refund(rc3=r, has_up=owned) for r in x]
        ax.plot(x, refund, color=color, lw=2.5, label='已有 UP' if owned else '未持有 UP')
    ax.set(xlim=(0, 1), xlabel='非 UP 三星持有比例', ylabel='平均每抽获得神名精髓')
    ax.set_title(f'{title}（国服每期抽满 {BA.EXCHANGE_PULL} 抽并兑换）', weight='bold')
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(color='#dce4ed')
    ax.legend(frameon=False)
    _finish(fig, title, dpi, save_path if save_fig else None)


def draw_figures(save_path: str | Path = 'figure', dpi: int = 220) -> None:
    """保存两套招募规则的对比图及国服概率图。"""
    plot_charge_comparison(save_path, dpi)
    plot_dual_collection_p(save_fig=True, save_path=save_path, dpi=dpi)
    plot_refund(save_fig=True, save_path=save_path, dpi=dpi)
    for count, model, name, price, limit, cmap in [
        (4, BA.up_3star, '三星', BA.EXCHANGE_PULL, 850, plt.cm.YlOrBr),
        (15, BA.up_2star, '二星', None, 950, plt.cm.GnBu),
    ]:
        dists = [FiniteDist.delta(0)] + [model(i) for i in range(1, count+1)]
        plot = QuantileFunction(
            dists, title=f'蔚蓝档案国服获取 UP {name}学生概率', item_name=f'UP {name}学生',
            text_head=f'指定学生的自然招募概率 {model.p:.1%}', mark_func=BA_character,
            line_colors=cmap(np.linspace(.4, .9, count+1)), direct_exchange=price,
            max_pull=limit, y2x_base=2, plot_direct_exchange=price is not None,
            is_finite=False, save_path=save_path,
        )
        if price:
            plot.description_func = lambda **_: (
                f'单抽，每 {BA.EXCHANGE_PULL} 点兑换一份\n'
                f'含兑换首份平均 {_cn_first().exp:.2f} 抽\n'
                f'每期抽满一井，长期每份平均 {1/(BA.P_3UP + 1/BA.EXCHANGE_PULL):.2f} 抽')
            plot.quantile_pos = [.1, .5, .9]
        plot.show_figure(dpi=dpi, savefig=True)
        plt.close()
    DrawDistribution(
        dist_data=cdf2dist(BA.pull_exchange_dp_10()), title='蔚蓝档案国服集齐同期两名 UP 学生',
        text_head=f'非 UP 三星共 {BA.STANDER_3STAR} 人，每 {BA.EXCHANGE_PULL} 抽兑换一次\n十连后可换池，集齐即停',
        cost_name='十连', description_func=get_dual_description, save_path=save_path,
        is_finite=True,
    ).show_two_graph(dpi=dpi, savefig=True)
    plt.close()


if __name__ == '__main__':
    draw_figures(sys.argv[1] if len(sys.argv) > 1 else 'figure')
