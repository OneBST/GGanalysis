import math
from functools import wraps
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager, pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import matplotlib.patheffects as pe
from matplotlib.ticker import AutoMinorLocator
import matplotlib.transforms as transforms
import numpy as np


# 优先使用本机已有的中文字体。仅在绘图期间应用样式。
_FONTS = {f.name for f in font_manager.fontManager.ttflist}
_FONT = next((f for f in ("Source Han Sans SC", "Noto Sans CJK SC", "Microsoft YaHei",
                           "PingFang SC", "SimHei") if f in _FONTS), "sans-serif")


def plot_style(func):
    """在一次绘图调用内使用项目样式，离开时恢复调用方的配置。"""
    @wraps(func)
    def wrapped(*args, **kwargs):
        with mpl.rc_context(FIG_PRESET):
            return func(*args, **kwargs)
    return wrapped


def style_axis(ax: Axes) -> None:
    """让已有坐标轴上的中文标题、轴名和刻度也使用当前绘图字体。"""
    for loc in ('left', 'right'):
        if not ax.get_title(loc):
            ax.set_title("", loc=loc, fontfamily=mpl.rcParams["font.family"])
    for label in (ax.title, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()):
        label.set_fontfamily(mpl.rcParams["font.family"])


def probability_grid(ax: Axes, x_ticks: int = 5, y_ticks: int = 5) -> None:
    """统一概率图和词条图的网格与次刻度，包含外部传入的坐标轴。"""
    ax.set_axisbelow(True)
    ax.grid(visible=True, which='major', color=FIG_PRESET['grid.color'], linewidth=.85)
    ax.grid(visible=True, which='minor', color=FIG_PRESET['grid.color'], linewidth=.45, alpha=.55)
    ax.xaxis.set_minor_locator(AutoMinorLocator(x_ticks))
    ax.yaxis.set_minor_locator(AutoMinorLocator(y_ticks))


def plot_axes(ax: Axes | None, figsize, dpi: int = 100) -> tuple[Figure, Axes]:
    """复用调用方的坐标轴，或新建单图。"""
    if ax is None:
        return plt.subplots(figsize=figsize, dpi=dpi, constrained_layout=True)
    style_axis(ax)
    return ax.figure, ax


def plot_pair(axes, figsize, dpi: int = 100, *, horizontal=False, **kwargs):
    """复用两个坐标轴，或按给定的方向和尺寸创建双图。"""
    if axes is None:
        rows, cols = (1, 2) if horizontal else (2, 1)
        return plt.subplots(rows, cols, figsize=figsize, dpi=dpi,
                            constrained_layout=not horizontal, **kwargs)
    for ax in axes:
        style_axis(ax)
    return axes[0].figure, axes


def save_figure(fig: Figure, folder: str | Path, filename: str, dpi: int = 300, **kwargs) -> Path:
    """保存指定 Figure 并返回路径。支持 PNG、SVG、PDF，省略扩展名时输出 PNG。

    folder 不存在时自动创建。其余选项交给 Figure.savefig。保留图对象供后续编辑。
    """
    path = Path(folder) / filename
    if path.suffix.lower() not in {".png", ".svg", ".pdf"}:
        path = Path(f"{path}.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, **kwargs)
    return path


def export_figure(fig: Figure, folder: str | Path, filenames: str | tuple[str, ...],
                  dpi: int = 300, **kwargs) -> None:
    """批量脚本的导出入口。写完所有指定文件后只关闭传入的图，写入失败时也释放。"""
    names = (filenames,) if isinstance(filenames, str) else filenames
    try:
        for name in names:
            save_figure(fig, folder, name, dpi, **kwargs)
    finally:
        plt.close(fig)


def _finish_figure(fig: Figure, savefig: bool, save_path: str | Path,
                   title: str, dpi: int) -> Figure:
    """兼容原有 show_* 入口。"""
    if savefig:
        save_figure(fig, save_path, title, dpi)
    else:
        plt.show()
    return fig


# 描边预设
stroke_white = [pe.withStroke(linewidth=2, foreground='white')]
stroke_black = [pe.withStroke(linewidth=2, foreground='black')]

# matplotlib 风格预设
FIG_PRESET = {
    'font.family': _FONT,
    'axes.unicode_minus': False,
    'axes.linewidth': .9,
    'grid.color': '#dce4ed',
}

# 初始化fig，返回没有绘制线条但添加了方形网格线的fig和ax
@plot_style
def set_square_grid_fig(
        max_pull,           # 绘图时的最高抽数
        x_grids=10,         # x方向网格个数
        y_base_gap=50,      # y轴刻度基本间隔
        y2x_base=4/3,       # y对x的宽高比
        y_force_gap=None,   # 强制设置y间隔，默认为空
        *, ax=None,
    ):
    # 设置绘图大小，固定横向大小，动态纵向大小
    max_pull = max(1, max_pull)
    graph_x_space = 5       # axes横向的大小
    x_pad = 1.2             # 横向两侧留空大小
    y_pad = 1.2             # 纵向两侧留空大小
    title_y_space = 0.1     # 为标题预留大小

    # 设置刻度间隔
    x_gap = 1 / x_grids     # x方向刻度间隔
    # 简单的自动确定 y_gap y刻度间隔为base_gap的整数倍
    if max_pull < 5 * y_base_gap:
        y_base_gap = max(1, math.ceil(max_pull / x_grids))
    y_gap = y_base_gap * math.ceil((max_pull / ((x_grids+1) * max(y2x_base, math.log(max_pull)/5) - 1) / y_base_gap))
    if y_force_gap is not None:
        y_gap = y_force_gap
    # 自动确定y方向网格个数
    y_grids = max(6, math.ceil(max_pull / y_gap))
    graph_y_space = (y_grids + 1) * graph_x_space / (x_grids + 1)  # 确定axes纵向大小

    # 确定figure大小
    x_size = graph_x_space+x_pad
    y_size = graph_y_space+title_y_space+y_pad
    fig_size = [x_size, y_size]
    if ax is None:
        fig = plt.figure(figsize=fig_size)
        ax = fig.add_axes([0.7*x_pad/x_size, 0.6*y_pad/y_size, graph_x_space/x_size, graph_y_space/y_size])
    else:
        fig = ax.figure
        style_axis(ax)
    ax.set_xticks(np.arange(0, 1.01, x_gap))
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
    ax.set_yticks(np.arange(0, (y_grids+2)*y_gap, y_gap))
    # 设置x，y范围，更美观
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.4*y_gap, (y_grids+0.4)*y_gap)
    probability_grid(ax)
    return fig, ax, x_gap, x_grids, y_gap, y_grids


def add_stroke_dot(ax, x, y, path_effects=stroke_white, zorder=10, *args, **kwargs):
    '''增加带描边的点'''
    ax.scatter(
        x, y, zorder=zorder,
        path_effects=path_effects,
        *args, **kwargs
    )
    return ax

# 默认道具获取名称
def default_item_num_mark(x):
    return str(x)+'个'

# 默认显示文字函数
def get_default_description(
        item_name='道具',
        cost_name='抽',
        text_head=None,
        mark_exp=None,
        direct_exchange=None,
        show_max_pull=None,
        is_finite=None,
        text_tail=None
    ):
    """分位图与分布图共用的图注，均值和上限对应当前绘制的目标。"""
    lines = [text_head]
    if direct_exchange is not None:
        lines.append(f'每 {direct_exchange} {cost_name}可兑换一次')
    if mark_exp is not None and np.isfinite(mark_exp):
        lines.append(f'获得{item_name}平均需要 {mark_exp:.2f} {cost_name}')
    if show_max_pull is not None and is_finite:
        lines.append(f'最多需要 {show_max_pull} {cost_name}')
    elif is_finite is False:
        lines.append(f'获得{item_name}没有固定抽数上限')
    return '\n'.join(filter(None, [*lines, text_tail]))

# 增加分位函数
def add_quantile_line(
        ax,
        data: np.array,
        color='C0',
        linewidth=2.5,
        max_pull=None,
        add_end_mark=False,
        is_finite=True,
        quantile_pos: list=None,
        item_num=1,
        add_vertical_line=False,
        y_gap=50,
        mark_pos=0.5,
        text_bias_x=-3/100,
        text_bias_y=3/100,
        mark_offset=-0.3,
        path_effects=stroke_white,
        mark_func=default_item_num_mark,
        *args, **kwargs
    ):
    '''按垂直方向绘制 cdf 曲线'''
    if max_pull is not None:
        data = data[:max_pull + 1]
    ax.plot(data, range(len(data)),
            linewidth=linewidth,
            color=color,
            *args, **kwargs
            )
    # 分位点绘制
    if quantile_pos is not None:
        offset_1 = transforms.ScaledTranslation(text_bias_x, text_bias_y, ax.figure.dpi_scale_trans)
        offset_3 = transforms.ScaledTranslation(1.3*text_bias_x, text_bias_y, ax.figure.dpi_scale_trans)
        transform_1 = ax.transData + offset_1
        transform_3 = ax.transData + offset_3
        # 分位点及分位文字绘制
        for p in quantile_pos:
            pos = np.searchsorted(data, p, side='left')
            if pos >= len(data):
                continue
            # 插值算出一个位置
            dot_y = 0. if pos == 0 else (p-data[pos-1])/(data[pos]-data[pos-1])+pos-1
            add_stroke_dot(ax, p, dot_y, s=3, color=color)
            # 增加抽数信息
            ax.text(p, dot_y, str(pos),
                    weight='medium',
                    size=12,
                    color='black',
                    transform=transform_1,
                    horizontalalignment='right',
                    path_effects=path_effects
                )
            # 在设置位置标注说明文字
            if p == mark_pos:
                # 抽数较长时给数值多留一点空间。
                dx = min(mark_offset, -.1 * len(str(pos)) - .045)
                offset = transforms.ScaledTranslation(dx + text_bias_x, text_bias_y, ax.figure.dpi_scale_trans)
                ax.text(p, dot_y, mark_func(item_num),
                    weight='bold',
                    size=12,
                    color=color,
                    transform=ax.transData + offset,
                    horizontalalignment='right',
                    path_effects=path_effects
                )
            # 在标记概率绘制竖虚线
            if add_vertical_line and dot_y + y_gap < ax.get_ylim()[1]:
                ax.plot([p, p], [-y_gap/2, dot_y+y_gap*2], c='gray', linewidth=2, linestyle=':')
                ax.text(p, min(dot_y+y_gap*1.5, ax.get_ylim()[1] - .5*y_gap), f'{p:.0%}',
                    transform=transform_3,
                    color='gray',
                    weight='bold',
                    size=12,
                    horizontalalignment='right',
                    path_effects=path_effects
                )
    if add_end_mark:
        # 有界分布
        if is_finite and data[-1] >= 1 - 1e-12:
            add_stroke_dot(ax, 1, len(data)-1, s=10, color=color, marker="o")
        # 长尾分布
        else:
            offset = transforms.ScaledTranslation(0, 0.01, ax.figure.dpi_scale_trans)
            transform = ax.transData + offset
            add_stroke_dot(ax, data[-1], len(data) - 1, s=40, color=color, marker="^", transform=transform, path_effects=[])
    return ax


def _plot_probability(ax, values, color, dist_end, step, fill_alpha, path_effects):
    x = np.arange(len(values))
    style = f"steps-{step}" if step else "default"
    ax.fill_between(x, 0, values, alpha=fill_alpha, color=color, zorder=9,
                    step=step, edgecolor="none")
    ax.plot(x, values, color=color, linewidth=1.5, path_effects=path_effects,
            zorder=10, drawstyle=style)
    if not dist_end or len(x) == 1:
        add_stroke_dot(ax, x[-1], values[-1], s=15, color=color,
                       marker="o" if dist_end else ">", path_effects=path_effects)
    return ax


def plot_pmf(ax, input: np.ndarray, line_color="C0", dist_end=True, is_step=True,
             fill_alpha=.5, path_effects=stroke_white):
    """在现有坐标轴绘制概率质量函数。"""
    return _plot_probability(ax, input, line_color, dist_end, "mid" if is_step else None, fill_alpha, path_effects)


def plot_cdf(ax, input: np.ndarray, line_color="C0", dist_end=True, is_step=True,
             fill_alpha=.5, path_effects=stroke_white):
    """在现有坐标轴绘制累计分布函数。"""
    return _plot_probability(ax, input, line_color, dist_end, "post" if is_step else None, fill_alpha, path_effects)


def quantile_marks(cdf: np.ndarray, levels):
    """同一抽命中多个分位点时，只标出其中最高的一个。"""
    marks = {}
    for p in sorted(levels):
        pos = np.searchsorted(cdf, p)
        if pos < len(cdf):
            marks[pos] = p
    return marks.items()


def add_vertical_quantile_pmf(ax, pdf: np.ndarray, quantile_pos:list, mark_name='抽', color='gray', pos_func=lambda x:x, pos_rate=1.1, size=10, show_mark_name=True):
    '''输入pmf增加分位线'''
    cdf = np.cumsum(pdf)
    height = np.max(pdf) * pos_rate
    y_start = ax.get_ylim()[0]
    previous = -np.inf
    raised = False
    for pos, p in quantile_marks(cdf, quantile_pos):
        # 靠得太近时，交替使用两行标注。
        raised = not raised and pos - previous < .055 * len(pdf)
        previous = pos
        label = f'{p:.0%}'
        if show_mark_name:
            label = f'{pos_func(pos)}{mark_name}\n{label}'
        ax.vlines(pos, y_start, height, color=color, zorder=2, alpha=.75, linestyle=':', lw=1.5)
        ax.annotate(label, (pos, height), xytext=(0, 2.6 * size if raised else 2),
                    textcoords='offset points', ha='center', va='bottom', weight='bold',
                    color='#495966', size=size, path_effects=stroke_white)
