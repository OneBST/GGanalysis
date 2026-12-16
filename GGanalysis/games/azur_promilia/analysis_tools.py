"""蓝色星原五星十连与五星/四星联动统计。

默认采用五星重置四星、四星基础6%、10抽四星或以上的工作模型。
已验证（作者于2026-11-29确认）：获得五星会重置四星保底计数。
本期公测限定池按角色池2名UP四星、灵子池3件UP四星计算，UP组合计占四星出货的50%。组内均分时，指定目标占全部四星的1/4、1/6。实际调用按对应卡池传参。
"""
from numbers import Integral

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from GGanalysis.distribution_1d import FiniteDist
from GGanalysis.markov import PriorityPityChain, stationary_item_count_distribution
from .gacha_model import PITY_5STAR, PITY_W5STAR, PITY_4STAR

__all__ = [
    'five_star_count_distribution', 'five_star_count_report',
    'four_star_statistics', 'four_star_waiting_distribution',
    'four_star_before_five_star_probability',
]


def _pity5(pool: str) -> np.ndarray:
    if pool == 'character':
        return PITY_5STAR
    if pool in ('weapon', 'anima'):
        return PITY_W5STAR
    raise ValueError("pool 必须是 'character'、'anima' 或 'weapon'。")


def _integer(value: int, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} 必须为不小于 {minimum} 的整数。')
    return int(value)


def _fraction(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f'{name} 必须在 (0, 1] 内。')
    value = float(value)
    if not np.isfinite(value) or not 0 < value <= 1:
        raise ValueError(f'{name} 必须在 (0, 1] 内。')
    return value


def _chain(pool: str, reset_by_five_star: bool) -> PriorityPityChain:
    if not isinstance(reset_by_five_star, (bool, np.bool_)):
        raise ValueError('reset_by_five_star 必须为布尔值。')
    return PriorityPityChain(
        [_pity5(pool), PITY_4STAR, [0, 1]],
        extra_state=0, remove_pity=bool(reset_by_five_star),
    )


def five_star_count_distribution(pool: str = 'character', pulls: int = 10) -> np.ndarray:
    """长期连续抽取中，一个固定 pulls 抽组内恰好0～pulls个五星的概率。

    复用 stationary_item_count_distribution，起点按随机一抽前稳态混合。
    返回概率数组；不是零保底首个十连，也不把“恰好”改成“至少”。
    """
    pulls = _integer(pulls, 'pulls')
    pity = _pity5(pool)
    if pulls == 0:
        return np.ones(1)
    return stationary_item_count_distribution(pity, pulls)


def five_star_count_report(pool: str = 'character', pulls: int = 10) -> dict:
    """返回非重叠固定抽组的件数概率及长期平均事件间隔。

    probability[k] 对应恰好 k 个五星；mean_pull_interval[k]=pulls/p[k]。
    这是长期事件间隔，不是从指定状态等待第一次事件的期望。
    """
    pulls = _integer(pulls, 'pulls', 1)
    probabilities = five_star_count_distribution(pool, pulls)
    intervals = np.divide(
        pulls, probabilities, out=np.full_like(probabilities, np.inf),
        where=probabilities > 0,
    )
    return {'probability': probabilities, 'mean_pull_interval': intervals}


def four_star_statistics(
    pool: str = 'character', *, up_share: float = 0.5,
    up_item_count: int | None = None, reset_by_five_star: bool = True,
) -> dict:
    """计算五星、四星、三星综合概率与四星目标的长期平均获得间隔。

    四星基础概率为无条件概率，五星优先；实际四星概率为 min(p4,1-p5)。
    默认五星也重置四星计数。给定四星内UP总占比 up_share 与均分UP数量
    up_item_count 后，指定UP综合率=r4*up_share/up_item_count，平均间隔为其倒数。
    仅适用于四星类别独立抽签、没有额外UP保底的模型；这不是零状态首获期望。
    up_item_count=None 时不计算指定UP，避免隐含指定UP数量。
    """
    up_share = _fraction(up_share, 'up_share')
    if up_item_count is not None:
        up_item_count = _integer(up_item_count, 'up_item_count', 1)
    chain = _chain(pool, reset_by_five_star)
    rates = chain.stationary_rates()
    rate4 = float(rates[1])
    result = {
        'five_star_rate': float(rates[0]), 'four_star_rate': rate4,
        'three_star_rate': float(rates[2]),
        'four_star_mean_interval': 1 / rate4,
        'up_four_star_rate': rate4 * up_share,
        'up_four_star_mean_interval': 1 / (rate4 * up_share),
        'up_share': up_share, 'up_item_count': up_item_count,
        'reset_by_five_star': bool(reset_by_five_star),
    }
    if up_item_count is not None:
        result['specific_up_four_star_rate'] = rate4 * up_share / up_item_count
        result['specific_up_four_star_mean_interval'] = up_item_count / (rate4 * up_share)
    return result


def _hit_matrices(chain: PriorityPityChain):
    """从共享保底表与公开状态空间构造五星、四星事件矩阵。"""
    ids = np.arange(chain.space.N)
    states = chain.space.ids_to_states(ids)
    p5 = np.minimum(1, chain.item_p_list[0][states[:, 0] + 1])
    p4 = np.minimum(1-p5, chain.item_p_list[1][states[:, 1] + 1])
    advanced = np.minimum(states+1, np.asarray(chain.pity_state_list)-1)
    s5 = advanced.copy()
    s5[:, 0] = 0
    if chain.remove_pity:
        s5[:, 1:] = 0
    s4 = advanced.copy()
    s4[:, 1:] = 0
    shape = (chain.space.N, chain.space.N)
    h5 = sp.csr_matrix((p5, (chain.space.states_to_ids(s5), ids)), shape=shape)
    h4 = sp.csr_matrix((p4, (chain.space.states_to_ids(s4), ids)), shape=shape)
    return h5, h4


def four_star_waiting_distribution(
    pool: str = 'character', *, target_share: float = 1.0,
    start: str = 'zero', item_pity: int = 0, four_star_pity: int = 0,
    reset_by_five_star: bool = True, max_steps: int = 1000,
) -> FiniteDist:
    """任意/指定四星的等待分布，可选零进度或刚获得目标后的长期起点。

    target_share 是目标占全部四星的比例；默认1为任意四星，双UP合计50%
    且均分时指定目标填0.25。所有四星均重置四星计数，非目标四星也一样。
    start='zero' 使用给定 item_pity、four_star_pity；start='after_target'
    使用稳态命中后状态，需两项 pity 参数均为0。
    PMF只计算至max_steps，tail_mass保留剩余质量；exp/var通过吸收链线性
    方程求无限时域矩，不是截断后归一化的矩。
    """
    target_share = _fraction(target_share, 'target_share')
    max_steps = _integer(max_steps, 'max_steps')
    item_pity = _integer(item_pity, 'item_pity')
    four_star_pity = _integer(four_star_pity, 'four_star_pity')
    chain = _chain(pool, reset_by_five_star)
    _, h4 = _hit_matrices(chain)
    hit = target_share * h4
    miss = chain.transition.P - hit
    hit_prob = np.asarray(hit.sum(axis=0)).ravel()
    if start == 'zero':
        if item_pity >= chain.pity_state_list[0] or four_star_pity >= chain.pity_state_list[1]:
            raise ValueError('保底进度超出有效范围。')
        initial = chain.space.delta([item_pity, four_star_pity, 0])
    elif start == 'after_target':
        if item_pity or four_star_pity:
            raise ValueError('after_target 起点不能同时指定保底进度。')
        weighted = np.asarray(hit @ chain.stationary_distribution).ravel()
        initial = weighted / float(weighted.sum())
    else:
        raise ValueError("start 必须是 'zero' 或 'after_target'。")
    system = (sp.eye(chain.space.N, format='csc') - miss.T).tocsc()
    means = spsolve(system, np.ones(chain.space.N))
    seconds = spsolve(system, 2*means-1)
    mean = float(initial @ means)
    variance = float(initial @ seconds - mean**2)
    alive = initial.copy()
    pmf = np.zeros(max_steps+1)
    for t in range(1, max_steps+1):
        pmf[t] = hit_prob @ alive
        alive = miss @ alive
    return FiniteDist(
        pmf, trim_tail_zeros=False, exp=mean, var=variance,
        tail_mass=float(alive.sum()),
        metadata={'start': start, 'target_share': target_share,
                  'moment_source': 'absorbing_chain_linear_solve',
                  'item_pity': item_pity, 'four_star_pity': four_star_pity},
    )


def four_star_before_five_star_probability(
    pool: str = 'character', *, target_share: float,
    item_pity: int = 0, four_star_pity: int = 0,
    reset_by_five_star: bool = True,
) -> float:
    """从给定保底进度出发，先获得目标四星、后获得下一个五星的概率。

    五星与四星互斥；命中目标四星即成功吸收，先出五星则失败吸收。
    非目标四星仍正常重置四星计数。最多推进到下一个五星硬保底。
    """
    target_share = _fraction(target_share, 'target_share')
    item_pity = _integer(item_pity, 'item_pity')
    four_star_pity = _integer(four_star_pity, 'four_star_pity')
    chain = _chain(pool, reset_by_five_star)
    if item_pity >= chain.pity_state_list[0] or four_star_pity >= chain.pity_state_list[1]:
        raise ValueError('保底进度超出有效范围。')
    h5, h4 = _hit_matrices(chain)
    target = h4 * target_share
    miss = chain.transition.P - h5 - target
    win_prob = np.asarray(target.sum(axis=0)).ravel()
    alive = chain.space.delta([item_pity, four_star_pity, 0])
    result = 0.0
    for _ in range(chain.pity_state_list[0]-item_pity):
        result += float(win_prob @ alive)
        alive = miss @ alive
    return result
