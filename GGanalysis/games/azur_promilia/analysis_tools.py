"""蓝色星原的五星十连统计、四星等待时间和五星前获得概率。"""
from numbers import Integral

import numpy as np

from GGanalysis.distribution_1d import FiniteDist
from GGanalysis.joint_pity import JointPityModel
from GGanalysis.markov import PriorityPityChain, stationary_item_count_distribution
from .gacha_model import PITY_5STAR, PITY_W5STAR, PITY_4STAR, common_4star, common_4star_weapon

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
    gold = _pity5(pool)
    if reset_by_five_star:
        return common_4star.chain if pool == 'character' else common_4star_weapon.chain
    return PriorityPityChain([gold, PITY_4STAR], extra_state=0)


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
        'three_star_rate': float(1 - rates.sum()),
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
    if item_pity >= chain.pity_state_list[0] or four_star_pity >= chain.pity_state_list[1]:
        raise ValueError('保底进度超出有效范围。')
    model = JointPityModel(chain, target_share=target_share)
    dist = model.joint(high_pity=item_pity, item_pity=four_star_pity, start=start,
                       max_steps=max_steps, tail_tol=0)
    dist.metadata = {'start': start, 'target_share': target_share,
                     'moment_source': 'absorbing_chain_linear_solve',
                     'item_pity': item_pity, 'four_star_pity': four_star_pity}
    return dist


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
    target = chain.hit_matrix(1) * target_share
    miss = chain.transition.P - chain.hit_matrix(0) - target
    win_prob = np.asarray(target.sum(axis=0)).ravel()
    alive = chain.space.delta([item_pity, four_star_pity])
    result = 0.0
    for _ in range(chain.pity_state_list[0]-item_pity):
        result += float(win_prob @ alive)
        alive = miss @ alive
    return result
