"""明日方舟国服寻访，规则日期和适用范围见同目录 GACHA_MECHANICS.md。"""
from functools import cached_property
from typing import Any, Literal, Union

import numpy as np
from GGanalysis.distribution_1d import (
    FiniteDist, _cost_prefix, _geometric_recurrence, apply_fixed_rewards, cut_dist,
    linear_p_increase, p2dist, pad_zero,
)
from GGanalysis.gacha_layers import CouponCollectorLayer, PityLayer
from GGanalysis.joint_pity import JointPityModel
from GGanalysis.markov import PriorityPityChain
from GGanalysis.basic_models import CommonGachaModel, PityBernoulliModel, PityModel, _independent_draws
from GGanalysis.state_distribution import StateDist, StateKernel

__all__ = [
    'PITY_6STAR',
    'PITY_5STAR',
    'P_5STAR_AVG',
    'common_6star',
    'single_up_6star_old',
    'single_up_6star',
    'dual_up_specific_6star_old',
    'dual_up_specific_6star',
    'new_dual_up_specific_6star',
    'new_dual_up_both_6star',
    'new_first_dual_up_specific_6star',
    'limited_up_6star',
    'limited_up_6star_with_rewards',
    'limited_both_up_6star_with_rewards',
    'common_5star',
    'single_up_specific_5star',
    'dual_up_specific_5star',
    'triple_up_specific_5star',
    'limited_both_up_6star',
]

# 设置6星概率递增表
PITY_6STAR = linear_p_increase(0.02, 51, 0.02, hard_pity=99)
# 五星概率表。六星优先，并重置五星进度。
PITY_5STAR = np.zeros(42, dtype=float)
PITY_5STAR[1:16] = 0.08
PITY_5STAR[16:21] = np.arange(1, 6) * 0.02 + 0.08
PITY_5STAR[21:41] = np.arange(1, 21) * 0.04 + 0.18
PITY_5STAR[41] = 1
# 五星综合率的舍入值，实际分布由联合保底表计算。
P_5STAR_AVG = 0.08948

# 普通六星中指定一名 UP 的份额。选调和赠送按当期累计寻访次数独立结算。
_DUAL_SHARE = 0.25
_LIMITED_SHARE = 0.35
_SELECTION_PULLS = (150, 300)
_GIFT_PULLS = 300
_EXCHANGE_COST = 300

class AKLimitModel(CommonGachaModel):
    '''
    方舟限定池同时获取限定6星及陪跑6星模型
    
    - ``total_item_types`` 道具的总类别数
    - ``collect_item`` 收集道具的目标类别数
    '''
    def __init__(self, pity_p, p, total_item_types=2, collect_item=None, e_error=1e-8, max_dist_len=1e5) -> None:
        super().__init__()
        if collect_item is None:
            collect_item = total_item_types
        self.layers.append(PityLayer(pity_p))
        # 直接按缺少的种类计算本次六星带来新角色的概率，避免中间等待分布截断。
        self.layers.append(CouponCollectorLayer(total_item_types, collect_item, e_error, max_dist_len,
                                               group_p=p))

    def __call__(self, multi_dist: bool = False, item_pity=0, *args: Any, **kwds: Any) -> Union[FiniteDist, list]:
        return super().__call__(1, multi_dist, item_pity, *args, **kwds)

    def _build_parameter_list(self, item_pity: int = 0) -> list[dict]:
        return [{'item_pity': item_pity}, {}]


class HardTypePityDP:
    """首次抽到指定 UP 的等待时间。跨过选调档位后的首个六星使用该档概率。"""

    def __init__(self, item_pull_dist: FiniteDist, type_pity_gap: int, item_types: int = 2,
                 up_rate: float = 1, type_pull_shift: int = 0) -> None:
        self.item_pull_dist = item_pull_dist
        self.item_pity_pos = len(item_pull_dist) - 1
        self.type_pity_gap = type_pity_gap
        self.item_types = item_types
        self.up_rate = up_rate
        self.type_pull_shift = type_pull_shift
        if item_types <= 0 or self.item_pity_pos >= type_pity_gap:
            raise ValueError("类别数须为正，六星硬保底须短于选调间隔")

    def __call__(self, item_pity: int = 0, type_pity: int = 0) -> np.ndarray:
        # 六星间隔短于选调间隔，因此两次出货之间至多跨过一档。
        gap, shift = self.type_pity_gap, self.type_pull_shift
        limit = self.item_pity_pos + gap * self.item_types - type_pity + shift
        stage = np.maximum(np.arange(limit + 1) - 1 + type_pity - shift, 0) // gap
        natural = self.up_rate / self.item_types
        first = cut_dist(self.item_pull_dist, item_pity)[1:]
        full = self.item_pull_dist[1:]
        pending = np.zeros(limit + 1)
        hit = np.zeros(limit + 1)
        pending[0] = 1.
        for last in range(limit):
            if pending[last] == 0:
                continue
            wait = first if last == 0 else full
            nxt = slice(last + 1, min(last + len(wait), limit) + 1)
            rate = np.where(stage[nxt] == stage[last], natural, stage[nxt] / self.item_types)
            mass = pending[last] * wait[:len(rate)]
            hit[nxt] += mass * rate
            pending[nxt] += mass * (1 - rate)
        return hit


class AKHardPityModel(CommonGachaModel):
    """旧标准双 UP 的类型保底。首个目标到手后，后续按普通池计算。"""

    def __init__(self, no_type_pity_dist: FiniteDist, item_pull_dist: FiniteDist,
                 type_pity_gap: int, item_types: int = 2, up_rate: float = 1,
                 type_pull_shift: int = 0) -> None:
        super().__init__()
        self.DP_module = HardTypePityDP(item_pull_dist, type_pity_gap, item_types, up_rate, type_pull_shift)
        self.no_type_pity_dist = no_type_pity_dist
        self.type_pity_gap = type_pity_gap
        self.item_pull_dist = item_pull_dist
        self.type_pull_shift = type_pull_shift

    def __call__(self, item_num: int = 1, multi_dist: bool = False, item_pity: int = 0,
                 type_pity: int = 0) -> FiniteDist | list[FiniteDist]:
        if item_num == 0:
            return FiniteDist.delta(0)
        first = FiniteDist(self.DP_module(item_pity, type_pity))
        return _independent_draws(item_num, multi_dist, first, self.no_type_pity_dist)


class AKDirectionalModel(AKHardPityModel):
    """单次定向选调。提前抽到 UP 后重新累计，触发选调后本期不再有选调。"""

    def _first(self, item_pity: int, type_pity: int) -> StateDist:
        # 两列分别表示出货后仍有选调机会、已用掉选调机会。
        limit = self.type_pity_gap + self.type_pull_shift
        type_pity = min(type_pity, limit)
        p = self.DP_module(item_pity, type_pity)
        split = limit - type_pity + 1
        mass = np.zeros((len(p), 2))
        mass[:split, 0] = p[:split]
        mass[split:, 1] = p[split:]
        return StateDist(mass)

    @cached_property
    def _cycle(self) -> StateKernel:
        available = self._first(0, 0)
        ordinary = self.no_type_pity_dist
        kernel = np.zeros((max(len(available), len(ordinary)), 2, 2))
        kernel[:len(available), :, 0] = available.coeff
        kernel[:len(ordinary), 1, 1] = ordinary.dist
        return StateKernel(kernel)

    def __call__(self, item_num: int = 1, multi_dist: bool = False, item_pity: int = 0,
                 type_pity: int = 0) -> FiniteDist | list[FiniteDist]:
        if item_num == 0:
            return FiniteDist.delta(0)
        current = self._first(item_pity, type_pity)
        if not multi_dist:
            if item_num > 1:
                current = self._cycle.apply_power(int(item_num) - 1, current)
            return current.marginal_cost()
        result = [FiniteDist.delta(0), current.marginal_cost()]
        for _ in range(1, item_num):
            current = self._cycle @ current
            result.append(current.marginal_cost())
        return result


def _check_start(item_pity: int, max_pulls: int | None, tail_tol: float) -> None:
    if not 0 <= item_pity < len(PITY_6STAR)-1:
        raise ValueError('六星水位应在 0～98 之间')
    if max_pulls is not None and max_pulls < 0:
        raise ValueError('新增抽数上限不能为负')
    if max_pulls is None and not 0 < tail_tol < 1:
        raise ValueError('自动截断时 tail_tol 应在 0 和 1 之间')


def _selection_start(pulls: int, pity: int, used: int | None,
                     first_pick: Literal['A', 'B'] | float | None,
                     target: str) -> tuple[np.ndarray, int]:
    """四种进度依次为未兑现、首档给目标、首档给另一人、两档已兑。"""
    if used is None:
        used = sum(pulls-pity > threshold for threshold in _SELECTION_PULLS)
    weights = np.zeros(4)
    if used == 1:
        if first_pick is None:
            p = 0.  # 单目标旧入口默认至今未出目标。
        elif first_pick in ('A', 'B'):
            p = float(first_pick == target)
        else:
            p = float(first_pick) if target == 'A' else 1-float(first_pick)
            if not 0 <= p <= 1:
                raise ValueError('首档给 A 的概率应在 0 和 1 之间')
        weights[1:3] = p, 1-p
    elif used in (0, 2):
        weights[0 if used == 0 else 3] = 1.
    else:
        raise ValueError('已兑现选调档数应为 0、1 或 2')

    # 最后一次选调的最晚新增抽数。此前不按尾部阈值提前停止。
    through = 0
    for threshold in _SELECTION_PULLS[used:]:
        through = max(through, threshold-pulls) + len(PITY_6STAR)-1
    return weights, through


def _dual_six(six: np.ndarray, pulls: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将本抽六星分配到选调后的状态，依次返回目标、另一名 UP、非 UP 的质量。"""
    a = six * _DUAL_SHARE
    b = a.copy()
    off = six * (1-2*_DUAL_SHARE)
    # 先处理第二档，避免同一六星兑现两档。
    if pulls >= _SELECTION_PULLS[1]:
        a[3] += six[2]
        b[3] += six[1]
        a[1:3] = b[1:3] = off[1:3] = 0.
    if pulls >= _SELECTION_PULLS[0]:
        a[1] += six[0] * .5
        b[2] += six[0] * .5
        a[0] = b[0] = off[0] = 0.
    return a, b, off


def _copies(item_num: int, multi_dist: bool, item_pity: int, max_pulls: int | None,
            tail_tol: float, *, selection: tuple[np.ndarray, int],
            pulls: int) -> FiniteDist | list[FiniteDist]:
    """常驻双 UP 指定干员的逐份分布。选调兑现后保留对应分支。"""
    if item_num == 0:
        return FiniteDist.delta(0)
    _check_start(item_pity, max_pulls, tail_tol)
    p6 = PITY_6STAR[1:]
    weights, through = selection

    # 索引依次为选调分支、已得份数、连续未出六星抽数，达标后移出。
    alive = np.zeros((len(weights), item_num, len(p6)))
    alive[:, 0, item_pity] = weights
    pmf = [np.zeros(item_num)]
    t = 0
    while max_pulls is None or t < max_pulls:
        if max_pulls is None and (not alive.any() or (t >= through and alive.sum() <= tail_tol)):
            break
        hit, other, off = _dual_six(alive @ p6, pulls+t)
        alive[:, :, 1:] = alive[:, :, :-1] * (1-p6[:-1])
        alive[:, :, 0] = other + off
        alive[:, 1:, 0] += hit[:, :-1]
        pmf.append(hit.sum(axis=0))
        t += 1

    values = np.asarray(pmf).T
    remaining = np.cumsum(alive.sum(axis=(0, 2)))

    def result(i: int) -> FiniteDist:
        return FiniteDist(values[i], tail_mass=remaining[i], trim_tail_zeros=max_pulls is None)

    if multi_dist:
        return [FiniteDist.delta(0)] + [result(i) for i in range(item_num)]
    return result(-1)


def new_dual_up_specific_6star(
    item_num: int = 1, multi_dist: bool = False, item_pity: int = 0, type_pity: int = 0,
    *, first_pick: Literal['A', 'B'] | float | None = None, target: Literal['A', 'B'] = 'A',
    selections_used: int | None = None,
    max_pulls: int | None = None, tail_tol: float = 1e-13,
) -> FiniteDist | list[FiniteDist]:
    """计算常驻标准或中坚双 UP 池中，再获得指定六星若干份的抽数。

    Parameters
    ----------
    item_num, multi_dist
        额外需要的份数。multi_dist=True 且份数为正时返回从零份到目标份数的列表。
    item_pity, type_pity
        当前六星水位和本期已抽总数。水位可从同类上期继承，累计抽数不跨期。
    first_pick
        首档已兑现、第二档尚未兑现时，填首档给出的 'A' 或 'B'，也可填首档给
        A 的条件概率。省略时按此前从未获得目标，推断首档给了另一人。
    target
        两名 UP 中需要的一名，默认 'A'。
    selections_used
        本期已经兑现的档数（0、1、2），过线但未出六星的档位不算。
        默认按本期连续抽取推断。中途抽过其他共享水位的池时请显式传入。
    max_pulls, tail_tol
        最多计算的新增抽数。省略时覆盖两档选调，再递推至未完成概率不超过 tail_tol。

    Returns
    -------
    FiniteDist or list[FiniteDist]
        首次达到各份数的花费分布，tail_mass 记录仍未达到的概率。
    """
    if target not in ('A', 'B') or type_pity < 0:
        raise ValueError('请指定 A 或 B 及非负的本期累计抽数')
    selection = _selection_start(type_pity, item_pity, selections_used, first_pick, target)
    return _copies(item_num, multi_dist, item_pity, max_pulls, tail_tol,
                   selection=selection, pulls=type_pity)


def new_dual_up_both_6star(
    item_num_a: int = 1, item_num_b: int = 1, item_pity: int = 0, type_pity: int = 0,
    *, first_pick: Literal['A', 'B'] | float = .5, selections_used: int | None = None,
    max_pulls: int | None = None, tail_tol: float = 1e-13,
) -> FiniteDist:
    """返回常驻标准或中坚双 UP 同时达到两人份数目标的新增抽数分布。

    item_num_a、item_num_b 为 A、B 各自还缺的份数，0 表示该人已经达标。
    首档已兑且第二档未兑时，first_pick 填实际结果或首档给 A 的概率，默认等可能。
    六星水位、累计抽数、已兑现档数和截断设置同 new_dual_up_specific_6star。
    """
    if not item_num_a or not item_num_b:
        return new_dual_up_specific_6star(
            item_num_a + item_num_b, item_pity=item_pity, type_pity=type_pity,
            first_pick=first_pick, target='A' if item_num_a else 'B',
            selections_used=selections_used, max_pulls=max_pulls, tail_tol=tail_tol)
    _check_start(item_pity, max_pulls, tail_tol)
    weights, through = _selection_start(type_pity, item_pity, selections_used, first_pick, 'A')
    p6 = PITY_6STAR[1:]
    # 份数到达各自目标后封顶，重复获得仍会更新选调状态和水位。
    live = np.zeros((4, item_num_a+1, item_num_b+1, len(p6)))
    live[:, 0, 0, item_pity] = weights
    pmf = [0.]
    t = 0
    while max_pulls is None or t < max_pulls:
        if max_pulls is None and (not live.any() or (t >= through and live.sum() <= tail_tol)):
            break
        a, b, off = _dual_six(live @ p6, type_pity+t)
        live[..., 1:] = live[..., :-1] * (1-p6[:-1])
        reset = live[..., 0]
        reset[:] = off
        reset[:, 1:] += a[:, :-1]
        reset[:, -1] += a[:, -1]
        reset[:, :, 1:] += b[:, :, :-1]
        reset[:, :, -1] += b[:, :, -1]
        pmf.append(reset[:, -1, -1].sum())
        reset[:, -1, -1] = 0.
        t += 1
    return FiniteDist(pmf, tail_mass=live.sum(), trim_tail_zeros=max_pulls is None)


def _rewards(pulls: int, contracts: int | None, gift: bool, exchange: bool,
             gift_claimed: bool | None) -> tuple[int | None, int | None]:
    """返回赠送所需的新增抽数和可用契约余额。None 表示对应奖励不参与计算。"""
    if pulls < 0 or (contracts is not None and contracts < 0):
        raise ValueError('已抽次数和契约数不能为负')
    if gift_claimed is None:
        gift_claimed = pulls >= _GIFT_PULLS
    gift_at = max(0, _GIFT_PULLS-pulls) if gift and not gift_claimed else None
    balance = pulls % _EXCHANGE_COST if contracts is None else contracts
    return gift_at, balance if exchange else None


def _limited_until(item_num: int, item_pity: int, gift_at: int | None,
                   tail_tol: float) -> list[FiniteDist]:
    """关闭兑换时，用同一批自然分布定位截断点并裁剪各份结果。"""
    through = gift_at or 0
    mean, variance = limited_up_6star.moments(item_num, item_pity=item_pity)
    raw = _geometric_recurrence(
        common_6star(), common_6star(item_pity=item_pity), [_LIMITED_SHARE] * item_num,
        mean, variance, tail_tol, multi_dist=True, min_pull=through,
    )
    last = raw[item_num - int(gift_at is not None)]
    suffix = np.cumsum(last.dist[::-1]) + last.tail_mass
    length = max(through + 1, len(last) - int(np.searchsorted(suffix, tail_tol, side='right')))
    return [raw[0], *(_cost_prefix(d, length) for d in raw[1:])]


def limited_up_6star_with_rewards(
    item_num: int = 1, multi_dist: bool = False, item_pity: int = 0, *,
    pulls: int = 0, contracts: int | None = None, target: Literal['limited', 'other'] = 'limited',
    gift: bool = True, exchange: bool = True, gift_claimed: bool | None = None,
    max_pulls: int | None = None, tail_tol: float = 1e-13,
) -> FiniteDist | list[FiniteDist]:
    """计算常规限定池再获得当期指定 UP 六星的抽数，默认计一次赠送和每 300 契约兑换。

    Parameters
    ----------
    item_num, multi_dist, item_pity
        额外需要的份数、是否逐份返回、当前六星水位。
    pulls, contracts
        本期已抽次数与尚未花掉的契约数。默认每满 300 契约已兑换，余额为 pulls % 300。
    target
        'limited' 为当期限定，'other' 为另一名当期 UP，只有前者享受赠送。
    gift, exchange, gift_claimed
        是否计入一次性赠送、是否把可用契约全部兑换目标、是否已领赠送。
        默认已满 300 抽就视作已领。若已达标但未领，传 False 即可在零抽领取。
    max_pulls, tail_tol
        指定 max_pulls 时，正份数的分布保留到该抽，提前达标后补零。
        省略时算到保证达标，关闭兑换时覆盖待领赠送并按 tail_tol 截断。

    Returns
    -------
    FiniteDist or list[FiniteDist]
        各目标首次达成的新增抽数分布，可含零抽。未达标质量保存在 tail_mass。
    """
    if target not in ('limited', 'other'):
        raise ValueError("target 应为 'limited' 或 'other'")
    gift_at, balance = _rewards(pulls, contracts, gift and target == 'limited', exchange, gift_claimed)
    if item_num == 0:
        return FiniteDist.delta(0)
    _check_start(item_pity, max_pulls, tail_tol)

    # 每份兑换各占一档。可立即领取的档位记为 0，同抽赠送和兑换保留两个位置。
    positions = [] if gift_at is None else [gift_at]
    if balance is not None:
        positions.extend(max(0, k * _EXCHANGE_COST - balance) for k in range(1, item_num + 1))
    positions = sorted(positions)[:item_num]
    if max_pulls is not None:
        positions = [t for t in positions if t <= max_pulls]

    limit = positions[-1] if len(positions) == item_num else max_pulls
    if limit is None:
        raw = _limited_until(item_num, item_pity, gift_at, tail_tol)
    else:
        raw = limited_up_6star(item_num, True, item_pity, calc_pull=limit)
    # 预算内尚未发放奖励时，不能把自然出货的完整矩当作含赠送和兑换的矩。
    if not positions:
        for d in raw[1:]:
            d.exp = d.var = None
    dists = apply_fixed_rewards(raw, positions, finite_count=0)
    if max_pulls is not None:
        # 已在预算前必得的各份仍需支持按预算直接索引。
        for k, dist in enumerate(dists[1:], 1):
            if len(dist) <= max_pulls:
                dists[k] = FiniteDist(pad_zero(dist.dist, max_pulls + 1), tail_mass=dist.tail_mass,
                                      trim_tail_zeros=False)
    return dists if multi_dist else dists[-1]


def limited_both_up_6star_with_rewards(
    item_pity: int = 0, *, owned_limited: bool = False, owned_other: bool = False,
    pulls: int = 0, contracts: int | None = None, gift: bool = True, exchange: bool = True,
    gift_claimed: bool | None = None, max_pulls: int | None = None, tail_tol: float = 1e-13,
) -> FiniteDist:
    """返回当期两名 UP 各得一份所需的新增抽数分布。

    owned_limited、owned_other 分别表示已有当期限定、另一名当期 UP。
    其余参数同 limited_up_6star_with_rewards。保留契约到足够补齐所有缺口时再兑换，
    赠送的限定与已经获得的限定重复时不增加种类。tail_mass 为仍未集齐的概率。
    """
    _check_start(item_pity, max_pulls, tail_tol)
    gift_at, balance = _rewards(pulls, contracts, gift, exchange, gift_claimed)
    p6 = PITY_6STAR[1:]
    # 三行依次是两名都没有、只有限定、只有另一名 UP。集齐后移出。
    alive = np.zeros((3, len(p6)))
    if not (owned_limited and owned_other):
        alive[int(owned_limited)+2*int(owned_other), item_pity] = 1.
    pmf = []
    t = 0
    while max_pulls is None or t <= max_pulls:
        completed = 0.
        if t:
            six = alive @ p6
            to_up = six * _LIMITED_SHARE
            alive[:, 1:] = alive[:, :-1] * (1-p6[:-1])
            alive[:, 0] = six - 2*to_up
            alive[1:, 0] += to_up[0] + to_up[1:]
            completed = to_up[1:].sum()
        else:
            completed = float(owned_limited and owned_other)
        if t == gift_at:
            completed += alive[2].sum()
            alive[1] += alive[0]
            alive[[0, 2]] = 0.
        if balance is not None and balance+t >= _EXCHANGE_COST:
            start = 0 if balance+t >= 2*_EXCHANGE_COST else 1
            completed += alive[start:].sum()
            alive[start:] = 0.
        pmf.append(completed)
        if max_pulls is None and (not alive.any() or (balance is None and alive.sum() <= tail_tol)):
            break
        t += 1
    return FiniteDist(pmf, tail_mass=alive.sum(), trim_tail_zeros=max_pulls is None)


# 常规五星进度，六星同时重置五星。不计首十次特惠。
_chain = PriorityPityChain([PITY_6STAR, PITY_5STAR], extra_state=0, remove_pity=True)
common_5star = JointPityModel(_chain)
single_up_specific_5star = JointPityModel(_chain, target_share=0.5)
dual_up_specific_5star = JointPityModel(_chain, target_share=0.5/2)
triple_up_specific_5star = JointPityModel(_chain, target_share=0.6/3)

# 标准寻访单 UP，定向选调仅能在当期兑现一次。
common_6star = PityModel(PITY_6STAR)
single_up_6star_old = PityBernoulliModel(PITY_6STAR, 1 / 2)
single_up_6star = AKDirectionalModel(single_up_6star_old(1), p2dist(PITY_6STAR), type_pity_gap=150, item_types=1,
                                     up_rate=0.5)

# 旧双 UP 分别复现无选调、202/402 抽统计假说。现行规则用 new_dual_up_*。
dual_up_specific_6star_old = PityBernoulliModel(PITY_6STAR, _DUAL_SHARE)
dual_up_specific_6star = AKHardPityModel(dual_up_specific_6star_old(1), p2dist(PITY_6STAR), type_pity_gap=200,
                                         item_types=2, up_rate=0.5, type_pull_shift=1)
new_first_dual_up_specific_6star = new_dual_up_specific_6star

# 限定池自然出货。赠送和兑换由 *_with_rewards 处理。
limited_up_6star = PityBernoulliModel(PITY_6STAR, _LIMITED_SHARE)
limited_both_up_6star = AKLimitModel(PITY_6STAR, 2*_LIMITED_SHARE, total_item_types=2, collect_item=2)
