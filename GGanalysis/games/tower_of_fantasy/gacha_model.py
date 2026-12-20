"""幻塔国服正式服。固定周期保底、武器兑换与意志补缺，规则见 GACHA_MECHANICS.md。"""
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from itertools import combinations_with_replacement

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import binom, nbinom

from GGanalysis.basic_models import GachaModel
from GGanalysis.distribution_1d import FiniteDist
from GGanalysis.joint_pity import JointPityModel
from GGanalysis.markov import HitProcess, HitTransitionBuilder, PriorityPityChain, StateSpace, TransitionRewards
from GGanalysis.state_distribution import StateDist, StateKernel

__all__ = [
    "FixedPityModel", "common_ssr_weapon", "up_ssr_weapon", "common_ssr_matrix", "up_ssr_matrix",
    "common_sr_weapon", "weapon_with_exchange", "matrix_with_exchange", "matrix_set",
]

_UP = 0.5
_WEAPON_PRICE = 120
_MATRIX_PRICE = 80
_TAIL = 1e-14
# 武器 SR 递增表，等待时间与满星返还共用。
_SR = np.array([0.01] * 7 + [0.34, 0.67, 1.0])


@dataclass(frozen=True)
class FixedPityModel(GachaModel):
    """固定周期出 SSR，提前出货照常推进周期。

    Parameters
    ----------
    period : int
        每隔多少抽必出 SSR。
    base : float
        非保底抽的 SSR 概率。
    share : float
        每个 SSR 独立命中目标的条件概率，默认 1 表示任意 SSR。
    """
    period: int
    base: float
    share: float = 1.

    def __post_init__(self) -> None:
        if self.period < 1 or not 0 <= self.base <= 1 or not 0 < self.share <= 1:
            raise ValueError("保底周期须为正，基础率在 [0,1]，目标占比在 (0,1]")

    def _ssr_rate(self, index: int) -> float:
        """第 index 抽出任意 SSR 的概率。index 从 1 起，含本周期已有进度。"""
        return 1. if index % self.period == 0 else self.base

    @cached_property
    def process(self) -> HitProcess:
        """自然命中过程，状态为周期内已抽次数，命中和未命中都前进一格。"""
        space = StateSpace.from_shape([self.period])
        ids = np.arange(self.period)
        end = (ids + 1) % self.period
        p = np.array([self._ssr_rate(i + 1) for i in ids]) * self.share
        builder = HitTransitionBuilder(space, space, ids)
        builder.add_hit_many(ids, end, p)
        builder.add_miss_many(ids, end, 1-p)
        return builder.build(check=True)

    @cached_property
    def _cycle(self) -> tuple[StateKernel, float]:
        # 任意起点连续 period 抽都经过一个保底。若全未中，恰好回到原状态。
        # 条件于本轮至少命中一次，核保留首次命中的时间和结束位置。
        q = (1-self.share) * (1-self.base*self.share)**(self.period-1)
        return self.process.cycle_kernel(self.period) / (1-q), q

    @cached_property
    def _rewards(self) -> TransitionRewards:
        return TransitionRewards.from_events(self._cycle[0])

    def moments(self, item_num: int = 1, item_pity: int = 0) -> tuple[float, float]:
        """给定已有周期进度，返回自然获得 item_num 份目标的完整 (平均抽数, 方差)。"""
        start = self.process.full_space.delta([item_pity])
        mean, var = self._rewards.cumulative_moments(start, item_num)
        q = self._cycle[1]
        # 每件的完整空周期次数为以 0 起计的几何分布，与命中位置独立。
        return (mean + item_num*self.period*q/(1-q),
                var + item_num*self.period**2*q/(1-q)**2)

    def __call__(self, item_num: int = 1, multi_dist: bool = False, item_pity: int = 0,
                 *, max_pulls: int | None = None) -> FiniteDist | list[FiniteDist]:
        """返回自然获得指定数量目标的累计抽数分布，不含兑换。

        item_num 为目标件数，item_pity 为当前周期内已抽次数（0 至 period-1）。
        正目标且 multi_dist=True 时返回第 0 至 item_num 件的分布列表。
        max_pulls 指定最多保留到哪一抽，默认将剩余质量控制在约 1e-14 内。
        每个分布的 exp 和 var 都包含未截断的全部周期，tail_mass 记录余量。
        """
        if item_num == 0:
            return FiniteDist.delta(0)
        if item_num < 0 or (max_pulls is not None and max_pulls < 0):
            raise ValueError("件数和抽数不能为负")
        kernel, q = self._cycle
        joint = StateDist.delta(item_pity, self.period)
        results = [FiniteDist.delta(0)]
        for n in range(1, item_num + 1):
            joint = kernel @ joint
            if multi_dist or n == item_num:
                results.append(self._restore_misses(joint.marginal_cost(), n, q, max_pulls))
        return results if multi_dist else results[-1]

    def _restore_misses(self, d: FiniteDist, n: int, q: float, limit: int | None) -> FiniteDist:
        """n 次命中前跳过的完整空周期总数服从负二项分布，且独立于命中位置。"""
        if q == 0:
            end = len(d) if limit is None else limit + 1
            tail = d.dist[end:].sum() if d.dist[:end].any() else 1.
            return FiniteDist(d.dist[:end], exp=d.exp, var=d.var, tail_mass=tail)
        skipped = nbinom(n, 1-q)
        if limit is None:
            limit = len(d)-1 + int(skipped.isf(_TAIL))*self.period
        pmf = np.zeros(limit+1)
        weights = skipped.pmf(np.arange(limit//self.period + 1))
        for i, p in enumerate(weights):
            start = i*self.period
            length = min(len(d), len(pmf)-start)
            pmf[start:start+length] += p*d.dist[:length]
        # 小尾部直接累加生存概率；截止点过早时从小的表内概率算补集。
        hit = pmf.sum()
        tail = 1-hit if hit < .5 else d.dist @ skipped.sf((limit-np.arange(len(d)))//self.period)
        return FiniteDist(pmf, exp=d.exp + self.period*skipped.mean(),
                          var=d.var + self.period**2*skipped.var(), tail_mass=tail,
                          trim_tail_zeros=False)

    def item_num_dist(self, pull: int, item_pity: int = 0) -> FiniteDist:
        """投入 pull 抽的自然命中件数分布。item_pity 为本周期已有进度。"""
        if not 0 <= item_pity < self.period or pull < 0:
            raise ValueError("需给出有效周期进度及非负抽数")
        pity = (pull + item_pity)//self.period
        normal = pull - pity
        a = binom.pmf(np.arange(normal+1), normal, self.base*self.share)
        b = binom.pmf(np.arange(pity+1), pity, self.share)
        return FiniteDist(np.convolve(a, b), trim_tail_zeros=False)


common_ssr_weapon = FixedPityModel(80, 0.0075)
common_ssr_matrix = FixedPityModel(40, 0.017)
up_ssr_weapon = replace(common_ssr_weapon, share=_UP)
up_ssr_matrix = replace(common_ssr_matrix, share=_UP)

# SSR 固定周期，提前获得也重置 SR 进度。未出 SSR 时按 SR 表判定。
common_sr_weapon = JointPityModel(PriorityPityChain(
    [[0.] + [common_ssr_weapon._ssr_rate(i) for i in range(1, common_ssr_weapon.period + 1)],
     [0., *_SR]],
    extra_state=0, remove_pity=True, conditional=True, fixed_high=True,
))


def _with_exchange(model: FixedPityModel, price: int, item_num: int, multi_dist: bool,
                   item_pity: int, balance: int, sr_pity: int = 0, sr_maxed: bool = False,
                   off_banner_maxed: float = 0., reset_by_ssr: bool = True) -> FiniteDist | list[FiniteDist]:
    """以自然命中数乘单价加可用货币为进度，每次跨过整数倍单价即达成一份。"""
    if item_num == 0:
        return FiniteDist.delta(0)
    if item_num < 0 or balance < 0 or not 0 <= item_pity < model.period:
        raise ValueError("件数和余额须非负，垫抽须在周期内")
    cap = item_num * price
    steps = max(0, cap-balance)
    pmf = np.zeros((item_num, steps+1))
    pmf[:balance//price, 0] = 1.
    # 只保留未达最终目标的进度。满星 SR 返还开启时另记录 SR 水位。
    mass = np.zeros((cap, len(_SR) if sr_maxed else 1))
    if steps:
        mass[balance, sr_pity if sr_maxed else 0] = 1.
    for t in range(1, steps+1):
        ssr = model._ssr_rate(item_pity+t)
        target = ssr*model.share
        duplicate = (ssr-target)*off_banner_maxed
        following = np.zeros_like(mass)
        # 每抽领取 1 币。自然命中增加一份进度，可与兑换同时跨过两档。
        routes = [(1+price, target, reset_by_ssr), (11, duplicate, reset_by_ssr)]
        if sr_maxed:
            sr = (1-ssr)*_SR if reset_by_ssr else np.minimum(_SR, 1-ssr)
            other = ssr-target-duplicate
            routes.extend([(1, other, reset_by_ssr), (2, sr, True), (1, 1-ssr-sr, False)])
        else:
            routes.append((1, 1-target-duplicate, False))
        for gain, p, reset in routes:
            flow = mass*p
            totals = flow.sum(axis=1)
            for i, threshold in enumerate(range(price, cap+1, price)):
                pmf[i, t] += totals[max(0, threshold-gain):threshold].sum()
            if reset:
                following[gain:, 0] += totals[:-gain]
            else:
                following[gain:, 1:] += flow[:-gain, :-1]
                following[gain:, -1] += flow[:-gain, -1]
        mass = following
    if multi_dist:
        return [FiniteDist.delta(0)] + [FiniteDist(row, tail_mass=0.) for row in pmf]
    return FiniteDist(pmf[-1], tail_mass=0.)


def weapon_with_exchange(item_num: int = 1, multi_dist: bool = False, item_pity: int = 0,
                         *, balance: int = 0, sr_maxed: bool = False, sr_pity: int = 0,
                         off_banner_maxed: float = 0., reset_by_ssr: bool = True,
                         target_share: float = _UP
                         ) -> FiniteDist | list[FiniteDist]:
    """获得 item_num 份可兑换武器所需抽数，含自然命中和每 120 铸金兑换一份。

    multi_dist、item_pity 同自然抽取。balance 仅填本期可兑换该目标的铸金。
    target_share 是 SSR 中目标占比，默认限定 UP 的 50%。常驻指定武器须已解锁，
    并自行填写该目标的占比。假定本次目标所需的兑换额度充足。

    默认只计每抽一币。sr_maxed=True 按旧文假设每次 SR 再返 1 币，
    sr_pity 为 SR 已垫抽数（0～9）。off_banner_maxed 为每次歪出 SSR
    时恰好已满星的固定概率，满星再返 10 币。两种返还均不追踪背包演变。
    reset_by_ssr=True 时出 SSR 也重置 SR，未出 SSR 再按 SR 表抽取；
    False 时按 SR 表分配绝对概率，SSR 优先且挤占时 SR 保底顺延。
    """
    if not 0 <= sr_pity < len(_SR) or not 0 <= off_banner_maxed <= 1:
        raise ValueError("SR 水位须在 0～9，满星概率须在 0～1")
    model = replace(common_ssr_weapon, share=target_share)
    return _with_exchange(model, _WEAPON_PRICE, item_num, multi_dist, item_pity, balance,
                          sr_pity, sr_maxed, off_banner_maxed, reset_by_ssr)


def matrix_with_exchange(item_num: int = 1, multi_dist: bool = False, item_pity: int = 0,
                         *, balance: int = 0, target_share: float = _UP
                         ) -> FiniteDist | list[FiniteDist]:
    """获得 item_num 件目标意志的抽数分布，每 80 同池晶片可补一件。

    multi_dist、item_pity 同自然抽取。balance 是可用晶片，target_share 是
    SSR 中目标占比，默认限定套装任一部位。按指定部位集齐请用 matrix_set。
    """
    model = replace(common_ssr_matrix, share=target_share)
    return _with_exchange(model, _MATRIX_PRICE, item_num, multi_dist, item_pity, balance)


@lru_cache(maxsize=8)
def _matrix_transition(copies: int, ban: bool) -> tuple[list[tuple[int, ...]], csr_matrix]:
    """四个部位等概率，对各自缺口排序合并对称状态。另记录 0、1、2、3、≥4 件溢出。"""
    states = list(combinations_with_replacement(range(copies+1), 4))
    ids = {s: i for i, s in enumerate(states)}
    slots = range(1 if ban else 0, 4)
    rows, cols = [], []
    for i, state in enumerate(states):
        for j in slots:
            after = list(state)
            after[j] = max(0, after[j]-1)
            dest = ids[tuple(sorted(after))]
            for extra in range(5):
                cols.append(i*5 + extra)
                rows.append(dest*5 + min(4, extra + (state[j] == 0)))
    return states, csr_matrix((np.full(len(rows), 1/len(slots)), (rows, cols)),
                              shape=(len(states)*5,)*2)


def matrix_set(star: int = 0, item_pity: int = 0, *, owned: tuple[int, ...] = (0, 0, 0, 0),
               ban: bool = False, exchange: bool = True, balance: int = 0,
               weapon_box: bool = False, target_share: float = _UP,
               max_pulls: int | None = None) -> FiniteDist:
    """计算四部位都达到指定星级所需的意志抽数，达标时一次性兑换补缺。

    Parameters
    ----------
    star : int
        目标星级 0～3，每部位需 star+1 件。
    item_pity : int
        本周期已抽的意志次数，范围 0～39。
    owned : tuple[int, ...]
        四部位已持有的件数（含本体），超出部分不计入本次溢出。
    ban : bool
        每抽前封禁一个持有最多的部位，剩下三部位等概率。仅用于允许此操作的池。
    exchange, balance : bool, int
        是否按 80 晶片兑换一件所缺部位，及可用晶片余额。
    weapon_box : bool
        若已备有旧文 50 武器铸金换取的一个自选箱，可额外补一件，不计武器成本。
    target_share : float
        SSR 中目标套装占比，默认限定 UP 的 50%。常驻池需按目标套装另填。
    max_pulls : int or None
        计算截止抽数。默认算到晶片必能补齐；无兑换时算到剩余质量低于 1e-14。

    Returns
    -------
    FiniteDist
        达标抽数分布。tail_mass 为未达标概率，metadata['overflow'] 为截至计算
        上限已达标且自然抽取分别溢出 0、1、2、3、至少 4 件的联合概率。
        metadata['overflow_with_exchange'] 另计达标时未用掉的整次兑换和自选箱。
    """
    if not 0 <= star <= 3 or len(owned) != 4 or min(owned) < 0:
        raise ValueError("需要 0～3 星目标及四个部位的非负持有数")
    if not 0 <= item_pity < common_ssr_matrix.period or balance < 0:
        raise ValueError("意志垫抽须在 0～39，余额须非负")
    if max_pulls is not None and max_pulls < 0:
        raise ValueError("计算上限须非负")
    model = replace(common_ssr_matrix, share=target_share)
    missing = tuple(sorted(max(0, star+1-x) for x in owned))
    states, transition = _matrix_transition(star+1, ban)
    total = np.asarray(states).sum(axis=1)
    alive = np.zeros((len(states), 5))
    alive[states.index(missing), 0] = 1.
    overflow = np.zeros(5)
    with_exchange = np.zeros(5)
    pmf = []
    t = 0
    while True:
        # 每个预算先看抽出的物品，再用此刻可用的兑换次数补足所有缺口。
        available = int(weapon_box) + ((t+balance)//_MATRIX_PRICE if exchange else 0)
        done = total <= available
        finish = alive[done].sum(axis=0)
        pmf.append(finish.sum())
        overflow += finish
        # 本抽若同时自然补缺、凑齐下一次兑换，可能还剩一次未用的兑换。
        bins = np.minimum(4, available - total[done, None] + np.arange(5))
        with_exchange += np.bincount(bins.ravel(), weights=alive[done].ravel(), minlength=5)
        alive[done] = 0.
        remaining = alive.sum()
        if remaining == 0 or (max_pulls is not None and t >= max_pulls):
            break
        if not exchange and max_pulls is None and remaining < _TAIL:
            break
        t += 1
        p = model._ssr_rate(item_pity+t) * model.share
        alive = (1-p)*alive + p*(transition @ alive.ravel()).reshape(alive.shape)
    return FiniteDist(pmf, tail_mass=remaining, trim_tail_zeros=False,
                      metadata={"overflow": tuple(overflow), "overflow_with_exchange": tuple(with_exchange)})
