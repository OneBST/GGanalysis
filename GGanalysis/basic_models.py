import numpy as np
from scipy.stats import binom
from GGanalysis.distribution_1d import (
    FiniteDist, _cost_prefix, _geometric_prefixes, _geometric_sum, cdf2dist,
)
from GGanalysis.gacha_layers import BernoulliLayer, CouponCollectorLayer, GachaLayer, PityLayer, _sum_moments
from GGanalysis.markov.coupon_collection import GeneralCouponCollection
from typing import Any, Union

__all__ = [
    'GachaModel', 'CommonGachaModel', 'BernoulliGachaModel', 'CouponCollectorModel',
    'PityCouponCollectorModel', 'DualPityCouponCollectorModel', 'GeneralCouponCollectorModel',
    'PityModel', 'DualPityModel', 'PityBernoulliModel', 'DualPityBernoulliModel',
]

def _independent_draws(
    item_num: int, multi_dist: bool, first: FiniteDist, *later: FiniteDist,
    max_pull: int | None = None,
) -> FiniteDist | list[FiniteDist]:
    """按顺序组合相互独立的等待，最后一个间隔可重复。各模型自行处理零目标。

    传 first、full 表示首件有初始条件，第二件起完全重置。若第二件仍有
    特殊条件，可传 first、second、full。只有第一件时无需计算后续间隔。
    max_pull 可限制中间分布长度。花费非负，删去超预算项不影响后续预算内结果。
    """
    def within_budget(d: FiniteDist) -> FiniteDist:
        if max_pull is None:
            return d
        # 全零前缀在卷积中会被压成一格。有表外质量时仍保留查询范围。
        if len(d) < max_pull + 1 and not d.tail_mass:
            return d
        return _cost_prefix(d, max_pull + 1)

    first = within_budget(first)
    if item_num == 1:
        return [FiniteDist.delta(0), first] if multi_dist else first
    intervals = (first, *(within_budget(d) for d in later[:item_num - 1]))
    if multi_dist:
        result = [FiniteDist.delta(0), first]
        for i in range(1, item_num):
            step = intervals[min(i, len(intervals) - 1)]
            prev = result[-1]
            dist = prev * step
            dist.exp, dist.var = prev.exp + step.exp, prev.var + step.var
            result.append(within_budget(dist))
        return result

    prefix, cycle = intervals[:-1], intervals[-1]
    repeats = item_num - len(prefix)
    dist = cycle if repeats == 1 else cycle ** repeats
    for step in reversed(prefix):
        dist = step * dist
    dist.exp = sum(d.exp for d in prefix) + repeats * cycle.exp
    dist.var = sum(d.var for d in prefix) + repeats * cycle.var
    return within_budget(dist)


def _guaranteed_by(dist: FiniteDist, pull: int) -> FiniteDist:
    """第 pull 抽仍未出则强制命中。输入等待分布须已覆盖保底前的所有抽次。"""
    if pull < 1:
        raise ValueError("保底剩余抽数须为正")
    if pull == 1 and dist[0] == 0:
        return FiniteDist([0., 1.], tail_mass=0.)
    if pull >= len(dist) and not dist.tail_mass:
        return dist
    if pull > len(dist):
        raise ValueError("等待分布未覆盖保底前的抽次")
    # 直接合并保底及以后各项，避免用 1 - CDF 消掉很小的尾概率。
    p = dist.dist
    return FiniteDist(np.r_[p[:pull], p[pull:].sum() + (dist.tail_mass or 0.)], tail_mass=0.)


class GachaModel:
    '''所有抽卡模型的基类'''
    pass

class CommonGachaModel(GachaModel):
    '''组合首次条件分布与后续 IID 周期的抽卡模型。

    正目标数 n 的分布为 ``c * f ** (n - 1)``，其中 c 为首次条件分布，
    f 为完整重置后的分布。首次花费须与后续周期独立，后续周期须 IID。
    '''
    def __init__(self) -> None:
        self.layers: list[GachaLayer] = []

    def __call__(self, item_num: int = 1, multi_dist: bool = False,
                 *args: Any, **kwds: Any) -> FiniteDist | list[FiniteDist]:
        """返回获得 item_num 个目标的花费分布。

        正目标数且 multi_dist=True 时返回含零目标项的列表。
        零目标总是直接返回零花费分布。
        """
        if item_num == 0:
            return FiniteDist.delta(0)
        params = self._build_parameter_list(*args, **kwds)
        full, first = self._forward(params, first_only=item_num == 1)
        if full is None:
            return _independent_draws(item_num, multi_dist, first)
        return _independent_draws(item_num, multi_dist, first, full)

    def _build_parameter_list(self) -> list[dict]:
        """按层顺序给出首次条件参数，无参数的层使用空字典。"""
        return [{} for _ in self.layers]

    def _forward(self, parameter_list: list[dict] | None = None, *,
                 first_only: bool = False) -> tuple[FiniteDist | None, FiniteDist]:
        """单目标只需末层的条件分布，中间层仍须提供完整重置周期。"""
        if parameter_list is None:
            parameter_list = self._build_parameter_list()
        pair = self._before_last(parameter_list)
        last = self.layers[-1]
        if first_only:
            return None, last._forward(pair, False, **parameter_list[-1])
        return last(pair, **parameter_list[-1])

    def _before_last(self, params: list[dict]) -> tuple[FiniteDist, FiniteDist] | None:
        """生成最外层筛选或集齐之前的完整周期和首个条件周期。"""
        pair = None
        for layer, kwargs in zip(self.layers[:-1], params[:-1], strict=True):
            pair = layer(pair, **kwargs)
        return pair

    def _layer_moments(self, item_num: int, **conditions) -> tuple[float, float]:
        """沿层传播均值和方差，最外层只在多目标时计算重置周期。"""
        if item_num == 0:
            return 0., 0.
        full = first = (1., 0.)
        params = self._build_parameter_list(**conditions)
        for i, (layer, kwargs) in enumerate(zip(self.layers, params, strict=True)):
            mean, var, zero = layer._count_moments(**kwargs)
            first = _sum_moments((mean, var), full, first, zero)
            if item_num == 1 and i == len(self.layers)-1:
                return first
            mean, var, zero = layer._count_moments()
            full = _sum_moments((mean, var), full, full, zero)
        return _sum_moments((item_num, 0.), full, first)


class _IIDModel(CommonGachaModel):
    def moments(self, item_num: int = 1, **conditions) -> tuple[float, float]:
        """返回累计花费的 (期望, 方差)，无需构造累计分布。

        item_num 为非负目标数，conditions 为本模型的垫抽等初始条件关键字。
        要求首件后完整重置；不接受 multi_dist。
        """
        if item_num < 0:
            raise ValueError('目标数不能为负')
        return self._layer_moments(item_num, **conditions)


class _CollectionModel(CommonGachaModel):
    def _collect(self, initial_types: int, target_types: int | None, multi_dist: bool,
                 calc_pull: int | None, **progress: int) -> FiniteDist | list[FiniteDist]:
        layer = self.layers[-1]
        target = layer.types if target_types is None else target_types
        stages = layer._stages(initial_types, target)
        if not stages:
            return [FiniteDist.delta(0) for _ in range(target + 1)] if multi_dist else FiniteDist.delta(0)
        params = self._build_parameter_list(initial_types=initial_types, target_types=target, **progress)
        pair = self._before_last(params)
        if pair is None:
            full = first = FiniteDist.delta(1)
        else:
            full, first = pair
        if calc_pull is None:
            result = _geometric_sum(full, first, stages, layer.e_error, layer.max_dist_len,
                                    multi_dist=multi_dist)
        else:
            result = _geometric_prefixes(full, first, stages, calc_pull, multi_dist)
        if multi_dist:
            # 列表按总种数索引，已经拥有的各档都不需要再抽。
            return [FiniteDist.delta(0) for _ in range(initial_types)] + result
        return result

    def moments(self, initial_types: int = 0, **conditions) -> tuple[float, float]:
        """返回集齐一次的 (期望, 方差)，无需计算分布。

        initial_types 为已有种数，目标种数 target_types 和垫抽按模型以关键字传入。
        """
        return self._layer_moments(1, initial_types=initial_types, **conditions)


class BernoulliGachaModel(GachaModel):
    """每抽独立、成功率固定的等待时间模型。"""

    def __init__(self, p: float, e_error: float = 1e-8, max_dist_len: int = 100_000) -> None:
        self.p = p
        self.e_error = e_error
        self.max_dist_len = max_dist_len

    def moments(self, item_num: int = 1) -> tuple[float, float]:
        """返回获得 item_num 个目标的完整 (期望, 方差)。"""
        return item_num / self.p, item_num * (1 - self.p) / self.p**2

    def __call__(self, item_num: int, calc_pull: int | None = None) -> FiniteDist:
        """calc_pull 限制输出到第几抽。省略时按期望的尾部相对误差选长。"""
        if item_num == 0:
            return FiniteDist.delta(0)
        mean, var = self.moments(item_num)
        limit = calc_pull
        if limit is None:
            limit = max(int(mean), 2)
            # 第 k 次成功在 t 的概率乘 t/E[T]，等于第 k+1 次成功在 t+1 的概率。
            # 用二项 CDF 直接求剩余期望占比，选好长度后只生成一次分布。
            while limit <= self.max_dist_len and binom.cdf(item_num, limit + 1, self.p) >= self.e_error:
                limit *= 2
        pmf = np.zeros(limit + 1)
        pmf[1:] = self.p * binom.pmf(item_num - 1, np.arange(limit), self.p)
        tail = float(binom.cdf(item_num - 1, limit, self.p))
        return FiniteDist(pmf, exp=mean, var=var, tail_mass=tail, trim_tail_zeros=calc_pull is None)


class CouponCollectorModel(_CollectionModel):
    """每抽以 group_p 的概率获得目标组内物品，item_types 种物品等概率。"""
    def __init__(self, item_types, e_error=1e-6, max_dist_len=1e5, *,
                 group_p: float = 1.) -> None:
        super().__init__()
        self.layers.append(CouponCollectorLayer(item_types, None, e_error, max_dist_len, group_p=group_p))
    
    def __call__(self, initial_types: int = 0, target_types: int | None = None,
                 *, multi_dist: bool = False, calc_pull: int | None = None) -> FiniteDist | list[FiniteDist]:
        """求达到目标总种数的花费。multi_dist 按总种数返回列表，calc_pull 限制到指定抽次（含）。"""
        return self._collect(initial_types, target_types, multi_dist, calc_pull)

    def _build_parameter_list(self, initial_types: int = 0, target_types: int = None) -> list[dict]:
        return [{'initial_types': initial_types, 'target_types': target_types}]
    
class PityCouponCollectorModel(_CollectionModel):
    """每次底层命中以 group_p 的概率获得目标组内物品，item_types 种物品等概率。"""
    def __init__(self, pity_p, item_types, e_error=1e-6, max_dist_len=1e5, *,
                 group_p: float = 1.) -> None:
        super().__init__()
        self.layers.append(PityLayer(pity_p))
        self.layers.append(CouponCollectorLayer(item_types, None, e_error, max_dist_len, group_p=group_p))
    
    def __call__(self, initial_types: int = 0, item_pity = 0, target_types: int | None = None,
                 *, multi_dist: bool = False, calc_pull: int | None = None) -> FiniteDist | list[FiniteDist]:
        """求达到目标总种数的花费。multi_dist 按总种数返回列表，calc_pull 限制到指定抽次（含）。"""
        return self._collect(initial_types, target_types, multi_dist, calc_pull,
                             item_pity=item_pity)

    def _build_parameter_list(self, item_pity: int = 0, initial_types: int = 0, target_types: int = None) -> list[dict]:
        return [
            {'item_pity': item_pity},
            {'initial_types': initial_types, 'target_types': target_types},
        ]
    
class DualPityCouponCollectorModel(_CollectionModel):
    """第二层每次命中以 group_p 的概率获得目标组内物品，item_types 种物品等概率。"""
    def __init__(self, pity_p1, pity_p2, item_types, e_error=1e-6, max_dist_len=1e5, *,
                 group_p: float = 1.) -> None:
        super().__init__()
        self.layers.append(PityLayer(pity_p1))
        self.layers.append(PityLayer(pity_p2))
        self.layers.append(CouponCollectorLayer(item_types, None, e_error, max_dist_len, group_p=group_p))
    
    def __call__(self, initial_types: int = 0, item_pity = 0, up_pity: int = 0, target_types: int | None = None,
                 *, multi_dist: bool = False, calc_pull: int | None = None) -> FiniteDist | list[FiniteDist]:
        """求达到目标总种数的花费。multi_dist 按总种数返回列表，calc_pull 限制到指定抽次（含）。"""
        return self._collect(initial_types, target_types, multi_dist, calc_pull,
                             item_pity=item_pity, up_pity=up_pity)

    def _build_parameter_list(self, item_pity: int = 0, up_pity: int = 0, initial_types: int = 0, target_types: int = None) -> list[dict]:
        return [
            {'item_pity': item_pity},
            {'item_pity': up_pity},
            {'initial_types': initial_types, 'target_types': target_types},
        ]

class GeneralCouponCollectorModel(GachaModel):
    '''不均等概率集齐道具抽卡类'''
    def __init__(self, p_list: Union[list, np.ndarray], item_name: list[str]=None, e_error = 1e-6, max_dist_len = 1e5) -> None:
        super().__init__()
        self.e_error = e_error
        self.max_dist_len = max_dist_len
        self.model = GeneralCouponCollection(p_list, item_name)

    def __call__(self, init_item: list | None = None, target_item: list | None = None, *,
                 calc_pull: int | None = None) -> FiniteDist:
        """指定已有物品与目标集合。calc_pull 限定逐抽递推的预算，保留完整期望。"""
        if init_item is None:
            init_state = self.model.default_init_state
        else:
            init_state = self.model.encode_state_number(init_item)
        if target_item is None:
            target_state = self.model.default_target_state
        else:
            target_state = self.model.encode_state_number(target_item)
        output_E = self.model.get_expectation(init_state, target_state)
        if output_E == 0:
            return FiniteDist([1], exp=0, tail_mass=0)
        if calc_pull is not None:
            if calc_pull < 0:
                raise ValueError('calc_pull 不能为负')
            cdf = self.model.get_collection_p(calc_pull, init_state, target_state)
            return FiniteDist(np.diff(cdf, prepend=0.), cdf=cdf, exp=output_E,
                              tail_mass=max(0., 1. - cdf[-1]), trim_tail_zeros=False)
        cdf_iterator = self.model.iter_collection_p(init_state, target_state)
        cdf = [next(cdf_iterator)]
        partial_E = 0.0
        test_len = max(int(output_E), 2)
        pull = 0
        while True:
            pull += 1
            current_cdf = next(cdf_iterator)
            partial_E += pull * (current_cdf - cdf[-1])
            cdf.append(current_cdf)
            if pull < test_len:
                continue
            calc_error = abs(partial_E-output_E)/output_E
            if calc_error < self.e_error or pull > self.max_dist_len:
                if pull > self.max_dist_len:
                    print('Warning: distribution is too long! len:', pull, 'Error:', calc_error)
                output_dist = cdf2dist(np.asarray(cdf))
                output_dist.exp = output_E
                return output_dist
            test_len *= 2

class PityModel(_IIDModel):
    '''带保底抽卡类'''
    def __init__(self, pity_p) -> None:
        super().__init__()
        self.layers.append(PityLayer(pity_p))
    
    def __call__(self, item_num: int = 1, multi_dist: bool = False, item_pity = 0) -> Union[FiniteDist, list]:
        return super().__call__(item_num, multi_dist, item_pity)

    def _build_parameter_list(self, item_pity: int = 0) -> list[dict]:
        return [{'item_pity': item_pity}]

class DualPityModel(_IIDModel):
    '''双重保底抽卡类'''
    def __init__(self, pity_p1, pity_p2) -> None:
        super().__init__()
        self.layers.append(PityLayer(pity_p1))
        self.layers.append(PityLayer(pity_p2))

    def __call__(self, item_num: int = 1, multi_dist: bool = False, item_pity = 0, up_pity = 0) -> Union[FiniteDist, list]:
        return super().__call__(item_num, multi_dist, item_pity, up_pity)

    def _build_parameter_list(self, item_pity: int = 0, up_pity: int = 0) -> list[dict]:
        return [{'item_pity': item_pity}, {'item_pity': up_pity}]

class _BernoulliFilterModel(_IIDModel):
    """最后一层按固定概率筛选，之前的保底层合成首次与重置等待。"""

    def _filtered(self, item_num: int, multi_dist: bool, calc_pull: int | None,
                  **progress: int) -> FiniteDist | list[FiniteDist]:
        if item_num == 0:
            return FiniteDist.delta(0)
        if calc_pull is None and item_num > 1 and not multi_dist:
            # 完整分布只求最后一份时，沿用独立周期的卷积幂。
            return super().__call__(item_num, multi_dist, **progress)
        full, first = self._before_last(self._build_parameter_list(**progress))
        layer = self.layers[-1]
        if calc_pull is None:
            return _geometric_sum(full, first, [layer.p] * item_num, layer.e_error, layer.max_dist_len,
                                  multi_dist=multi_dist)
        if not multi_dist and 0 <= calc_pull < item_num and not full[0] and not first[0]:
            mean, var = self._layer_moments(item_num, **progress)
            return FiniteDist(np.zeros(calc_pull + 1), trim_tail_zeros=False, tail_mass=1., exp=mean, var=var)
        return _geometric_prefixes(full, first, [layer.p] * item_num, calc_pull, multi_dist)


class PityBernoulliModel(_BernoulliFilterModel):
    '''保底伯努利抽卡类'''
    def __init__(self, pity_p, p, e_error = 1e-8, max_dist_len=1e5) -> None:
        super().__init__()
        self.layers.append(PityLayer(pity_p))
        self.layers.append(BernoulliLayer(p, e_error, max_dist_len))

    def __call__(self, item_num: int = 1, multi_dist: bool = False, item_pity: int = 0, *,
                 calc_pull: int | None = None) -> FiniteDist | list[FiniteDist]:
        """返回指定份数的花费分布。calc_pull 限制到指定抽次（含），保留完整矩与尾质量。"""
        return self._filtered(item_num, multi_dist, calc_pull, item_pity=item_pity)

    def _build_parameter_list(self, item_pity: int = 0) -> list[dict]:
        return [{'item_pity': item_pity}, {}]

class DualPityBernoulliModel(_BernoulliFilterModel):
    '''双重保底伯努利类'''
    def __init__(self, pity_p1, pity_p2, p, e_error = 1e-8, max_dist_len=1e5) -> None:
        super().__init__()
        self.layers.append(PityLayer(pity_p1))
        self.layers.append(PityLayer(pity_p2))
        self.layers.append(BernoulliLayer(p, e_error, max_dist_len))
    
    def __call__(self, item_num: int = 1, multi_dist: bool = False, item_pity: int = 0,
                 up_pity: int = 0, *, calc_pull: int | None = None) -> FiniteDist | list[FiniteDist]:
        """返回指定份数的花费分布。calc_pull 限制到指定抽次（含），两层进度只影响首轮。"""
        return self._filtered(item_num, multi_dist, calc_pull, item_pity=item_pity, up_pity=up_pity)

    def _build_parameter_list(self, item_pity: int = 0, up_pity: int = 0) -> list[dict]:
        return [{'item_pity': item_pity}, {'item_pity': up_pity}, {}]
