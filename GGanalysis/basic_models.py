import numpy as np
from scipy.stats import binom
from GGanalysis.distribution_1d import FiniteDist, calc_expectation, cdf2dist
from GGanalysis.gacha_layers import BernoulliLayer, CouponCollectorLayer, GachaLayer, PityLayer, _sum_moments
from GGanalysis.markov.coupon_collection import GeneralCouponCollection
from typing import Any, Union

__all__ = [
    'GachaModel', 'CommonGachaModel', 'BernoulliGachaModel', 'CouponCollectorModel',
    'PityCouponCollectorModel', 'DualPityCouponCollectorModel', 'GeneralCouponCollectorModel',
    'PityModel', 'DualPityModel', 'PityBernoulliModel', 'DualPityBernoulliModel',
]

class GachaModel(object):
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
        if item_num == 1:
            return [FiniteDist.delta(0), first] if multi_dist else first

        if multi_dist:
            results = [FiniteDist.delta(0), first]
            for i in range(1, item_num):
                dist = results[-1] * full
                dist.exp = first.exp + full.exp * i
                dist.var = first.var + full.var * i
                results.append(dist)
            return results
        dist = first * full ** (item_num - 1)
        dist.exp = first.exp + full.exp * (item_num - 1)
        dist.var = first.var + full.var * (item_num - 1)
        return dist

    def _build_parameter_list(self) -> list[dict]:
        """按层顺序给出首次条件参数，无参数的层使用空字典。"""
        return [{} for _ in self.layers]

    def _forward(self, parameter_list: list[dict] | None = None, *,
                 first_only: bool = False) -> tuple[FiniteDist | None, FiniteDist]:
        """单目标只需末层的条件分布，中间层仍须提供完整重置周期。"""
        if parameter_list is None:
            parameter_list = self._build_parameter_list()
        pair = None
        for i, (layer, params) in enumerate(zip(self.layers, parameter_list, strict=True)):
            if first_only and i == len(self.layers)-1:
                return None, layer._forward(pair, False, **params)
            pair = layer(pair, **params)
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
    def moments(self, initial_types: int = 0, **conditions) -> tuple[float, float]:
        """返回集齐一次的 (期望, 方差)，无需计算分布。

        initial_types 为已有种数，目标种数 target_types 和垫抽按模型以关键字传入。
        """
        return self._layer_moments(1, initial_types=initial_types, **conditions)


class BernoulliGachaModel(GachaModel):
    '''伯努利抽卡类'''
    def __init__(self, p, e_error = 1e-8, max_dist_len=1e5) -> None:
        super().__init__()
        self.p = p  # 伯努利试验概率
        self.e_error = e_error
        self.max_dist_len = max_dist_len

    def moments(self, item_num: int = 1) -> tuple[float, float]:
        """返回固定独立成功率下获得 item_num 个目标的完整 (期望, 方差)。"""
        return item_num / self.p, item_num * (1-self.p) / self.p**2

    def __call__(self, item_num: int, calc_pull: int=None) -> FiniteDist:
        '''
            返回获得 item_num 个目标所需抽数的分布。
            calc_pull 表示计算的最高抽数，高于此不计算；不指定则自动选择长度。
        '''
        if item_num == 0:
            return FiniteDist.delta(0)
        output_E, output_D = self.moments(item_num)
        if calc_pull is None:
            test_len = max(int(output_E), 2)
            while True:
                x = np.arange(test_len+1)
                output_dist = self.p * (binom.pmf(item_num-1, x-1, self.p))
                output_dist[0] = 0
                output_dist = FiniteDist(output_dist)
                calc_error = abs(calc_expectation(output_dist)-output_E)/output_E
                if calc_error < self.e_error or test_len > self.max_dist_len:
                    if test_len > self.max_dist_len:
                        print('Warning: distribution is too long! len:', test_len, 'Error:', calc_error)
                    output_dist.tail_mass = max(0.0, 1.0 - float(np.sum(output_dist.dist)))
                    output_dist.exp = output_E
                    output_dist.var = output_D
                    return output_dist
                test_len *= 2
        # 指定长度时不内嵌理论方差和期望
        x = np.arange(calc_pull+1)
        output_dist = self.p * (binom.pmf(item_num-1, x-1, self.p))
        output_dist[0] = 0
        return FiniteDist(output_dist, trim_tail_zeros=False,
                          tail_mass=float(binom.cdf(item_num-1, calc_pull, self.p)))


class CouponCollectorModel(_CollectionModel):
    '''均等概率集齐道具抽卡类'''
    def __init__(self, item_types, e_error = 1e-6, max_dist_len = 1e5) -> None:
        super().__init__()
        self.layers.append(CouponCollectorLayer(item_types, None, e_error, max_dist_len))
    
    def __call__(self, initial_types: int = 0, target_types: int = None) -> Union[FiniteDist, list]:
        return super().__call__(1, False, initial_types, target_types)

    def _build_parameter_list(self, initial_types: int = 0, target_types: int = None) -> list[dict]:
        return [{'initial_types': initial_types, 'target_types': target_types}]
    
class PityCouponCollectorModel(_CollectionModel):
    '''道具保底均等概率集齐道具抽卡类'''
    def __init__(self, pity_p, item_types, e_error = 1e-6, max_dist_len = 1e5) -> None:
        super().__init__()
        self.layers.append(PityLayer(pity_p))
        self.layers.append(CouponCollectorLayer(item_types, None, e_error, max_dist_len))
    
    def __call__(self, initial_types: int = 0, item_pity = 0, target_types: int = None) -> Union[FiniteDist, list]:
        return super().__call__(1, False, item_pity, initial_types, target_types)

    def _build_parameter_list(self, item_pity: int = 0, initial_types: int = 0, target_types: int = None) -> list[dict]:
        return [
            {'item_pity': item_pity},
            {'initial_types': initial_types, 'target_types': target_types},
        ]
    
class DualPityCouponCollectorModel(_CollectionModel):
    '''道具保底均等概率集齐道具抽卡类'''
    def __init__(self, pity_p1, pity_p2, item_types, e_error = 1e-6, max_dist_len = 1e5) -> None:
        super().__init__()
        self.layers.append(PityLayer(pity_p1))
        self.layers.append(PityLayer(pity_p2))
        self.layers.append(CouponCollectorLayer(item_types, None, e_error, max_dist_len))
    
    def __call__(self, initial_types: int = 0, item_pity = 0, up_pity: int = 0, target_types: int = None) -> Union[FiniteDist, list]:
        return super().__call__(1, False, item_pity, up_pity, initial_types, target_types)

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

    def __call__(self, init_item: list=None, target_item: list=None) -> FiniteDist:
        # 输入处理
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

class PityBernoulliModel(_IIDModel):
    '''保底伯努利抽卡类'''
    def __init__(self, pity_p, p, e_error = 1e-8, max_dist_len=1e5) -> None:
        super().__init__()
        self.layers.append(PityLayer(pity_p))
        self.layers.append(BernoulliLayer(p, e_error, max_dist_len))

    def __call__(self, item_num: int = 1, multi_dist: bool = False, item_pity=0) -> Union[FiniteDist, list]:
        return super().__call__(item_num, multi_dist, item_pity)

    def _build_parameter_list(self, item_pity: int = 0) -> list[dict]:
        return [{'item_pity': item_pity}, {}]

class DualPityBernoulliModel(_IIDModel):
    '''双重保底伯努利类'''
    def __init__(self, pity_p1, pity_p2, p, e_error = 1e-8, max_dist_len=1e5) -> None:
        super().__init__()
        self.layers.append(PityLayer(pity_p1))
        self.layers.append(PityLayer(pity_p2))
        self.layers.append(BernoulliLayer(p, e_error, max_dist_len))
    
    def __call__(self, item_num: int = 1, multi_dist: bool = False, item_pity = 0, up_pity = 0) -> Union[FiniteDist, list]:
        return super().__call__(item_num, multi_dist, item_pity, up_pity)

    def _build_parameter_list(self, item_pity: int = 0, up_pity: int = 0) -> list[dict]:
        return [{'item_pity': item_pity}, {'item_pity': up_pity}, {}]
