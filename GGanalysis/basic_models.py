import numpy as np
from GGanalysis.gacha_layers import _sum_moments
from scipy.stats import binom
from GGanalysis.distribution_1d import FiniteDist, calc_expectation, cdf2dist
from GGanalysis.gacha_layers import BernoulliLayer, CouponCollectorLayer, PityLayer
from GGanalysis.markov.coupon_collection import GeneralCouponCollection
from typing import Union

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
        super().__init__()
        # 初始化抽卡层
        self.layers = []
        # 在本层中定义抽卡层
    
    def __call__(self, item_num: int=1, multi_dist: bool=False, *args: any, **kwds: any) -> Union[FiniteDist, list]:
        '''返回指定目标数量的花费分布。

        ``item_num > 0`` 且 ``multi_dist=True`` 时返回含零目标项的列表。
        ``item_num=0`` 时无论 multi_dist 如何均返回零花费 FiniteDist。
        '''
        parameter_list = self._build_parameter_list(*args, **kwds)
        # 如果没有对 _build_parameter_list 进行定义就输入参数，报错
        if args != () and kwds != {} and parameter_list is None:
            raise Exception('Parameters is not defined.')
        # 如果 item_num 为 0，则返回 1 分布
        if item_num == 0:
            return FiniteDist([1])
        # 如果 multi_dist 参数为真，返回抽取 [1, 抽取个数] 个道具的分布列表
        if multi_dist:
            return self._get_multi_dist(item_num, parameter_list)
        # 其他情况正常返回
        return self._get_dist(item_num, parameter_list)

    # 用于输入参数解析，生成每层对应参数列表
    def _build_parameter_list(self, *args: any, **kwds: any) -> list:
        parameter_list = []
        for i in range(len(self.layers)):
            parameter_list.append([[], {}])
        return parameter_list

    # 输入 [完整分布, 条件分布] 指定抽取个数，返回抽取 [1, 抽取个数] 个道具的分布列表
    def _get_multi_dist(self, end_pos: int, parameter_list: list=None):
        input_dist = self._forward(parameter_list)
        ans_list = [FiniteDist([1]), input_dist[1]]
        for i in range(1, end_pos):
            # 添加新的一层并设定方差与期望
            ans_list.append(ans_list[i] * input_dist[0])
            ans_list[i+1].exp = input_dist[1].exp + input_dist[0].exp * i
            ans_list[i+1].var = input_dist[1].var + input_dist[0].var * i
        return ans_list

    # 返回单个分布
    def _get_dist(self, item_num: int, parameter_list: list=None):
        ans_dist = self._forward(parameter_list)
        if item_num == 1:
            return ans_dist[1]
        ans: FiniteDist = ans_dist[1] * ans_dist[0] ** (item_num - 1)
        ans.exp = ans_dist[1].exp + ans_dist[0].exp * (item_num - 1)
        ans.var = ans_dist[1].var + ans_dist[0].var * (item_num - 1)
        return ans

    # 根据多层信息计算获取物品分布列
    def _forward(self, parameter_list: list=None):
        ans_dist = None
        # 没有输入参数返回默认分布
        if parameter_list is None:
            for layer in self.layers:
                ans_dist = layer(ans_dist)
            return ans_dist
        # 有输入参数则将分布逐层推进
        for parameter, layer in zip(parameter_list, self.layers):
            ans_dist = layer(ans_dist, *parameter[0], **parameter[1])
        return ans_dist

    def _layer_moments(self, item_num: int, **conditions) -> tuple[float, float]:
        """沿抽卡层只传递均值和方差。首件以外均使用完整重置分支。"""
        if item_num == 0:
            return 0., 0.
        full = first = (1., 0.)
        for layer, (args, kwargs) in zip(self.layers, self._build_parameter_list(**conditions)):
            mean, var, zero = layer._count_moments(*args, **kwargs)
            first = _sum_moments((mean, var), full, first, zero)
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

    def _build_parameter_list(self, initial_types: int = 0, target_types: int = None) -> list:
        parameter_list = [
            [[], {'initial_types':initial_types, 'target_types':target_types}],
        ]
        return parameter_list
    
class PityCouponCollectorModel(_CollectionModel):
    '''道具保底均等概率集齐道具抽卡类'''
    def __init__(self, pity_p, item_types, e_error = 1e-6, max_dist_len = 1e5) -> None:
        super().__init__()
        self.layers.append(PityLayer(pity_p))
        self.layers.append(CouponCollectorLayer(item_types, None, e_error, max_dist_len))
    
    def __call__(self, initial_types: int = 0, item_pity = 0, target_types: int = None) -> Union[FiniteDist, list]:
        return super().__call__(1, False, item_pity, initial_types, target_types)

    def _build_parameter_list(self, item_pity: int=0, initial_types: int = 0, target_types: int = None) -> list:
        parameter_list = [
            [[], {'item_pity':item_pity}],
            [[], {'initial_types':initial_types, 'target_types':target_types}],
        ]
        return parameter_list
    
class DualPityCouponCollectorModel(_CollectionModel):
    '''道具保底均等概率集齐道具抽卡类'''
    def __init__(self, pity_p1, pity_p2, item_types, e_error = 1e-6, max_dist_len = 1e5) -> None:
        super().__init__()
        self.layers.append(PityLayer(pity_p1))
        self.layers.append(PityLayer(pity_p2))
        self.layers.append(CouponCollectorLayer(item_types, None, e_error, max_dist_len))
    
    def __call__(self, initial_types: int = 0, item_pity = 0, up_pity: int = 0, target_types: int = None) -> Union[FiniteDist, list]:
        return super().__call__(1, False, item_pity, up_pity, initial_types, target_types)

    def _build_parameter_list(self, item_pity: int = 0, up_pity:int = 0, initial_types: int = 0, target_types: int = None) -> list:
        parameter_list = [
            [[], {'item_pity':item_pity}],
            [[], {'item_pity':up_pity}],
            [[], {'initial_types':initial_types, 'target_types':target_types}],
        ]
        return parameter_list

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

    def _build_parameter_list(self, item_pity: int=0) -> list:
        parameter_list = [[[], {'item_pity':item_pity}]]
        return parameter_list

class DualPityModel(_IIDModel):
    '''双重保底抽卡类'''
    def __init__(self, pity_p1, pity_p2) -> None:
        super().__init__()
        self.layers.append(PityLayer(pity_p1))
        self.layers.append(PityLayer(pity_p2))

    def __call__(self, item_num: int = 1, multi_dist: bool = False, item_pity = 0, up_pity = 0) -> Union[FiniteDist, list]:
        return super().__call__(item_num, multi_dist, item_pity, up_pity)

    def _build_parameter_list(self, item_pity: int=0, up_pity: int=0) -> list:
        parameter_list = [
            [[], {'item_pity':item_pity}],
            [[], {'item_pity':up_pity}],
        ]
        return parameter_list

class PityBernoulliModel(_IIDModel):
    '''保底伯努利抽卡类'''
    def __init__(self, pity_p, p, e_error = 1e-8, max_dist_len=1e5) -> None:
        super().__init__()
        self.layers.append(PityLayer(pity_p))
        self.layers.append(BernoulliLayer(p, e_error, max_dist_len))

    def __call__(self, item_num: int = 1, multi_dist: bool = False, item_pity=0) -> Union[FiniteDist, list]:
        return super().__call__(item_num, multi_dist, item_pity)

    def _build_parameter_list(self, item_pity: int=0) -> list:
        parameter_list = [
            [[], {'item_pity':item_pity}],
            [[], {}],
        ]
        return parameter_list

class DualPityBernoulliModel(_IIDModel):
    '''双重保底伯努利类'''
    def __init__(self, pity_p1, pity_p2, p, e_error = 1e-8, max_dist_len=1e5) -> None:
        super().__init__()
        self.layers.append(PityLayer(pity_p1))
        self.layers.append(PityLayer(pity_p2))
        self.layers.append(BernoulliLayer(p, e_error, max_dist_len))
    
    def __call__(self, item_num: int = 1, multi_dist: bool = False, item_pity = 0, up_pity = 0) -> Union[FiniteDist, list]:
        return super().__call__(item_num, multi_dist, item_pity, up_pity)

    def _build_parameter_list(self, item_pity: int=0, up_pity: int=0) -> list:
        parameter_list = [
            [[], {'item_pity':item_pity}],
            [[], {'item_pity':up_pity}],
            [[], {}],
        ]
        return parameter_list
