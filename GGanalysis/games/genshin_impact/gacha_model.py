'''
    四星默认卷积长期间隔，joint_4star 保留五星进度和类别状态。
    当期 UP 与非 UP 候选互斥。

    捕获明光采用双计数器猜想，B 计数器触发概率为拟合值，不代表已确认机制。
    常驻五星角色/武器类别入口包含平稳机制。
'''
import numpy as np
from typing import Union
from GGanalysis.distribution_1d import FiniteDist, _cost_prefix, linear_p_increase
from functools import cached_property
from GGanalysis.markov import (
    StateSpace, TransitionBuilder, HitTransitionBuilder, HitProcessAnalysis,
    ChainAnalysis, PriorityPityChain, StateRewards,
)
from GGanalysis.markov.transition import validate_steps
from .four_star import FOUR_STAR_UP, joint_4star
from .standard_pity import StandardGenshin5starModel
from GGanalysis.gacha_layers import MarkovLayer, PityLayer, _random_sum, _sum_moments
from GGanalysis.joint_pity import JointPityModel
from GGanalysis.basic_models import (
    DualPityBernoulliModel, DualPityModel, GachaModel, PityModel, _IIDModel, _independent_draws,
)

__all__ = [
    'PITY_5STAR',
    'PITY_4STAR',
    'PITY_W5STAR',
    'PITY_W4STAR',
    'CR_P',
    'CR_B_P',

    'common_5star',
    'common_4star',
    'joint_4star',
    'standard_5star_character',
    'standard_5star_weapon',
    'up_5star_character',
    'up_4star_character',
    'up_4star_specific_character',
    'common_5star_weapon',
    'common_4star_weapon',
    'up_5star_weapon',
    'up_5star_ep_weapon',
    'up_4star_weapon',
    'up_4star_specific_weapon',
    
    'classic_standard_5star_character_in_up',
    'classic_standard_5star_weapon_in_up',
    'classic_up_5star_character',
    'classic_up_5star_ep_weapon',
    'classic_up_5star_specific_weapon',

    'ClassicGenshinCommon5starInUPpoolModel',
    'CapturingRadianceModel',
    'StandardGenshin5starModel',
]

# 原神普通5星保底概率表
PITY_5STAR = linear_p_increase(0.006, 74, 0.06, hard_pity=90)
# 原神普通4星保底概率表
PITY_4STAR = linear_p_increase(0.051, 9, 0.51, hard_pity=10)
# 原神武器池5星保底概率表
PITY_W5STAR = linear_p_increase(0.007, 63, 0.07, hard_pity=77)
# 原神武器池4星保底概率表
PITY_W4STAR = linear_p_increase(0.06, 8, 0.6, hard_pity=9)
# 捕获明光计数器模型触发概率，此处定义为触发明光概率P，非等效UP概率。等效UP概率为 P+(1-P)/2=0.5+P/2
CR_P = [0, 0, 0, 1]
# 双计数器猜想：B 在 0～5 不触发，6～9 使用拟合值，10 起必触发。
CR_B_P = [0, 0, 0, 0, 0, 0, 0.01, 0.05, 0.25, 0.99, 1]

# 5.0前命定值为2的定轨获取特定UP5星武器
class ClassicGenshin5starEPWeaponModel(_IIDModel):
    def __init__(self) -> None:
        super().__init__()
        self.state_num = {'get':0, 'fate0pity':1, 'fate1':2, 'fate1pity':3, 'fate2':4}
        state_trans = [
            ['get', 'get', 0.375],
            ['get', 'fate1', 0.375],
            ['get', 'fate1pity', 0.25],
            ['fate0pity', 'get', 0.5],
            ['fate0pity', 'fate1', 0.5],
            ['fate1', 'get', 0.375],
            ['fate1', 'fate2', 1-0.375],
            ['fate1pity', 'get', 0.5],
            ['fate1pity', 'fate2', 0.5],
            ['fate2', 'get', 1]
        ]
        builder = TransitionBuilder(StateSpace.from_shape([len(self.state_num)]), backend="dense")
        for source, destination, probability in state_trans:
            builder.add(self.state_num[source], self.state_num[destination], probability)
        M = builder.build(check=True).P
        self.layers.append(PityLayer(PITY_W5STAR))
        self.layers.append(MarkovLayer(M))

    def __call__(self, item_num: int = 1, multi_dist: bool = False, item_pity = 0, up_pity = 0, fate_point = 0) -> Union[FiniteDist, list]:
        return super().__call__(item_num, multi_dist, item_pity, up_pity, fate_point)

    def _build_parameter_list(self, item_pity: int=0, up_pity: int=0, fate_point: int=0) -> list[dict]:
        if fate_point >= 2:
            begin_pos = 4
        elif fate_point == 1 and up_pity == 1:
            begin_pos = 3
        elif fate_point == 1 and up_pity == 0:
            begin_pos = 2
        elif fate_point == 0 and up_pity == 1:
            begin_pos = 1
        else:
            begin_pos = 0
        return [{'item_pity': item_pity}, {'begin_pos': begin_pos}]


class ClassicGenshinCommon5starInUPpoolLayer(MarkovLayer):
    """旧活动池歪到指定常驻五星所需的五星次数。"""

    def __init__(self, up_rate: float = 0.5, standard_item: int = 8, dp_length: int = 500,
                 need_type: int = 1, max_dist_len: int = 100_000) -> None:
        self.up_rate = up_rate
        self.standard_item = standard_item
        self.dp_length = dp_length
        self.need_type = min(need_type, standard_item)
        self.max_dist_len = int(max_dist_len)
        # 列为上一金，行为下一金，依次为目标常驻、UP、其他常驻。
        # 歪到任何常驻后下一金必为 UP，只有上一金为 UP 时才可能歪。
        target = (1 - up_rate) * self.need_type / standard_item
        other = (1 - up_rate) * (standard_item - self.need_type) / standard_item
        super().__init__(np.array([[0., target, 0.], [1., up_rate, 1.], [0., other, 0.]]),
                         p_error=None, max_steps=dp_length)

    def calc_5star_number_dist(self, is_last_up: bool = False) -> FiniteDist:
        """返回距下一个目标常驻还需的五星数，超过 dp_length 的概率保留在尾部。"""
        return self._count_dist(int(is_last_up))

    def _forward(self, input: tuple[FiniteDist, FiniteDist] | None, full_mode: bool,
                 is_last_up: bool = False) -> FiniteDist:
        out = super()._forward(input, full_mode, int(is_last_up and not full_mode))
        if input is None or len(out) <= self.max_dist_len:
            return out
        limited = _cost_prefix(out, self.max_dist_len)
        limited.metadata = {"method": "truncated", "truncation_length": self.max_dist_len,
                            "moment_source": "theoretical"}
        return limited

    def _count_moments(self, is_last_up: bool = False) -> tuple[float, float, float]:
        return super()._count_moments(int(is_last_up))


class ClassicGenshinCommon5starInUPpoolModel(_IIDModel):
    """旧活动池指定常驻五星。dp_length 限制五星次数，max_dist_len 限制单件抽数表长。"""

    def __init__(self, up_rate: float = 0.5, standard_item: int = 8, dp_length: int = 500,
                 need_type: int = 1, max_dist_len: int = 100_000, *,
                 pity_p: np.ndarray | None = None) -> None:
        super().__init__()
        self.layers.append(PityLayer(PITY_5STAR if pity_p is None else pity_p))
        self.layers.append(ClassicGenshinCommon5starInUPpoolLayer(
            up_rate, standard_item, dp_length, need_type, max_dist_len))

    def __call__(self, item_num: int = 1, multi_dist: bool = False, item_pity: int = 0,
                 is_last_up: bool = False) -> FiniteDist | list[FiniteDist]:
        return super().__call__(item_num, multi_dist, item_pity, is_last_up)

    def _build_parameter_list(self, item_pity: int = 0, is_last_up: bool = False) -> list[dict]:
        return [{'item_pity': item_pity}, {'is_last_up': is_last_up}]


class CapturingRadianceModel(GachaModel):
    """捕获明光双计数器猜想：五星层上的状态为 (A,B,大保底)。

    默认初态 A=1、B=3。小保底的直接明光概率取 cr_p[A] 与 cr_b_p[B]
    较大者；默认 A 仅在 3 时强制触发，其他情况只由 B 控制。
    未触发明光的剩余概率均分给普通不歪和歪；不是歪后救回概率。
    普通不歪令 A-1、B-2（最低零），歪令 A+1、B+3；明光重置至 (1,3)。
    大保底仅清除保证标记，不更新 A、B。B 参数为用户提供的拟合猜想。

    pity5_p 是五星保底概率表；cr_p 长度为 4，cr_b_p 长度为 11，
    最后一项均须为 1。B>=10 直接明光；歪后暂存的 B 最大为 12。
    """
    def __init__(self, pity5_p=PITY_5STAR, cr_p=CR_P, *, cr_b_p=CR_B_P) -> None:
        self.common_5star = PityModel(pity5_p)
        self.cr_p = np.array(cr_p, dtype=float, copy=True)
        self.cr_b_p = np.array(cr_b_p, dtype=float, copy=True)
        for table, length in ((self.cr_p, 4), (self.cr_b_p, 11)):
            if (table.shape != (length,) or not np.all(np.isfinite(table)) or
                    np.any(table < 0) or np.any(table > 1) or table[-1] != 1):
                raise ValueError("明光概率表须为指定长度的概率向量，末项为 1。")
            table.flags.writeable = False

    @cached_property
    def _analysis(self) -> HitProcessAnalysis:
        full = StateSpace.from_shape([4, 13, 2])
        boundary = StateSpace.from_shape([4, 13])
        embed = [full.state_to_id([a, b, 0]) for a in range(4) for b in range(13)]
        builder = HitTransitionBuilder(full, boundary, embed)
        for a in range(4):
            for b in range(13):
                source = full.state_to_id([a, b, 0])
                c = max(self.cr_p[a], self.cr_b_p[min(b, 10)])
                builder.add_hit(source, boundary.state_to_id([1, 3]), c)
                builder.add_hit(source, boundary.state_to_id([max(a-1, 0), max(b-2, 0)]), (1-c)/2)
                if c < 1:
                    builder.add_miss(source, full.state_to_id([a+1, b+3, 1]), (1-c)/2)
                builder.add_hit(full.state_to_id([a, b, 1]), boundary.state_to_id([a, b]), 1)
        return HitProcessAnalysis(builder.build(check=True), max_steps=2)

    def _initial(self, up_pity: int, cr_counter: int, cr_counter_b: int) -> np.ndarray:
        validate_steps(cr_counter)
        validate_steps(cr_counter_b)
        if up_pity not in (0, 1) or cr_counter > 3 or cr_counter_b > 12:
            raise ValueError("up_pity 为 0/1，A 为 0～3，B 为 0～12。")
        if up_pity and cr_counter == 0:
            raise ValueError("up_pity 数值与 cr_counter 数值矛盾")
        return self._analysis.process.full_space.delta([cr_counter, cr_counter_b, int(up_pity)])

    def _get_cr_5star_dist(self, item_num: int, up_pity: int = 0,
                          cr_counter: int = 1, cr_counter_b: int = 3) -> FiniteDist:
        return self._analysis.nth_state_dist(
            item_num, self._initial(up_pity, cr_counter, cr_counter_b), method="direct",
        ).marginal_cost()

    def _to_pulls(self, count_dist: FiniteDist, item_pity: int) -> FiniteDist:
        # 五星等待周期 IID，只有首个五星使用当前水位的条件分布。
        f_dist = self.common_5star(1)
        c_dist = self.common_5star(1, item_pity=item_pity)
        return _random_sum(count_dist, f_dist, c_dist)

    def moments(self, item_num: int = 1, item_pity: int = 0, up_pity: int = 0,
                cr_counter: int = 1, cr_counter_b: int = 3) -> tuple[float, float]:
        """返回累计抽数的 (期望, 方差)，初态与目标数同模型调用。

        用状态核传播五星次数的矩，再按首个五星水位和后续独立周期换算抽数。
        """
        if item_num == 0:
            return 0., 0.
        count = self._analysis.moments(item_num, self._initial(up_pity, cr_counter, cr_counter_b))
        return _sum_moments(count, self.common_5star.moments(),
                            self.common_5star.moments(item_pity=item_pity))

    @cached_property
    def _small_pity_up_rate(self) -> float:
        process = self._analysis.process
        chain = ChainAnalysis(process.transition)
        stationary = chain.long_run_state(self._initial(0, 1, 3))
        small = (process.full_space.ids_to_states(np.arange(process.full_space.N))[:, 2] == 0)
        up = np.asarray(process.hit.sum(axis=0)).ravel()
        rewards = StateRewards(process.full_space, {"small": small, "small_up": small*up})
        values = rewards.expectation(stationary)
        return values["small_up"] / values["small"]

    def small_pity_up_rate(self) -> float:
        """返回长期小保底 UP 胜率，不计大保底；默认拟合参数约为 0.5526916771。

        为初态 (A=1,B=3) 所在长期类的结果，不是指定当前计数器的下一次胜率。
        若需含大保底的五星 UP 比例，可用 1/(2-p) 转换本返回值 p。
        """
        return self._small_pity_up_rate

    def __call__(self, item_num: int = 1, multi_dist: bool = False, item_pity: int = 0,
                 up_pity: int = 0, cr_counter: int = 1, cr_counter_b: int = 3) -> Union[FiniteDist, list]:
        """返回获得 item_num 件 UP 的抽数分布，cr_counter 和 cr_counter_b 分别为 A、B。

        item_pity 为五星水位，up_pity=1 为大保底。multi_dist=True 返回
        0～item_num 件的分布列表；零件沿用旧接口，直接返回零花费 FiniteDist。
        首次与后续 UP 之间保留 A、B 状态，不假设 UP 获得周期 IID。
        """
        validate_steps(item_num)
        if item_num == 0:
            return FiniteDist([1])
        initial = self._initial(up_pity, cr_counter, cr_counter_b)
        if not multi_dist:
            joint = self._analysis.nth_state_dist(item_num, initial, method="direct")
            return self._to_pulls(joint.marginal_cost(), item_pity)
        return [FiniteDist([1])] + [self._to_pulls(joint.marginal_cost(), item_pity)
                                   for joint in self._analysis.iter_state_dists(item_num, initial, method="direct")]

class EpitomizedPathModel(GachaModel):
    """5.0 起的神铸定轨。已有武器池大保底只影响首把，满命定值优先。"""

    def __init__(self, pity_p1, pity_p2, pity_p3) -> None:
        self.base_model = DualPityModel(pity_p1, pity_p2)
        self.up_pity_model = DualPityModel(pity_p1, pity_p3)

    def __call__(self, item_num: int = 1, multi_dist: bool = False, item_pity: int = 0,
                 ep_pity: int = 0, up_pity: int = 0) -> FiniteDist | list[FiniteDist]:
        if not up_pity or ep_pity or not item_num:
            return self.base_model(item_num, multi_dist, item_pity, ep_pity)
        first = self.up_pity_model(item_pity=item_pity)
        full = self.base_model() if item_num > 1 else first
        return _independent_draws(item_num, multi_dist, first, full)

    def moments(self, item_num: int = 1, item_pity: int = 0, ep_pity: int = 0,
                up_pity: int = 0) -> tuple[float, float]:
        """返回定轨武器累计抽数的期望和方差，参数同抽数分布入口。"""
        if not up_pity or ep_pity or not item_num:
            return self.base_model.moments(item_num, item_pity=item_pity, up_pity=ep_pity)
        mean, var = self.up_pity_model.moments(item_pity=item_pity)
        extra_mean, extra_var = self.base_model.moments(item_num - 1)
        return mean + extra_mean, var + extra_var


# 定义获取星级物品的模型
common_5star = PityModel(PITY_5STAR)
common_4star = JointPityModel(PriorityPityChain([PITY_5STAR, PITY_4STAR], extra_state=0))
# 定义原神角色池模型
classic_up_5star_character = DualPityModel(PITY_5STAR, [0, 0.5, 1])
up_5star_character = CapturingRadianceModel(PITY_5STAR)
standard_5star_character = StandardGenshin5starModel(PITY_5STAR, "character")
standard_5star_weapon = StandardGenshin5starModel(PITY_5STAR, "weapon")
up_4star_character, up_4star_specific_character = common_4star.featured(*FOUR_STAR_UP["character"])
# 定义原神武器池模型
WEAPON_UP_RATE = 0.75
common_5star_weapon = PityModel(PITY_W5STAR)
common_4star_weapon = JointPityModel(PriorityPityChain([PITY_W5STAR, PITY_W4STAR], extra_state=0))
up_5star_weapon = DualPityModel(PITY_W5STAR, [0, WEAPON_UP_RATE, 1])
up_5star_ep_weapon_old = DualPityModel(PITY_W5STAR, [0, 0.375, 1])
up_5star_ep_weapon = EpitomizedPathModel(PITY_W5STAR, [0, WEAPON_UP_RATE / 2, 1], [0, 0.5, 1])

classic_up_5star_ep_weapon = ClassicGenshin5starEPWeaponModel()  # 2.0后至5.0前命定值为2的有定轨武器池
classic_up_5star_specific_weapon = DualPityBernoulliModel(PITY_W5STAR, [0, 0.75, 1], 1/2)  # 2.0前无定轨的武器池
up_4star_weapon, up_4star_specific_weapon = common_4star_weapon.featured(*FOUR_STAR_UP["weapon"])
# 5.0前从UP池中获取常驻角色计算
classic_standard_5star_character_in_up = ClassicGenshinCommon5starInUPpoolModel(up_rate=0.5, standard_item=7, dp_length=300, need_type=1)
classic_standard_5star_weapon_in_up = ClassicGenshinCommon5starInUPpoolModel(
    up_rate=0.75, standard_item=10, dp_length=800, need_type=1, pity_p=PITY_W5STAR)

if __name__ == '__main__':
    # print(up_5star_character(1, cr_counter=3).exp)
    # print(classic_up_5star_specific_weapon(1).exp)
    # print(common_5star(1).exp)
    # print(common_5star_weapon(1).exp*(2-0.375))
    
    item_num = 2
    item_pity = 0
    ep_pity = 1

    print(up_5star_ep_weapon(item_num, item_pity=item_pity).exp)
    print(up_5star_ep_weapon(item_num, item_pity=item_pity, ep_pity=ep_pity, up_pity=0).exp)
    print(up_5star_ep_weapon_old(item_num, item_pity=item_pity, up_pity=ep_pity).exp)
    print(up_5star_ep_weapon(item_num, item_pity=item_pity, ep_pity=ep_pity, up_pity=1).exp)
