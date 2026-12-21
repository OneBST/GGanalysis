'''
    四星默认卷积长期间隔，joint_4star 保留五星进度和类别状态。
    当期 UP 与非 UP 候选互斥。

    捕获明光的触发概率由小保底前的明光计数决定。
    常驻五星角色/武器类别入口包含平稳机制。
'''
import numpy as np
from typing import Sequence, Union
from GGanalysis.distribution_1d import FiniteDist, _cost_prefix, linear_p_increase
from functools import cached_property
from GGanalysis.markov import (
    StateSpace, TransitionBuilder, HitTransitionBuilder, HitProcessAnalysis,
    PriorityPityChain,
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
# 小保底直接触发明光的概率。剩余概率平分给普通 UP 和非 UP。
_CR_RESET = 3
CR_P = (0., 0., 0., 0., 0., 0., .01, .05, .25, 1.)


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
    """角色活动祈愿。五星层保留明光计数和大保底标记。

    pity5_p 为五星保底表，cr_p 按明光计数 0～9 给出小保底直接触发明光的概率。
    计数初始为 3，普通命中减 2，歪加 3，触发明光重置为 3，大保底不改变计数。
    """

    def __init__(self, pity5_p=PITY_5STAR, *, cr_p: Sequence[float] = CR_P) -> None:
        self.common_5star = PityModel(pity5_p)
        table = np.array(cr_p, dtype=float, copy=True)
        if table.shape != (len(CR_P),) or not np.all((0 <= table) & (table <= 1)) or table[-1] != 1:
            raise ValueError("明光概率表须覆盖计数 0～9，末项为 1。")
        table.flags.writeable = False
        self.cr_p = table

    @cached_property
    def _analysis(self) -> HitProcessAnalysis:
        size = len(self.cr_p)
        full = StateSpace.from_shape([size, 2])
        boundary = StateSpace.from_shape([size])
        # 每次获得 UP 后回到小保底，边界状态的编号即为明光计数。
        small = [full.state_to_id([counter, 0]) for counter in range(size)]
        builder = HitTransitionBuilder(full, boundary, small)
        for counter, prob in enumerate(self.cr_p):
            ordinary_p = (1 - prob) / 2
            builder.add_hit(small[counter], _CR_RESET, prob)
            builder.add_hit(small[counter], max(0, counter - 2), ordinary_p)
            builder.add_miss(small[counter], full.state_to_id([min(counter + 3, size - 1), 1]), ordinary_p)
            builder.add_hit(full.state_to_id([counter, 1]), counter, 1.)
        return HitProcessAnalysis(builder.build(check=True), max_steps=2)

    def _initial(self, up_pity: int, cr_counter: int) -> np.ndarray:
        validate_steps(cr_counter)
        if up_pity not in (0, 1):
            raise ValueError("up_pity 为 0 或 1。")
        counter = min(cr_counter, len(self.cr_p) - 1)
        return self._analysis.process.full_space.delta([counter, int(up_pity)])

    def _get_cr_5star_dist(self, item_num: int, up_pity: int = 0,
                          cr_counter: int = _CR_RESET) -> FiniteDist:
        return self._analysis.nth_state_dist(
            item_num, self._initial(up_pity, cr_counter), method="direct",
        ).marginal_cost()

    def _to_pulls(self, count_dist: FiniteDist, item_pity: int) -> FiniteDist:
        # 只有首个五星使用当前水位的条件分布。
        return _random_sum(count_dist, self.common_5star(), self.common_5star(item_pity=item_pity))

    def moments(self, item_num: int = 1, item_pity: int = 0, up_pity: int = 0, *,
                cr_counter: int = _CR_RESET) -> tuple[float, float]:
        """返回累计抽数的期望和方差。初始水位、大小保底和明光计数与模型调用一致。"""
        if item_num == 0:
            return 0., 0.
        count = self._analysis.moments(item_num, self._initial(up_pity, cr_counter))
        return _sum_moments(count, self.common_5star.moments(),
                            self.common_5star.moments(item_pity=item_pity))

    def small_pity_up_rate(self) -> float:
        """长期小保底 UP 胜率。两次 UP 间只需一个五星，即本次小保底命中。"""
        return float(self._analysis.steady_dist[1])

    def __call__(self, item_num: int = 1, multi_dist: bool = False, item_pity: int = 0,
                 up_pity: int = 0, *, cr_counter: int = _CR_RESET) -> FiniteDist | list[FiniteDist]:
        """返回获得 item_num 名 UP 角色的抽数分布。

        item_pity 为五星垫抽数，up_pity=1 表示大保底。cr_counter 为明光计数，
        默认 3，大于等于 9 时按 9 计算。连续获取多份时保留每次命中后的明光计数。
        multi_dist=True 返回第 0 至 item_num 份的分布列表，零目标直接返回零花费分布。
        """
        validate_steps(item_num)
        if item_num == 0:
            return FiniteDist.delta(0)
        if not multi_dist:
            return self._to_pulls(self._get_cr_5star_dist(item_num, up_pity, cr_counter), item_pity)
        initial = self._initial(up_pity, cr_counter)
        stages = self._analysis.iter_state_dists(item_num, initial, method="direct")
        return [FiniteDist.delta(0)] + [self._to_pulls(s.marginal_cost(), item_pity) for s in stages]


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
    # print(up_5star_character(1, cr_counter=8).exp)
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
