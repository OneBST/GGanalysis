"""绝区零调频。代理人与音擎的常规保底、自选复刻和邦布频段。"""
import numpy as np
from GGanalysis.distribution_1d import FiniteDist, linear_p_increase
from GGanalysis.joint_pity import JointPityModel
from GGanalysis.markov import PriorityPityChain
from GGanalysis.basic_models import DualPityModel, GachaModel, PityModel, _independent_draws

__all__ = [
    'PITY_5STAR',
    'PITY_4STAR',
    'PITY_W5STAR',
    'PITY_W4STAR',
    'common_5star',
    'common_4star',
    'common_5star_weapon',
    'common_4star_weapon',
    'up_5star_character',
    'pick_up_5star_character',
    'up_4star_character',
    'up_4star_specific_character',
    'up_5star_weapon',
    'pick_up_5star_weapon',
    'up_4star_weapon',
    'up_4star_specific_weapon',
    'bangboo_5star',
    'bangboo_4star',

    'ExclusiveRescreeningModel',
]

class ExclusiveRescreeningModel(GachaModel):
    """自选复刻频段。首个 S 级必得所选目标，保留常规大保底。"""
    def __init__(self, first_model, afterwards_model):
        super().__init__()
        self.first_model = first_model
        self.afterwards_model = afterwards_model

    def _calc_first_ten_discount(self, dist: FiniteDist, discount: int = 2) -> FiniteDist:
        """首个十连整批支付，此后逐抽停手。"""
        p = dist.dist
        cost = np.r_[np.zeros(10 - discount), p[:11].sum(), p[11:]]
        return FiniteDist(cost, tail_mass=dist.tail_mass)

    def __call__(self, item_num: int = 1, multi_dist: bool = False, item_pity: int = 0,
                 up_pity: int = 0, first_ten_discount: bool = False) -> FiniteDist | list[FiniteDist]:
        """首个 S 必出自选目标，第二个 S 才使用原大保底。折扣按累计抽数结算。"""
        if item_num == 0:
            return FiniteDist.delta(0)
        first = self.first_model(item_pity=item_pity)
        later = []
        if item_num >= 2:
            later.append(self.afterwards_model(up_pity=up_pity))
        if item_num >= 3 and up_pity:
            later.append(self.afterwards_model())
        result = _independent_draws(item_num, multi_dist, first, *later)
        if not first_ten_discount:
            return result
        if multi_dist:
            return [result[0], *(self._calc_first_ten_discount(d) for d in result[1:])]
        return self._calc_first_ten_discount(result)


# 绝区零普通5星保底概率表
PITY_5STAR = linear_p_increase(0.006, 74, 0.06, hard_pity=90)
# 绝区零普通4星保底概率表 基础概率9.4% 角色池其中角色为7.05% 音擎为2.35% 十抽保底 综合14.4%
# 角色池不触发UP机制时角色占比 1/2 音擎占比 1/2
# 角色池触发UP机制时UP角色占比 1/2 其他角色占比 1/4 音擎占比 1/4
PITY_4STAR = linear_p_increase(0.094, step=0, hard_pity=10)

# 绝区零音擎5星保底概率表 基础概率1% 综合概率2% 80保底 75%概率单UP
PITY_W5STAR = linear_p_increase(0.01, 65, 0.06, hard_pity=80)
# 绝区零音擎4星保底概率表 基础概率15% 其中音擎占13.125% 角色占1.875% 10抽保底 综合概率18% 75%概率UP
# 音擎池不触发UP机制时音擎占比 1/2 角色占比 1/2
# 音擎池触发UP机制时UP音擎占比 3/4 其他音擎占比 1/8 角色占比 1/8
PITY_W4STAR = linear_p_increase(0.15, step=0, hard_pity=10)

# 定义获取星级物品的模型
common_5star = PityModel(PITY_5STAR)
common_4star = JointPityModel(PriorityPityChain([PITY_5STAR, PITY_4STAR], extra_state=0, remove_pity=True))
# 定义绝区零角色池模型
up_5star_character = DualPityModel(PITY_5STAR, [0, 0.5, 1])
pick_up_5star_character = ExclusiveRescreeningModel(common_5star, up_5star_character)
up_4star_character, up_4star_specific_character = common_4star.featured(0.5, 2)
# 定义绝区零武器池模型
common_5star_weapon = PityModel(PITY_W5STAR)
common_4star_weapon = JointPityModel(PriorityPityChain([PITY_W5STAR, PITY_W4STAR], extra_state=0, remove_pity=True))
up_5star_weapon = DualPityModel(PITY_W5STAR, [0, 0.75, 1])
pick_up_5star_weapon = ExclusiveRescreeningModel(common_5star_weapon, up_5star_weapon)
up_4star_weapon, up_4star_specific_weapon = common_4star_weapon.featured(0.75, 2)
# 邦布与音擎采用相同的分级保底表，选定的 S 级邦布必出。
bangboo_5star = common_5star_weapon
bangboo_4star = common_4star_weapon


if __name__ == "__main__":
    for label, model in (("角色", pick_up_5star_character), ("音擎", pick_up_5star_weapon)):
        print(label, "首个自选 S 平均消耗母带", model(first_ten_discount=True).exp)
