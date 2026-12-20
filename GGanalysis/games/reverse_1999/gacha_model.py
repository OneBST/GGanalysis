from GGanalysis.distribution_1d import linear_p_increase
from GGanalysis.joint_pity import JointPityModel
from GGanalysis.markov import PriorityPityChain
from GGanalysis.basic_models import (
    DualPityBernoulliModel, DualPityCouponCollectorModel, DualPityModel,
    GeneralCouponCollectorModel, PityBernoulliModel, PityCouponCollectorModel, PityModel,
)

__all__ = [
    'PITY_6STAR',
    'P_5',
    'P_4',
    'P_3',
    'P_2',
    'P_6s',
    'P_5s',
    'P_4s',
    'P_3s',
    'P_2s',
    'common_6star',
    'common_5star',
    'common_4star',
    'common_3star',
    'common_2star',
    'up_6star',
    'specific_up_5star',
    'specific_standard_6star',
    'both_up_5star',
    'standard_character_collection',
    'dual_up_specific_6star',
    'dual_up_both_6star',
    'triple_pool_6star',
]

# 重返未来1999普通6星保底概率表
PITY_6STAR = linear_p_increase(0.015, 61, 0.025, hard_pity=70)
# 其他无保底物品初始概率
P_5 = 0.085
P_4 = 0.4
P_3 = 0.45
P_2 = 0.05
# 按照 stationary_p.py 的计算结果修订
P_6s = 0.0235922
P_5s = 0.08479687
P_4s = 0.40130344
P_3s = 0.44340267
P_2s = 0.04690482
# 定义获取星级物品的模型
common_6star = PityModel(PITY_6STAR)
_chain = PriorityPityChain([PITY_6STAR, [0, P_5], linear_p_increase(P_4, step=0, hard_pity=10), [0, P_3], [0, P_2]],
                           extra_state=0)
common_5star = JointPityModel(_chain, 1)
common_4star = JointPityModel(_chain, 2)
common_3star = JointPityModel(_chain, 3)
common_2star = JointPityModel(_chain, 4)
# 定义获取UP物品模型
up_6star = DualPityModel(PITY_6STAR, [0, 0.5, 1])
specific_up_5star = JointPityModel(_chain, 1, target_share=0.5/2)
# 定义集齐两个UP五星模型
both_up_5star = GeneralCouponCollectorModel([P_5s/4, P_5s/4], ['up5star1', 'up5star2'])
# 常驻获取特定6星角色
specific_standard_6star = PityBernoulliModel(PITY_6STAR, 1/11)
# 定义集齐常驻
standard_character_collection = PityCouponCollectorModel(PITY_6STAR, 11)
# 常驻自选六星角色池抽到特定自选六星角色模型
dual_up_specific_6star = DualPityBernoulliModel(PITY_6STAR, [0, 0.7, 1], 1/2)
dual_up_both_6star = DualPityCouponCollectorModel(PITY_6STAR, [0, 0.7, 1], 2)
# 常驻三池选一卡池模型
triple_pool_6star = PityBernoulliModel(PITY_6STAR, 1/3)

if __name__ == '__main__':
    # print(PITY_6STAR)
    print(common_6star(1).exp, 1/common_6star(1).exp)
    # print(standard_character_collection(target_types=2).exp)
    print(dual_up_specific_6star(1).exp)
    print(dual_up_both_6star().exp)
