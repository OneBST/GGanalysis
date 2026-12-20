from GGanalysis.joint_pity import JointPityModel
from GGanalysis.markov import PriorityPityChain
from GGanalysis.basic_models import DualPityModel, PityModel
from GGanalysis.distribution_1d import linear_p_increase

__all__ = [
    'PITY_ELITE',
    'PITY_COMMON',
    'PITY_ELITE_W',
    'PITY_COMMON_W',
    'common_elite',
    'common_common',
    'weapon_elite',
    'weapon_common',
    'up_elite',
    'up_common_character',
    'up_common_specific_character',
    'up_elite_weapon',
    'up_common_weapon',
    'up_common_specific_weapon',
]

# 常规采购与定向采购
PITY_ELITE = linear_p_increase(base_p=0.006, pity_begin=59, step=0.047, hard_pity=80)
PITY_COMMON = linear_p_increase(base_p=0.06, pity_begin=10, hard_pity=10)
P_OLD = 0.934

# 军备提升公示 70 抽保底，按每抽加 5.3 个百分点的曲线，第 69 抽已封顶。
PITY_ELITE_W = linear_p_increase(base_p=0.007, pity_begin=51, step=0.053, hard_pity=70)
PITY_COMMON_W = linear_p_increase(base_p=0.07, pity_begin=10, hard_pity=10)


# 定义获取星级物品的模型
common_elite = PityModel(PITY_ELITE)
common_common = JointPityModel(PriorityPityChain([PITY_ELITE, PITY_COMMON], extra_state=0))
weapon_elite = PityModel(PITY_ELITE_W)
weapon_common = JointPityModel(PriorityPityChain([PITY_ELITE_W, PITY_COMMON_W], extra_state=0))


# 精英歪后保 UP。标准物品没有 UP 组保底。
up_elite = DualPityModel(PITY_ELITE, [0, 0.5, 1])
up_common_character, up_common_specific_character = common_common.featured(0.25, 2, guarantee=False)
up_elite_weapon = DualPityModel(PITY_ELITE_W, [0, 0.75, 1])
up_common_weapon, up_common_specific_weapon = weapon_common.featured(0.75, 3, guarantee=False)

if __name__ == '__main__':
    # print(PITY_ELITE[58:])
    print("精英人形期望与综合概率", common_elite(1).exp, 1/common_elite(1).exp)
    print("限定精英人形期望与综合概率",up_elite(1).exp, 1/up_elite(1).exp)
    # print(PITY_COMMON)
    # print(common_common(1).exp, 1/common_common(1).exp)
    # print(PITY_ELITE[50:])
    print("精英武器期望与综合概率",weapon_elite(1).exp, 1/weapon_elite(1).exp)
    print("限定精英武器期望与综合概率",up_elite_weapon(1).exp, 1/up_elite_weapon(1).exp)
    # print(PITY_COMMON_W)
    # print(weapon_common(1).exp, 1/weapon_common(1).exp)
    print("单体UP标准角色期望与综合概率",up_common_specific_character(1).exp, 1/up_common_specific_character(1).exp)
    print("单体UP标准武器期望与综合概率",up_common_specific_weapon(1).exp, 1/up_common_specific_weapon(1).exp)
    pass
