"""鸣潮 1.0 后的角色与武器唤取。"""
import numpy as np
from GGanalysis.distribution_1d import linear_p_increase
from GGanalysis.joint_pity import JointPityModel
from GGanalysis.markov import PriorityPityChain
from GGanalysis.basic_models import DualPityModel, PityModel

__all__ = [
    'PITY_5STAR',
    'PITY_4STAR',
    'common_5star',
    'common_4star',
    'up_5star_character',
    'up_4star_character',
    'up_4star_specific_character',
    'up_5star_weapon',
    'up_4star_weapon',
    'up_4star_specific_weapon',
]

# 鸣潮普通5星保底概率表
PITY_5STAR = np.zeros(80)
PITY_5STAR[1:66] = 0.008
PITY_5STAR[66:71] = np.arange(1, 5+1) * 0.04 + PITY_5STAR[65]
PITY_5STAR[71:76] = np.arange(1, 5+1) * 0.08 + PITY_5STAR[70]
PITY_5STAR[76:80] = np.arange(1, 4+1) * 0.1 + PITY_5STAR[75]
PITY_5STAR[79] = 1
# 鸣潮普通4星保底概率表
PITY_4STAR = linear_p_increase(0.06, step=0, hard_pity=10)

# 定义获取星级物品的模型
common_5star = PityModel(PITY_5STAR)
common_4star = JointPityModel(PriorityPityChain([PITY_5STAR, PITY_4STAR], extra_state=0, remove_pity=True))
# 角色池五星小保底命中率，歪后下一名五星保 UP。
UP_5STAR_RATE = 0.5
up_5star_character = DualPityModel(PITY_5STAR, [0, UP_5STAR_RATE, 1])
up_4star_character, up_4star_specific_character = common_4star.featured(0.5, 3)
# 定义鸣潮武器池模型
up_5star_weapon = PityModel(PITY_5STAR)
up_4star_weapon, up_4star_specific_weapon = up_4star_character, up_4star_specific_character


if __name__ == "__main__":
    for label, model in (("角色", up_5star_character), ("武器", up_5star_weapon)):
        print(label, "首个 UP 平均抽数", model.moments()[0])
