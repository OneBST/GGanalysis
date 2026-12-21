import numpy as np
from GGanalysis.games.wuthering_waves import common_4star

common_gacha_system = common_4star.chain


if __name__ == "__main__":
    rates = common_gacha_system.stationary_rates()
    rates = np.append(rates, 1 - rates.sum())
    print('卡池各星级期望抽数', 1 / rates)
    print('卡池各星级综合概率', rates)
    dist = common_gacha_system.interarrival_dist(item_type=1, max_steps=500)
    print('相邻两次获得四星的间隔分布前20抽', dist.dist[1:21], '超过500抽概率', dist.tail_mass)
