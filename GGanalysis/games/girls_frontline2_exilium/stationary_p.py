from GGanalysis.games.girls_frontline2_exilium import common_common, weapon_common


if __name__ == "__main__":
    for pool, model in [('人形池', common_common), ('武器池', weapon_common)]:
        print(pool, '精英及标准物品平稳概率', model.chain.stationary_rates())
        dist = model.chain.interarrival_dist(item_type=1, max_steps=500)
        print('标准物品相邻间隔前20抽', dist.dist[1:21], '超过500抽概率', dist.tail_mass)
