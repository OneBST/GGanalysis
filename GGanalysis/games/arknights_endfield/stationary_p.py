from GGanalysis.games.arknights_endfield import common_5star, weapon_5star

print('六星及五星平稳概率', common_5star.chain.stationary_rates())
print('武器池六星及五星平稳概率', weapon_5star.chain.stationary_rates())
