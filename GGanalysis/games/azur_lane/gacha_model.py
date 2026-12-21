from GGanalysis.basic_models import GeneralCouponCollectorModel

__all__ = [
    'model_1_1_3',
    'model_0_3_2',
    'model_0_2_3',
    'model_0_2_2',
    'model_0_2_1',
    'model_0_1_1',
]

def _equal_rate_pool(ur: int, ssr: int, sr: int) -> GeneralCouponCollectorModel:
    """同稀有度的目标船平分该档出率。实际活动可另传公告中的单舰概率。"""
    names, rates = [], []
    for rarity, count, share in (("UR", ur, 0.012), ("SSR", ssr, 0.02), ("SR", sr, 0.025)):
        for i in range(1, count + 1):
            names.append(f"{rarity}{i}")
            rates.append(share / count)
    return GeneralCouponCollectorModel(rates, names)


model_1_1_3 = _equal_rate_pool(1, 1, 3)
model_0_3_2 = _equal_rate_pool(0, 3, 2)
model_0_2_3 = _equal_rate_pool(0, 2, 3)
model_0_2_2 = _equal_rate_pool(0, 2, 2)
model_0_2_1 = _equal_rate_pool(0, 2, 1)
model_0_1_1 = _equal_rate_pool(0, 1, 1)


if __name__ == '__main__':
    from matplotlib import pyplot as plt

    # 200 造后可领取彩船，只需再检查金船是否到手。
    both = model_1_1_3(target_item=["UR1", "SSR1"]).cdf.copy()
    gold = model_1_1_3(target_item=["SSR1"]).cdf
    both = both[:len(gold)]
    both[200:] = gold[200:len(both)]
    plt.plot(both)
    plt.show()
