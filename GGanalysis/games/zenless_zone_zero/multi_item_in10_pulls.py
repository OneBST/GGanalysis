"""长期连续抽取时，独家频段十连中的 S 级和 A 级数量分布。"""

from GGanalysis.games.zenless_zone_zero import common_4star


def multi_item_report() -> None:
    """分别打印一个十连中恰好获得 0～10 个 S 级、A 级信号的概率。"""
    chain = common_4star.chain
    for kind, name in enumerate(("S", "A")):
        print(f"十连中 {name} 级信号的数量分布", chain.item_num_dist(kind, 10).dist)


if __name__ == "__main__":
    multi_item_report()
