"""与其它游戏相同，使用GGanalysis长期数量分布工具计算十连多金。"""
from .multi_item_in_pulls import five_star_count_report

__all__ = ['multi_item_report']


def multi_item_report() -> None:
    """打印两池十连恰好1—10金概率及长期平均抽数间隔。"""
    for pool, label in [('character', '角色池'), ('anima', '灵子池')]:
        result = five_star_count_report(pool, 10)
        print(label, '长期连续十连，恰好k金；平均抽数间隔=10/P(k)')
        for k in range(1, 11):
            print(k, result['probability'][k], result['mean_pull_interval'][k])


if __name__ == '__main__':
    multi_item_report()
