# 重返未来：1999 国服征集机制与模型

核对至 2026-12-19。**[旧专栏](https://www.bilibili.com/opus/802163650502590512)的普通六星、单 UP 和自选双 UP 都有入口。** 常驻人数、首十次福利和限定兑换要另看池型。下表按零垫抽、无大保底、零持有计算，单位为抽，不扣赠券和折扣。

| 目标 | [gacha_model.py](gacha_model.py) 入口 | 平均抽数 | 上限 |
|---|---|---:|---|
| 任意六星 | `common_6star()` | 42.39 | 70 |
| 限时角色征集的单 UP 六星 | `up_6star()` | 63.58 | 140 |
| 自选两人中指定的一人 | `dual_up_specific_6star()` | 110.21 | 无有限上限 |
| 自选两人各一份 | `dual_up_both_6star()` | 165.31 | 无有限上限 |
| 自选三人中指定的一人 | `triple_pool_6star()` | 127.16 | 无有限上限 |

## 普通征集与限时角色征集

一次征集消耗 1 枚独一律，通常可用 180 纯雨滴兑换。[基础概率与保底规则](https://wiki.biligame.com/reverse1999/征集信息)按六至二星分别为 1.5%、8.5%、40%、45%、5%。

- **六星水位**。`PITY_6STAR` 前 60 抽每抽 1.5%，第 61 抽升至 4%，之后每抽加 2.5 个百分点，第 70 抽必出。出任意六星后归零。从零起步，恰好到第 70 抽才出六星的概率为 10.13%。
- **单 UP**。出六星时有 50% 命中目标。歪一次后，下个六星必为 UP。`item_pity` 填连续未出六星的抽数，`up_pity=1` 表示已有大保底。命中后两项归零。同类限时角色征集共享保底，常驻征集独立。跨池时手动传入进度。
- **五星及以下**。两名 UP 五星均分五星的 50%，`specific_up_5star(1)` 和 `both_up_5star()` 分别算指定一人和集齐两人。[当夜也餍足公告](https://www.taptap.cn/moment/879804032913245142?group_id=307118)另有首 10 次必得五星或以上。现有低星入口使用固定综合率，未逐抽处理首十次福利。

[stationary_p.py](stationary_p.py) 用优先级链估算综合率，包含十抽四星及以上的约束。脚本默认只在命中本星级时重置对应计数。若按五星或六星也重置四星进度计算，四星长期率从 40.1303% 变为 39.9484%。这是两种重置假设的差异，`common_4star` 采用前者的固定率。

## 常驻和活动池怎么选

| 池型 | 规则与代码边界 |
|---|---|
| 常驻「于湖中央」 | `specific_stander_6star` 和 `stander_charactor_collection` 固定使用专栏的 11 人等概率示例。名单变化后，按实际人数 N 用 `PityBernoulliModel(PITY_6STAR, 1/N)` 或 `PityCouponCollectorModel(PITY_6STAR, N)`，前提是各六星等概率。 |
| [湖的启示](https://www.taptap.cn/moment/762389954176222701) | 锁定两人，出六星时合计 70%，歪后下个六星必在二人中。代码假设二人平分，包括保底时。140 抽保证至少获得两人之一，仍可能重复。已有一人用 `dual_up_both_6star(initial_types=1)`。活动结束清零。 |
| [湖的馈赠](https://www.taptap.cn/moment/842159539137548237) | 锁定三人，每个六星在三人中等概率抽取。本期独立计数，期末清零。`triple_pool_6star` 只算指定一人。 |
| [湖的涟漪](https://www.taptap.cn/moment/879805335890559966?group_id=307118) | 2026 年 12 月这期可选一人，本期首个六星必为所选，后续按普通单 UP 规则。只与同名征集共享保底。固定目标、首次必得尚未使用时，可用 `up_6star(up_pity=1)` 等效计算。首次十连七折和换人需另计。 |
| [新春限定](https://www.taptap.cn/moment/762388716302896235)、[周年限定](https://www.taptap.cn/moment/798551925497793034) | 所列两期独立累计，期末清零。每抽 1 枚秘闻之声，200 枚可额外兑换当期六星。`up_6star` 仅统计自然抽取。[figure_plot.py](figure_plot.py) 的新春图用 `direct_exchange=200` 叠加兑换，未处理其他消费和兑换限次。 |

## 示例

```python
import GGanalysis.games.reverse_1999 as RV

# 已连续 60 抽未出六星，下一位六星必为本池 UP。
d = RV.up_6star(item_pity=60, up_pity=1)
assert len(d) - 1 == 10
print(d[1])  # 约 0.04

# 湖的启示，已获得其中一人，从零水位继续。
print(RV.dual_up_both_6star(initial_types=1).exp)  # 约 110.21 抽
```
