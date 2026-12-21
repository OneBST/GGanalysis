碧蓝航线抽卡模型
========================

**理论模型**

按单舰概率计算
------------------------

建造一次最多获得一艘船。``GeneralCouponCollectorModel`` 接受每艘目标舰船的
单次建造概率，未列入的概率归入其他结果。所有目标的概率之和可以小于 1。
``init_item`` 为已持有的舰船，``target_item`` 为需要集齐的舰船，省略时默认集齐全部。

.. code-block:: python

   from GGanalysis import GeneralCouponCollectorModel

   rates = {"UR1": 0.012, "SSR1": 0.02, "SSR2": 0.005, "SR1": 0.025}
   pool = GeneralCouponCollectorModel(list(rates.values()), list(rates))
   both = pool(target_item=["SSR1", "SSR2"])
   print(both.exp, both.cdf[200])  # 平均 210 次，200 次内集齐约 62.18%

   # 已从其他途径获得第二艘金船，计算其余三艘的自然建造次数。
   remaining = pool(init_item=["SSR2"])

.. _azur_lane_hard_pity_example:

累计 200 次领取一艘彩船
------------------------

每艘目标只需一份。领取和自然建造可在同一次发生。领取前要求全部目标，
领取后只要求其余目标。下标为从当前进度起新增的建造次数。

.. code-block:: python

   from GGanalysis import GeneralCouponCollection

   names = ["UR1", "SSR1", "SSR2", "SR1"]
   model = GeneralCouponCollection([0.012, 0.02, 0.005, 0.025], names)
   budget, built = 500, 0
   owned = model.encode_state_number([])
   reward = model.encode_state_number(["UR1"])
   cdf = model.get_collection_p(budget, init_state=owned)
   with_reward = model.get_collection_p(budget, init_state=owned | reward)
   start = max(0, 200 - built)
   cdf[start:] = with_reward[start:]
   print(cdf[200])  # 约 61.78%

``built`` 表示本期已累计的建造次数。上例从零持有开始，领取后仍可能缺少其他舰船。

六组等权预设
------------------------

名称中的三个数字依次为彩、金、紫目标数。彩船单艘 1.2%，全部金船均分 2%，
全部紫船均分 2.5%。同一预设内只改变收集目标不会重新分配单舰概率。
六组预设只计算自然建造，累计领取、活动兑换和海域打捞单独处理。

.. automethod:: GGanalysis.games.azur_lane.gacha_model.model_1_1_3

.. automethod:: GGanalysis.games.azur_lane.gacha_model.model_0_3_2

.. automethod:: GGanalysis.games.azur_lane.gacha_model.model_0_2_3

.. automethod:: GGanalysis.games.azur_lane.gacha_model.model_0_2_2

.. automethod:: GGanalysis.games.azur_lane.gacha_model.model_0_2_1

.. automethod:: GGanalysis.games.azur_lane.gacha_model.model_0_1_1
