鸣潮
========================

**统计模型**

五星与四星
------------------------

角色池与武器池使用同一组星级表，出五星重置四星进度。
``common_4star`` 计算任意四星。活动池三件 UP 等权，歪后下一件四星必为 UP。

.. code-block:: python

   from GGanalysis.games.wuthering_waves import up_4star_specific_character as character

   print(character().exp)         # 长期相邻两份平均间隔 36.87 抽
   print(character.joint().exp)   # 零进度首份平均 35.87 抽

指定 UP 武器用 ``up_4star_specific_weapon``。多份分布和当前进度见 :ref:`joint_pity_model`。

角色活动池的余波珊瑚兑换
--------------------------------

同类角色活动池继承保底。已拥有角色的回音频段每份 360 枚，每名五星永久限购两份，
见 `角色活动唤取说明 <https://wutheringwaves.kurogames.com/zh-tw/main/news/detail/5528>`__。
按 `角色唤取概率公示 <https://wiki.bittopup.com/zh-CN/wuthering/news/4954>`__
计算唤取返还。默认四星返 3 枚，五星 UP 返 15 枚，歪五星共返 45 枚。

目标是以最少的平均净消耗补齐本期，并考虑以后追同类新角色的需求。
计算时每抽折合 8 枚，加上兑换价格，扣除每次出货的实际返还。
假设有足够的星声或抽卡道具支付抽取，珊瑚余额留给兑换，未用余额保值。
五星、四星进度和大保底均带入下期。兑换不重置进度，可等到能换齐剩余份数再决定。

.. code-block:: python

   from GGanalysis.games.wuthering_waves import optimal_coral_strategy

   # 本期已拥有、还缺一份，五星大保底已垫 78 抽
   plan = optimal_coral_strategy(360, item_pity=78, up_pity=1)
   print(plan.action, plan.exchange_now, plan.net_cost)  # exchange，1 份，353 枚
   print(plan.carry_value)  # 相同余额下，继承保底让下期少消耗约 589.02 枚珊瑚
   last = optimal_coral_strategy(360, item_pity=78, up_pity=1, next_item_num=0)
   assert last.action == "pull"
   # 本期未拥有，还要三份。下期计划另追一名新角色共两份
   multi = optimal_coral_strategy(650, 3, owned=False, next_item_num=2)
   print(multi.current_pulls, multi.current_exchanges, multi.next_pulls)

本期只差一份、确定追下一名新 UP 的首份时，普通返还下攒够 360 枚且有额度就换。
只补本期时，初始保底、四星返还和余额会改变决策。
每次按实抽结果更新手头余额与剩余目标，换期后使用下期角色的剩余兑换次数。

API
--------------------------------

.. autofunction:: GGanalysis.games.wuthering_waves.optimal_coral_strategy

.. autoclass:: GGanalysis.games.wuthering_waves.CoralPlan()
   :members:
