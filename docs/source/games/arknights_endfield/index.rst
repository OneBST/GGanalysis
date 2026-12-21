明日方舟：终末地
========================

**统计模型**

五星干员与武器
------------------------

六星优先且重置五星进度。干员与武器的常规五星分别用 ``common_5star``、
``weapon_5star``，按单件计数。默认卷积长期目标间隔，``.joint()`` 从当前进度
逐抽计算，见 :ref:`joint_pity_model`。

.. code-block:: python

   from GGanalysis.games.arknights_endfield import common_5star, weapon_5star

   print(common_5star().exp)        # 长期间隔 7.46 抽
   print(common_5star.joint().exp)  # 零进度首名五星 7.24 抽
   d = weapon_5star.joint(3, high_pity=20, item_pity=6)

五星入口按常规十抽保五星或以上的连续计数模型计算，不含加急十连、
首份 UP 的一次性保障和累计奖励。武器整批支付可对总件数用 ``dist_squeeze(d, 10)``。

六星 UP
------------------------

首发特许、重构和武库申领的六星 UP 分别用 ``up_6star_character_reward``、
``up_6star_character_reward_rerun`` 和 ``up_6star_weapon_reward``。
干员按消耗的常规抽数计费，武器按申领件数计费。

``single_up_pity`` 是首个 UP 保底已累计的抽数，保底已用时填 -1。
``reward_counter`` 是本池累计抽数，已领取的奖励跳过。
干员池的 ``pull_reward_counter`` 单独记录加急十连进度，填 -1 表示不再发放。
加急出货、累抽赠送与当抽自然出货可以同时计入。
首份自然出货只算到保障前一抽，剩余概率计入保障当抽。后续各份按常规水位重置，
递推到累计赠送足以达标的位置。模型用 ``apply_fixed_rewards`` 计入累抽赠送，再用 ``apply_random_rewards``
计入加急十连。每次加急十连独立结算，不推进常规水位，见 :ref:`draw_rewards`。
从零进度起，前两份指定 UP 干员最晚分别在第 120 和 240 抽获得，
前两份指定 UP 武器最晚分别在第 80 和 180 件获得。

.. code-block:: python

   from GGanalysis.games.arknights_endfield import up_6star_character_reward

   # 已拿到本期 UP，累计 239 抽。再抽一次必领到第 240 抽的信物。
   d = up_6star_character_reward(1, single_up_pity=-1, reward_counter=239, pull_reward_counter=239)
   assert d[1] == 1

``pity_padding_loss.padding_loss()`` 返回首发池刚出常规 UP 后再补抽对两期总消耗的影响。
默认计入下期加急十连，未扣下期返券。传 ``include_urgent=False`` 时只看常规寻访。

特许寻访的跨期策略
------------------------

每期都要当期 UP 时，按当前累计抽数和六星保底进度判断是否继续。
``periods=2`` 表示本期和下期，省略则按长期每期抽取计算。
到 30 抽先使用加急十连，使用后以实际结果重新查询。

.. code-block:: python

   from GGanalysis.games import arknights_endfield as ef

   short = ef.optimal_endfield_strategy(pulls=46, owned=True, periods=2)
   long = ef.optimal_endfield_strategy(pulls=46, owned=True)
   assert (short.action, long.action) == ("pull", "stop")
   assert ef.current_pull_limit(150) == 50
   result = ef.evaluate_collection_strategy("免免追追")
   print(result.mean_paid, result.collection_rate)  # 约 30.71 抽和 59.78%

预算有限时，``collection_action`` 给出约每期 31 通用抽的图鉴规则。
固定循环和图鉴规则的评估均计入加急十连、寻访情报书和后两期获得往期限定的机会。

.. autofunction:: GGanalysis.games.arknights_endfield.optimal_endfield_strategy

.. autoclass:: GGanalysis.games.arknights_endfield.EndfieldPlan()

.. autofunction:: GGanalysis.games.arknights_endfield.current_pull_limit

.. autofunction:: GGanalysis.games.arknights_endfield.collection_action

.. autofunction:: GGanalysis.games.arknights_endfield.evaluate_collection_strategy

.. autoclass:: GGanalysis.games.arknights_endfield.CollectionResult()
