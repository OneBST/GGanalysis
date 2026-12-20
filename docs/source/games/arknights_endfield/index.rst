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
