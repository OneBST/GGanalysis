.. _joint_pity_model:

高低星联合保底
======================================

同一个低星目标有两个入口。默认调用按长期相邻两次获得目标的间隔做独立同分布
（IID）近似，适合快速计算多份分布。已知垫抽、需要精确分位点或高星会重置
低星保底时，用 ``joint`` 保留每次出货后的进度。

.. code-block:: python

   from GGanalysis.games.wuthering_waves import up_4star_specific_character as target

   fast = target(3)                         # 长期相邻间隔的三次自卷积
   fresh = target.joint(3)                  # 高低星进度均为零
   current = target.joint(3, high_pity=50, item_pity=6, up_pity=1)
   mean, var = target.joint_moments(3, high_pity=50, item_pity=6, up_pity=1)
   assert abs(mean - current.exp) < 1e-9

起点与精度
--------------------------------------

* ``target()`` 从长期刚获得目标后开始。高星进度按实际命中目标后的状态混合。
  ``target(n)`` 把这份间隔分布卷积 n 次。传入低星进度或 UP 保底时只调整首件。
  只知道非零低星进度时，按观察到该进度的平稳分布混合高星进度。
* ``target.joint(n)`` 从零进度或给定进度开始。高星抢占、重置或顺延低星，
  同星级其他物品消耗保底，均按卡池规则逐抽处理。
* ``target.joint(n, start="after_target")`` 与默认调用使用相同的长期起点。
  单件分布一致，多件期望也一致。相邻间隔可能相关，方差和分位点可以不同。

例如《鸣潮》从长期刚获得四星后再抽 7 件任意四星，均值均为 57.35 抽。
73 抽内达成的概率，默认卷积为 94.04%，联合计算为 95.18%，
对应的 95% 分位点分别是 74 和 73 抽。

只求期望和方差时，``moments`` 按独立间隔累加，``joint_moments`` 按剩余件数
递推联合状态的矩。二者都不生成抽数分布。

.. code-block:: python

   from GGanalysis.games.wuthering_waves import common_4star

   d = common_4star.joint(7, start="after_target", max_steps=73, tail_tol=0)
   print(d.p_sum, d.tail_mass)  # 73 抽内已达标和未达标的概率
   print(d.exp, d.var)          # 完整等待时间的期望和方差

构造模型
--------------------------------------

.. code-block:: python

   from GGanalysis import JointPityModel, PriorityPityChain

   # 高星优先，出高星同时重置低星进度
   chain = PriorityPityChain([[0, .1, .4, 1], [0, .3, 1]], extra_state=0, remove_pity=True)
   low = JointPityModel(chain)
   any_up, specific_up = low.featured(.5, 3)  # 歪后下一件低星必为三件 UP 之一
   print(specific_up.joint(2, high_pity=1, item_pity=1).exp)

未设 UP 组保底时可用 ``low.featured(.5, 3, guarantee=False)``。
星级判定顺序、条件概率和固定周期由 :doc:`markov` 中的 ``PriorityPityChain`` 配置。

API
--------------------------------------

.. autoclass:: GGanalysis.joint_pity.JointPityModel
   :members: featured, moments, joint, joint_moments
   :special-members: __call__
   :inherited-members:
