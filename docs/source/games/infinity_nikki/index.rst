无限暖暖
================

**统计模型**

本模块按共鸣次数计费，适用于只有一套最高星服装且每轮保新的常规限定阁。
依据 `共鸣概率公示 <https://infinitynikki.nuanpaper.com/news/10>`__ （2024-12-30）
的基础概率、硬保底与保新规则，结合抽卡录屏选取以下候选曲线。
官方未公布逐抽软保底参数，特殊活动请另核规则。

* 五星阁的五星部件：前 17 抽每抽 1.5%，从第 18 抽起每抽增加 35 个百分点，依次为 36.5%、71.5%，
  第 20 抽必出。零垫抽平均约 16.509785 抽，长期综合概率约 6.057014%。
* 四星阁的四星部件：前 3 抽每抽 10%，第 4 抽 20%，第 5 抽必出。
  零垫抽平均 4.0222 抽，长期综合概率约 24.862016%。这比公示的 24.8% 略高，
  现有录屏还不足以区分第 4 抽 19% 和 20% 两种假设。

使用示例
--------

.. code-block:: python

   from GGanalysis.games.infinity_nikki import common_5star, common_4star, complete_outfit

   print(common_5star(item_pity=17)[1])  # 下一抽出五星的概率为 0.365
   print(common_4star(item_num=2).exp)  # 四星阁获得两件四星的平均抽数
   # 十件套已有六件，当前已垫十二抽
   dist = complete_outfit(5, 10, owned=6, item_pity=12)
   print(dist.exp, dist.cdf[60])  # 还需的平均抽数、再抽六十次以内集齐的概率
   # 八件套已集齐一套，第二套又有三件
   print(complete_outfit(4, 8, owned=11, copies=2).exp)

部件与套装
----------

``common_5star`` 和 ``common_4star`` 均为 ``PityModel`` 实例。
调用参数为 ``item_num=1, multi_dist=False, item_pity=0``。
``item_num`` 为要再获得的部件数。默认返回新增抽数的 ``FiniteDist``。
正目标数且 ``multi_dist=True`` 时返回从零件到目标件数的累计花费分布列表；
零目标始终返回零花费分布。``item_pity`` 仅影响第一件，沿用该池实际继承的垫抽，
五星阁取 0～19，四星阁取 0～4。``PITY_5STAR`` 和 ``PITY_4STAR`` 为只读条件概率表，
索引从 1 开始。

每次最高星都补齐一个缺件，因此只需按剩余件数调用部件模型。
假设重复收集时每轮仍保新，集齐本轮后才进入下一轮。定向仅改变取得顺序时，
不影响整套抽数。未计算指定单件、进化材料、额外奖励、赠送折算、常驻选套。

.. autofunction:: GGanalysis.games.infinity_nikki.complete_outfit


两套与进化
----------

.. autofunction:: GGanalysis.games.infinity_nikki.outfit_5star

.. autofunction:: GGanalysis.games.infinity_nikki.outfit_4star

.. code-block:: python

   from GGanalysis.games.infinity_nikki import outfit_5star, outfit_4star

   one = outfit_5star(10)
   two = outfit_5star(10, copies=2)  # 等价于 one * one
   print(two.exp, two.cdf[330])
   print(outfit_4star(8, copies=2, owned=11).exp)  # 还差五件

集齐时恰好出最高星，保底归零。在同一规则下从零垫抽、零持有开始，
两套的抽数分布等于一套分布的自卷积。若第一套已有进度，先计算其剩余分布，
再与从零开始的第二套分布卷积。例如已有六件、垫十二抽时，
``outfit_5star(10, owned=6, item_pity=12, copies=2)`` 等价于
``outfit_5star(10, owned=6, item_pity=12) * outfit_5star(10)``。
这里在集齐的那一抽分界，不把十连内剩余的抽数舍去。若只做十连，
应对最终总抽数向上取整到十的倍数。模型仅计算部件，不保证其他进化材料已经齐备。

五星阁中的副四星
----------------

先判定五星，未出五星才判定副四星。
``PITY_SUB_4STAR`` 表示未出五星时的条件概率，前九抽为 3.5%，从第十抽起为 100%。
五星正常推进四星计数；若与四星保底冲突，四星保底顺延到下一次非五星。
只有获得四星才清零四星计数。``common_4star`` 和 ``outfit_4star`` 仍只用于四星阁。

``sub_4star`` 计算五星阁的副四星，默认卷积长期相邻间隔。
``sub_4star.joint(3, high_pity=12, item_pity=7)`` 从给定进度精算三件副四星，
见 :ref:`joint_pity_model`。同时要求五星和副四星达到指定件数时用 ``joint_cdf``。

该模型在两个星级都处于基础阶段时，单抽四星绝对概率为
0.985 × 0.035 = 3.4475%。模型长期五星、四星、三星概率依次约为
6.0570%、11.5110%、82.4320%。公示四星基础率为 3.29%，综合率为 11.50%；
公示未说明完整判定顺序，不能把条件率当作官方原值。

.. code-block:: python

   from GGanalysis.games.infinity_nikki import next_pull, stationary_rates, joint_cdf

   print(next_pull(pity5=18, pity4=9))  # 五星 71.5%，四星 28.5%，三星 0%
   print(stationary_rates())
   # 还缺四件五星、六件副四星，已有十二抽五星垫抽和七抽四星垫抽
   dist = joint_cdf(4, 6, 80, pity5=12, pity4=7)
   print(dist[60, 2])  # 再抽 60 次以内两项目标都达成的概率

使用 20 × 10 个保底状态和两种已获件数递推。副四星出现后仍保留五星进度，
因此不能把副四星单件分布简单自卷积。预算越大、目标件数越多，计算开销越大。
目标件数的范围按两项的乘积扩展。副四星可能连续顺延，有限预算外仍可能有未完成概率。

.. autofunction:: GGanalysis.games.infinity_nikki.next_pull

.. autofunction:: GGanalysis.games.infinity_nikki.stationary_rates

.. autofunction:: GGanalysis.games.infinity_nikki.joint_cdf
