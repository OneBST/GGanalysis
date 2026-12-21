多个卡池的顺序抽取与剩余预算
======================================

有 200 抽，先抽到 2 把 UP 光锥，再把剩下的抽数全部投入角色池。最后能拿到几个 UP 角色？

以下示例都按单抽计算，抽到前一个卡池的目标就立即换池。两个卡池的保底进度互相独立，
共用同一笔抽数预算，不计返还和兑换。前一个目标没有完成时，后一个池获得的数量为 0。

星穹铁道，先抽光锥再抽角色
--------------------------------------

假设两个池都从零垫抽、小保底开始。用 ``*`` 合并两个独立阶段的抽数分布，
再用 ``independent_item_num_dist`` 把等待抽数换算成固定预算内的获得数量。

.. code-block:: python

   import GGanalysis as gg
   from GGanalysis.games import honkai_star_rail as SR

   k, n = 200, 2
   cones = SR.up_5star_weapon(n)
   character = SR.up_5star_character()

   counts = gg.independent_item_num_dist(
       f_dist=character,
       pull=k,
       c_dist=cones * character,
   )

   print(f"没有获得 UP 角色的概率为 {counts[0]:.2%}")
   print(f"至少拿到一个 UP 角色的概率为 {counts.dist[1:].sum():.2%}")
   print(f"平均获得 {counts.exp:.3f} 个 UP 角色")

``c_dist`` 是从计划开始到拿到第一个 UP 角色的总花费，包含抽齐光锥的抽数。
星铁每次获得 UP 角色后，五星水位和大小保底都重置。从第二个 UP 角色开始，
各次等待相互独立且同分布（IID），每次都用 ``f_dist``。光锥花费只计一次。

.. list-table:: 200 抽的结果
   :header-rows: 1

   * - UP 角色数量
     - 概率
   * - 0 个
     - 62.02%
   * - 1 个
     - 30.49%
   * - 2 个
     - 6.56%
   * - 3 个及以上
     - 0.93%

``counts[i]`` 是恰好获得 i 个的概率。表中最后一行是 ``counts.dist[3:].sum()``。
0 个的概率包含两部分，约 10.83% 的玩家没抽齐光锥，另有约 51.19% 的玩家抽齐了光锥，
但剩余抽数未能获得 UP 角色。

带入已有保底进度
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

假设光锥池垫了 30 抽且有大保底，角色池垫了 50 抽且处于小保底。
沿用上例的导入和预算，只修改首次等待。

.. code-block:: python

   cones = SR.up_5star_weapon(n, item_pity=30, up_pity=1)
   first = SR.up_5star_character(item_pity=50, up_pity=0)
   counts = gg.independent_item_num_dist(
       f_dist=SR.up_5star_character(),
       pull=k,
       c_dist=cones * first,
   )
   print(f"恰好获得一个 UP 角色的概率为 {counts[1]:.2%}")

如果需要比较不同预算，可以给 ``independent_item_num_dist`` 传入 ``multi_dist=True``。
返回列表按预算索引，第 t 项是投入 t 抽时的数量分布，范围为 0 至 k 抽。

原神，先抽定轨武器再抽角色
--------------------------------------

有 300 抽，先拿到 1 把定轨五星武器，再抽同一个 UP 五星角色，目标为二命。
从未持有开始，二命需要获得 3 次。假设两池均为零垫抽、小保底，命定值为 0，明光计数为 3。

获得 UP 角色后，捕获明光的计数会影响下一次小保底。各次等待不满足 IID。
用角色模型一次算出获得 1、2、3 份的累计抽数分布，保留跨次计数。
再分别加上武器花费，用 ``calc_item_num_dist`` 将累计达标概率换算成数量分布。

.. code-block:: python

   import GGanalysis as gg
   from GGanalysis.games import genshin_impact as GI

   k, m = 300, 3
   weapon = GI.up_5star_ep_weapon(1)
   characters = GI.up_5star_character(m, multi_dist=True, cr_counter=3)

   # 至少获得 0 份角色必然成立，即使武器还没有抽到。
   costs = [gg.FiniteDist.delta(0)]
   costs.extend(weapon * d for d in characters[1:])
   counts = gg.calc_item_num_dist(costs, k)

   print(f"恰好获得 1 份的概率为 {counts[1]:.2%}")
   print(f"至少获得 3 份、达到二命的概率为 {counts[m]:.2%}")

.. list-table:: 300 抽的结果
   :header-rows: 1

   * - UP 角色数量
     - 概率
   * - 0 份
     - 0.02%
   * - 1 份（零命）
     - 34.69%
   * - 2 份（一命）
     - 42.90%
   * - 3 份及以上（二命及以上）
     - 22.38%

这里角色模型的 ``multi_dist=True`` 按目标份数索引。
``characters[2]`` 已经包含第一份的花费，直接与武器分布卷积即可。

``calc_item_num_dist`` 用“至少 i 份”的概率减去“至少 i+1 份”的概率，得到“恰好 i 份”的概率。
最后一项合并了 m 份及以上的结果。要查恰好 3 份，把 m 改为 4 后读取 ``counts[3]``。
合并后的 ``counts.exp`` 是按 m 份封顶的平均数量。

更多用法见 :doc:`../reference_manual/basic_tools`。如果多个阶段各自有截止时间，
见 :doc:`check_gacha_plan`。若前一阶段的结果还会改变下一阶段的卡池状态，
见 :doc:`stateful_models`。
