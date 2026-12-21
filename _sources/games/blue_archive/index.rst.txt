蔚蓝档案
========================

**理论模型**

从 ``GGanalysis.games.blue_archive`` 导入。按当期招募说明选择规则。
国服点数可兑换；日服与国际服的新制在指定积分的当抽改变 UP 率。
两套模型的抽数都包含消耗招募券的次数。

日服与国际服，招募积分
--------------------------------

依据 `日服 2026 年 7 月公告 <https://bluearchive.jp/news/newsJump/679>`__
和 `国际服 2026 年 11 月改版说明 <https://forum.nexon.com/bluearchivetw/board_view?board=3359&thread=3560300>`__。
普通与限定类积分分开，同类共享并可跨期继承。档案招募另计。

指定三星 UP 在普通位的概率为 0.7%。达到 100 分的当抽必出三星，50% 为 UP；
达到 200 分的当抽必出 UP。抽到本池 UP 后立即清零。其他三星（含同期另一池的 UP）
照常累积积分。十连内部也逐抽处理，例如第 3 抽命中且之后没有再中，最终剩 7 分。

.. code-block:: python

   import GGanalysis.games.blue_archive as BA

   first = BA.up_3star_charge()
   print(first.exp, first.cdf[100])  # 约 90.07 抽、75.06%
   assert BA.up_3star_charge(item_pity=199)[1] == 1
   dists = BA.up_3star_charge(3, multi_dist=True, item_pity=99)
   assert abs(dists[1][1] - 0.5) < 1e-12
   joint = BA.charge_state_dist(10, item_pity=58)
   print(joint.coeff[1, 7])  # 只在第 3 位命中，剩 7 分

``up_3star_charge`` 使用 :class:`~GGanalysis.basic_models.PityModel`。
``item_pity`` 是进入本池时同类已有的积分。只抽同一学生时，每次命中都重置，
后续等待周期独立同分布。集齐两个角色时还要记录已持有谁，以及能否在这一抽后切池。

.. code-block:: python

   import GGanalysis.games.blue_archive as BA

   # 两人都未持有。A 池不能歪到 B，只在十连结束时换池和停手。
   both = BA.charge_dual_collection(ten_pull=True)
   paid = BA.charge_ten_pull_cost(both)
   print(both.exp, paid.exp)  # 实抽约 185.89，自付约 155.89
   # 进入不同积分组的 B 池时，按该组原有的 90 分开始。
   separate = BA.charge_dual_collection(item_pity=40, second_pity=90)
   # 假设 A 池的其余 100 名三星等权，包含 B。
   shared = BA.charge_dual_collection(cross_p=0.023/100, cross_p_100=0.5/100)

``cross_p`` 和 ``cross_p_100`` 分别为普通位和 100 分位直接抽到 B 的概率，
需按具体卡池填写。换池分布和自付分布的下标均为抽数。
同一期的招募里程独立于保底积分，普通与特别招募共享，换期清零。
里程达到 70、130、150、170、270、330、350、370 时各得一张十连券。
只扣除完成前实际能用掉的券。例如零进度抽满 200 次，实际自付 160 抽。

单抽、返券和跨期决策
--------------------------------

只追本期一人时，自付单抽，十连券到账后优先整张使用。零进度平均自付 79.01 抽。
招募里程在本期结束时清零。十连券按各自的
`使用期限 <https://bluearchive.wikiru.jp/index.php?%E5%8B%9F%E9%9B%86=>`__
结算。跨期只计下期仍能使用的券。

.. code-block:: python

   from GGanalysis.games import blue_archive as ba

   paid = ba.charge_mixed_cost()
   assert abs(paid.exp - 79.00826) < 1e-5
   plan = ba.optimal_charge_strategy(200)
   print(plan.first_action, plan.both_probability)  # single，约 76.66%
   # 本期单抽 119 次仍未获得 A，第 70 抽领到的券还在
   assert plan.action(119, pulls=119) == "ticket"
   # 用券后还未获得 A，当前积分 129，再单抽一次到 130
   assert plan.action(129, pulls=129, tickets_used=1) == "single"
   priority = ba.optimal_charge_strategy(200, weights=(1, 2))
   print(priority.current_probability, priority.next_probability)  # 约 82.44%、89.25%

两期各有一名目标，两池互不出对方。默认同类池继承积分，未过期的券能留到下期。
只看三星 UP 时，自付单抽允许逐次停手，十连券内的十抽必须全部结算。
本期按新增实抽数和已用券数计算预算及余券，再根据当前积分和持有状态比较单抽、
用券与换期。获得 A 后仍可为下一档返券继续抽，重复获得 A 也会清空积分。

自付 200 抽、初始进度为零且无后续收入时，纯十连的最优集齐率为 76.46%，
混抽为 76.66%。若返券下期前到期，设 ``carry_tickets=False``，对应为 75.26% 和 75.49%。

国服，招募点数兑换
--------------------------------

以 `国服限时招募公告 <https://www.bluearchive-cn.com/news/2045>`__ 为例，
每抽 1 点，200 点可兑换一名指定三星，期末清零。自然抽到 UP 仍保留点数。
``up_3star(1)`` 只计算指定三星自然出货，``up_2star(1)`` 采用固定 3% 的近似。
``pull_exchange_dp_1`` 和 ``pull_exchange_dp_10`` 返回两名同期 UP 集齐的累计概率，
前者下标为抽数，后者下标为十连次数。

.. code-block:: python

   import GGanalysis.games.blue_archive as BA
   from GGanalysis import cdf2dist

   # 旧专栏假设另有 20 名等权三星，其中包括同期另一位目标。
   cdf = BA.pull_exchange_dp_10(other_characters=20)
   print(cdf[20], cdf2dist(cdf).exp * 10)  # 约 80.54%，185.85 抽

验证与绘图
--------------------------------

单目标用分段几何等待校验，双目标用逐抽枚举核对普通、跨池命中、独立积分和整批切换。
在项目根目录运行 ``python -m GGanalysis.games.blue_archive.figure_plot`` 生成对比图。

API
--------------------------------

.. autofunction:: GGanalysis.games.blue_archive.charge_state_dist

.. autofunction:: GGanalysis.games.blue_archive.charge_dual_collection

.. autofunction:: GGanalysis.games.blue_archive.charge_ten_pull_cost

.. autofunction:: GGanalysis.games.blue_archive.charge_mixed_cost

.. autofunction:: GGanalysis.games.blue_archive.optimal_charge_strategy

.. autoclass:: GGanalysis.games.blue_archive.ChargePlan()
   :members:

.. autoclass:: GGanalysis.games.blue_archive.SimpleDualCollection
   :members:

.. autofunction:: GGanalysis.games.blue_archive.pull_exchange_dp_1

.. autofunction:: GGanalysis.games.blue_archive.pull_exchange_dp_10

.. autofunction:: GGanalysis.games.blue_archive.get_common_refund
