蔚蓝档案
========================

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
后续等待周期独立同分布。集齐两人时还要记录已持有谁，以及能否在这一抽后切池。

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
   cdf = BA.pull_exchange_dp_10(other_charactors=20)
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

.. autoclass:: GGanalysis.games.blue_archive.SimpleDualCollection
   :members:

.. autofunction:: GGanalysis.games.blue_archive.pull_exchange_dp_1

.. autofunction:: GGanalysis.games.blue_archive.pull_exchange_dp_10

.. autofunction:: GGanalysis.games.blue_archive.get_common_refund
