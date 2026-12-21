抽卡层
======================================

定义位置：``GGanalysis/gacha_layers.py``。抽卡层将“获得若干底层道具”转换为
“获得上层目标”的花费分布。常见组合已封装在 :doc:`basic_models`，无需重复实现。

数据约定与组合顺序
--------------------------------------

``GachaLayer.__call__`` 接收上一层的 ``(f, c)``，返回新一层的同类二元组：

* ``f`` 是从完整重置状态开始的一次目标花费分布。
* ``c`` 是从当前条件开始，获得首次目标的花费分布。
* 第一层输入 ``None``，直接生成抽数分布；后续层以底层成功次数作为自身计数单位。

当上层需要 ``k >= 1`` 个底层道具时，条件花费使用 ``c * f ** (k - 1)``。
因此层组合要求底层后续周期可独立重复，且上层规则能按这些成功次数建模。
完整分布通过层的默认条件计算，条件分布通过本次调用参数计算；
新增层应实现 ``_forward`` 并保留这两个分支的语义。

.. code-block:: python

   import numpy as np
   from GGanalysis.gacha_layers import PityLayer
   from GGanalysis.basic_models import DualPityModel

   # 第一层数抽数，第二层数第一层产出的道具数。
   bottom = PityLayer([0, 0.5, 1])(None, item_pity=1)
   full, first = PityLayer([0, 0.5, 1])(bottom, item_pity=0)
   expected = DualPityModel([0, 0.5, 1], [0, 0.5, 1])(item_pity=1)
   assert np.allclose(first.dist, expected.dist)

可用组件
--------------------------------------

* ``PityLayer``：接受条件成功概率表，或直接接受 ``FiniteDist`` 形式的成功次数分布。
  概率表与概率质量数组不能混淆：传入列表/数组时按概率表解释。
* ``BernoulliLayer``：每次底层成功以概率 ``p`` 成为目标，重复尝试直至成功。
* ``MarkovLayer``：通过列向量转移矩阵计算到达状态 0 的步数；默认从状态 0
  开始，至少执行一步，因此对应返回时间。``begin_pos`` 指定条件起点。
  命中后需要继承状态时使用 :doc:`hit_process`。
* ``CouponCollectorLayer`` 使用 ``initial_types`` 和 ``target_types`` 表示已有和目标种数。
  ``group_p`` 是底层命中后获得组内物品的概率，默认 1，组内等概率。
* ``DynamicProgrammingLayer``：由函数生成成功次数分布，默认参数给出完整周期，
  调用参数给出首次条件分布。允许零次成功就已达标。

在 ``CommonGachaModel`` 中，``_build_parameter_list`` 按层返回字典列表。
例如 ``[{'item_pity': 10}, {}]`` 表示第一层垫 10 抽，第二层使用默认参数。
单目标只计算末层的条件分布。完整示例见 :doc:`../start_using/custom_gacha_model`。

随机和与等概率集齐
--------------------------------------

保底、Markov 和 DP 层共用同一随机和计算。若底层命中次数 N 至少为 1，
独立于底层等待花费，且首次花费 C 与后续 IID 花费 F 相互独立，则总花费 T 满足

.. math::

   E[T] &= E[C] + (E[N]-1) E[F], \\
   \mathrm{Var}(T) &= \mathrm{Var}(C) + (E[N]-1)\mathrm{Var}(F)
                          + \mathrm{Var}(N) E[F]^2 .

若 N 可取零，先条件于 N 为正，再与零花费分支混合。
组内有 m 种等概率物品，已有 a 种，目标 k 种，且 a < k。
设组内总概率为 g。已有 j 种时，底层命中后获得新种类的概率为 :math:`p_j=g(1-j/m)`。
用 C(z)、F(z) 表示首次和重置花费的概率生成函数，得到

.. math::

   H(z) = C(z) F(z)^{k-a-1}
          \prod_{j=a}^{k-1} \frac{p_j}{1-(1-p_j)F(z)} .

该乘积避免交替组合数相消，也无需除以可能为零的 F(z)。伯努利筛选是单阶段情形。
指定 :ref:`model_pull_budget` 中的预算时，按阶段展开生成函数。
第 j 阶段的成功概率为 p，首轮等待为 C，此后重置等待为 F，累计花费分布满足

.. math::

   D_j(z) = p C(z) D_{j-1}(z) + (1-p) F(z) D_j(z).

只有第一阶段使用带初始进度的 C，后续各阶段取 C = F。
每一步只依赖当前及更早的系数，递推到预算即停。失败可能反复发生，因此底层保底长度
只限制每一步需要回看的范围。直接把 FFT 长度缩到预算大小会导致尾部绕回前面。

``MarkovLayer`` 用 ``first_hitting_time`` 计算首次返回分布，剩余概率记录在
``tail_mass``。存在截断时，在可达子链上解方程求完整矩；若有正概率永不命中，
期望为正无穷，方差未定义。

.. _geometric_algorithms:

定长递推与 FFT
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* 指定预算时一次递推到该抽。底层输入有截断时，仅计算共同覆盖的前缀。
* 省略预算时，单阶段筛选和需要各阶段结果的查询使用定长递推。
  先按均值、方差和尾概率要求估算长度。实际尾质量超标时，长度翻倍后重新计算。
* 多阶段集齐只求最终分布时，用 FFT 计算生成函数乘积。倍增时检查期望、总质量
  和相邻长度的共同前缀。达到搜索阈值仍未收敛时，改用定长递推。

设总花费为 :math:`T`，当前算到第 :math:`B` 抽。对于完整输入，递推从滤波器终态
计算尾质量 :math:`q=P(T>B)`。由柯西不等式，表外的期望贡献满足

.. math::

   E[T\,\mathbf{1}_{T>B}] \le \sqrt{q\,E[T^2]}.

自动选长将期望误差要求换算为尾质量上限，并将上限控制在双精度机器精度以内。
超过 ``max_dist_len`` 后停止扩大，未达标的概率保留在 ``tail_mass`` 中。
完整期望和方差由各阶段的矩直接计算。

API
--------------------------------------

.. autoclass:: GGanalysis.gacha_layers.GachaLayer
   :members:
   :special-members: __call__

.. autoclass:: GGanalysis.gacha_layers.PityLayer
   :members:
   :special-members: __call__

.. autoclass:: GGanalysis.gacha_layers.BernoulliLayer
   :members:
   :special-members: __call__

.. autoclass:: GGanalysis.gacha_layers.MarkovLayer
   :members:
   :special-members: __call__

.. autoclass:: GGanalysis.gacha_layers.CouponCollectorLayer
   :members:
   :special-members: __call__

.. autoclass:: GGanalysis.gacha_layers.DynamicProgrammingLayer
   :members:
   :special-members: __call__
