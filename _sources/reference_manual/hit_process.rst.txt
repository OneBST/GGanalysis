带命中标记的过程
======================================

定义位置：``GGanalysis/markov/hit_process.py``，从 ``GGanalysis.markov`` 导入。
工具选择及其与普通状态链的关系见 :doc:`markov_overview`。
适用于每步至多获得一个目标、规则不随时间改变的有限状态过程。
它将逐步转移转换成 :doc:`state_distribution`，避免每个游戏重复实现命中递推。

完整状态与边界状态
--------------------------------------

完整状态记录每次抽取前需要的全部信息；边界状态记录刚获得目标后，影响下一轮的全部信息。
例如完整状态为“保底进度、特殊计数器”，命中时保底归零，边界就只需特殊计数器。

``HitTransitionBuilder(full_space, boundary_space, embed)`` 分别收集：

* ``add_miss(from_id, to_id, probability)``：未命中，终点属于完整空间。
* ``add_hit(from_id, boundary_id, probability)``：命中，终点属于边界空间。
* ``embed``：将边界状态映射到下一轮完整起点。可传每个边界对应的完整编号，
  或形状为 ``(完整状态数, 边界状态数)`` 的概率矩阵。

设未命中矩阵为 M、命中矩阵为 H、嵌入矩阵为 E，则每抽普通转移为
``P = M + E @ H``，周期核第 ``t >= 1`` 层为 ``H @ M**(t-1) @ E``。
``build(check=True)`` 检查命中和未命中的总概率，以及嵌入矩阵的列和。

首次与连续命中
--------------------------------------

``first_hit`` 返回首件花费与边界状态的联合分布，``cycle_kernel`` 返回周期核。
多次查询可用 ``HitProcessAnalysis(process, max_steps)`` 复用周期核和稳态结果。
初态按次传入，``max_steps`` 限制单个周期的步数。

* ``first_state_dist`` 求首件，``nth_state_dist`` 求第 n 件累计花费与结束状态。
  后者默认逐次传播，``strategy='power'`` 使用周期核快速幂。
* ``iter_state_dists`` 依次产生第 1 至 n 件的结果。
* ``moments`` 只求累计花费的期望和方差。按结束状态保留首件的矩，
  再将每个周期的花费作为奖励传播，要求首件和所需周期核完整。
* ``item_num_dist`` 求预算内的命中次数，周期核须覆盖预算内系数。
  还需预算结束时的完整状态时，用 ``event_count_state_dist`` 逐步统计。

.. code-block:: python

   import numpy as np
   from GGanalysis.markov import StateSpace, HitTransitionBuilder, HitProcessAnalysis

   # 首抽一半成功；失败后下一抽必成。每次成功后保底归零。
   full = StateSpace.from_shape([2])
   boundary = StateSpace.from_shape([1])
   builder = HitTransitionBuilder(full, boundary, embed=[0])
   builder.add_hit(0, 0, 0.5)
   builder.add_miss(0, 1, 0.5)
   builder.add_hit(1, 0, 1.0)
   process = builder.build(check=True)
   analysis = HitProcessAnalysis(process, max_steps=2)
   initial = full.delta([0])
   analysis.kernel.validate()
   assert np.allclose(analysis.first_state_dist(initial).marginal_cost().dist, [0, 0.5, 0.5])
   assert np.allclose(analysis.nth_state_dist(2, initial).marginal_cost().dist, [0, 0, 0.25, 0.5, 0.25])
   assert np.allclose(analysis.first_state_dist(full.delta([1])).marginal_cost().dist, [0, 1])
   assert abs(analysis.long_run_hit_rate - 2 / 3) < 1e-10

从局部层矩阵自动构建
--------------------------------------

连续未命中次数相同的状态构成一层。未命中时前进一层，命中后重置到第 0 层。
例如有 A、B 两种模式且最迟第三抽命中，完整状态依次为 (0,A)、(0,B)、
(1,A)、(1,B)、(2,A)、(2,B)。

``HitProcess.from_layers`` 接受每层的命中和未命中矩阵，自动组装稀疏转移并启用
分层计算。最后一层的未命中矩阵须为零。指定 ``initial_layer`` 时，
``initial`` 只需给出该层的状态分布。

.. code-block:: python

   import numpy as np
   from GGanalysis.markov import StateSpace, HitProcess

   full = StateSpace.from_shape([3, 2])
   boundary = StateSpace.from_shape([2])
   identity = np.eye(2)
   layered = HitProcess.from_layers(
       full, boundary,
       hit_layers=[0.2*identity, 0.5*identity, identity],
       miss_layers=[0.8*identity, 0.5*identity, np.zeros((2, 2))],
       embed=[0, 1],
   )
   assert np.allclose(layered.cycle_kernel(3).coeff[:, 0, 0], [0, 0.2, 0.4, 0.4])

例如异环只需构造一次位置移动矩阵，再按落点命中率逐行拆分为命中和未命中矩阵。
普通阶段、变格阶段分别复用各自的层矩阵，硬保底层使用原地命中的单位矩阵；
完整状态组装和周期核递推均交给公共工具。见 :doc:`../games/neverness_to_everness/index`。

有限步剩余概率
--------------------------------------

设置 ``return_remaining=True`` 时，``first_hit`` 额外返回截止时的未命中概率，
``cycle_kernel`` 按起点分别返回未命中概率。以上面的两抽保底为例，
只计算第一抽时，命中和剩余概率各为 0.5。

.. code-block:: python

   joint, remaining = process.first_hit(initial, 1, return_remaining=True)
   dist = joint.marginal_cost(tail_mass=remaining)
   assert dist.p_sum == dist.tail_mass == 0.5

剩余概率可能包含永不命中的路径。单独的尾质量无法确定尾部期望和结束状态。

稳态统计
--------------------------------------

``post_hit_stationary`` 是命中时观察到的边界状态分布；
``steady_full_state`` 是随机观察一抽之前的完整状态分布，长周期会占用更多观察时间，
所以这两个量不可互换。``steady_dist`` 是稳态命中周期的花费分布，
``long_run_hit_rate`` 为其期望的倒数。

有限保底应覆盖所有起点的完整周期。无限尾部需要检查尾部对期望的影响；
边界链有多个闭合类时，稳态可能不唯一。

API
--------------------------------------

.. autoclass:: GGanalysis.markov.hit_process.HitTransitionBuilder
   :members:
   :undoc-members:

.. autoclass:: GGanalysis.markov.hit_process.HitProcess
   :members:

.. autoclass:: GGanalysis.markov.hit_process.HitProcessAnalysis
   :members:
   :undoc-members:
