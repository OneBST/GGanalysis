马尔可夫状态工具
======================================

定义位置：``GGanalysis/markov/``，公共入口为 ``GGanalysis.markov``。
首次使用先读 :doc:`markov_overview`，其中列出模块关系、构造入口和工具选择。
普通转移记录每一步的状态；按“获得一次目标”组合花费则见 :doc:`hit_process`。

状态编码与转移方向
--------------------------------------

``StateSpace([2, 1])`` 的每维参数是包含上界的最大值，状态形状为 ``(3, 2)``。
等价写法是 ``StateSpace.from_shape([3, 2])``。编码按 C 顺序，最后一维变化最快。
``oob`` 默认对越界报错；只有模型确实需要截断或循环时才用 ``clip`` / ``wrap``。

状态选择器按每个维度填写整数、``None``、切片或编号集合。例如
``[None, 1]`` 选择第二维为 1 的所有状态。
``select_ids`` 返回编号，``hit`` 求选中质量，``clear`` 和 ``hit_and_clear`` 会原地修改概率向量。

转移矩阵采用 ``P[to, from]``，一步传播为 ``p_next = P @ p``。
建边时调用 ``add(from_id, to_id, probability)``，或用 ``add_state`` 传入多维状态。
重复边的概率相加。``build(check=True)`` 检查完整转移的列和。

构建概率矩阵
--------------------------------------

* ``ProbabilityMatrixBuilder(from_space, to_space)`` 支持不同的起点和终点空间，
  返回形状为 ``(to_space.N, from_space.N)`` 的矩阵，适合构造部分事件。
* ``TransitionBuilder(space)`` 用于同一空间内的一步转移，``build()`` 返回
  ``MarkovTransition``。两种构建器的 ``matrix`` 都返回原始矩阵的独立副本，
  默认用 CSR，指定 ``backend="dense"`` 时用 NumPy 数组。

.. code-block:: python

   from GGanalysis.markov import ProbabilityMatrixBuilder, StateSpace

   full = StateSpace.from_shape([3])
   boundary = StateSpace.from_shape([2])
   edges = ProbabilityMatrixBuilder(full, boundary)
   edges.add_many([0, 0, 2], [1, 1, 0], [0.2, 0.3, 1.0])
   hit = edges.build()
   assert hit.shape == (2, 3)
   assert hit[1, 0] == 0.5

.. code-block:: python

   import numpy as np
   from GGanalysis.markov import StateSpace, TransitionBuilder, stationary_solve

   space = StateSpace.from_shape([2])
   builder = TransitionBuilder(space)
   builder.add_state([0], [0], 0.5)
   builder.add_state([0], [1], 0.5)
   builder.add_state([1], [0], 1.0)
   transition = builder.build(check=True)
   assert np.allclose(transition @ space.delta([0]), [0.5, 0.5])
   stationary, info = stationary_solve(transition, return_info=True)
   assert info.converged
   assert np.allclose(stationary, [2 / 3, 1 / 3])

首次命中与稳态
--------------------------------------

``first_hitting_time`` 对命中状态进行概率吸收，返回 ``(f, surv)``：
``f[t]`` 是第 t 步首次命中的质量，``surv`` 是计算结束仍未命中的质量。
它返回数组而非 ``FiniteDist``。``include_t0=True`` 将初始命中计入零步；
为假时先执行一步，可用于计算从目标状态出发的返回时间。
``return_pos=True`` 额外返回每个命中时刻的条件结束位置分布。

默认计算满 ``steps`` 步。指定 ``tail_tol`` 后，剩余质量不超过该阈值即停止。
查看 ``surv`` 可知实际剩余质量；阈值只控制概率质量，不控制尾部矩误差。

.. code-block:: python

   import numpy as np
   from GGanalysis.markov import StateSpace, MarkovTransition, first_hitting_time

   space = StateSpace.from_shape([2])
   transition = MarkovTransition(space, np.array([[0.5, 1.0], [0.5, 0.0]]))
   f, surv = first_hitting_time(transition, space.delta([1]), [0], steps=2)
   assert np.allclose(f, [0, 1, 0])
   assert surv == 0

   f, surv = first_hitting_time(
       transition, space.delta([1]), [0], steps=100, tail_tol=1e-8,
   )
   assert np.allclose(f, [0, 1])
   assert surv == 0

稳态满足 ``P @ pi = pi``，不能用任意初态下的一次等待时间直接取倒数替代稳态概率。

.. list-table:: 稳态求解选择
   :header-rows: 1

   * - 方法
     - 适用条件与检查
   * - ``stationary_solve``
     - 解约束线性系统；``auto`` 在直接法和迭代法之间选择，查看 ``return_info=True`` 的残差
   * - ``stationary_power``
     - 逐步迭代；周期链可能振荡，可用 ``lazy`` 保持原稳态并抑制周期性，检查收敛标记
   * - ``stationary_eigs``
     - 求特征值 1 的向量；检查归一化和残差，不将选出的一个向量视为所有初态的长期结果

``return_info=True`` 同时返回收敛信息和残差。
可约链可能有多个稳态，使用 ``ChainAnalysis`` 按初态计算进入各闭合类的概率。

状态结构、最终吸收与累计奖励
--------------------------------------

``ChainAnalysis(transition)`` 保存转移和空间的快照，外部修改不影响分析。
``closed_classes`` 返回闭合互通类编号，``reachable_from(ids)`` 返回可达编号
并包含起点。结构按严格正概率边判断，不将极小概率边当作零。

``absorption(initial, targets)`` 接受归一化初态，以及名称到状态 selector 的映射。
各目标类别必须互不重叠；首次进入任何目标后停止，不要求原目标已经是吸收态。
返回 ``AbsorptionResult``，``probabilities`` 是各目标的竞争吸收概率，
``never_hit`` 是永不进入目标并集的概率。默认计入零步命中；
``include_t0=False`` 先传播一步，可计算首次返回。

内部排除无法到达目标的区域，提取继续状态上的 Q，解
``(I-Q) x = initial_U`` 得到期望访问次数，然后汇总进入目标的质量。
只缓存最近一次继续状态划分的线性分解，不构造逆矩阵。

.. code-block:: python

   import numpy as np
   from GGanalysis import ChainAnalysis, MarkovTransition, StateSpace, StateRewards

   # 从状态 0 下一步以 0.4 成功、0.6 失败，两个终态都吸收。
   chain = MarkovTransition(StateSpace.from_shape([3]), np.array([
       [0, 0, 0], [0.4, 1, 0], [0.6, 0, 1],
   ]))
   analysis = ChainAnalysis(chain)
   result = analysis.absorption([1, 0, 0], {"success": [1], "failure": [2]})
   assert result.probabilities == {"success": 0.4, "failure": 0.6}
   assert result.never_hit == 0
   rewards = StateRewards(chain.space, {"steps": [1, 1, 1]})
   total = analysis.expected_reward_until(
       [1, 0, 0], {"success": [1], "failure": [2]}, rewards,
   )
   assert total["steps"] == 1

``expected_reward_until`` 用访问次数和一步期望奖励求累计期望，包括进入目标的最后一步。
要求从初态几乎必然终止，失败终点也可列入目标。
``long_run_state(initial)`` 按进入各闭合类的概率混合各类稳态，返回长期平均占用比例。

固定步数事件数量与奖励波动
--------------------------------------

``event_count_state_dist(event_matrices, initial, steps)`` 的第 r 个矩阵为
``K_r[end, start]``，表示一步获得 r 件及结束状态的联合概率。
矩阵总和须列归一化；一次可以获得多个，计数和转移不要求独立。
结果是 ``StateDist``，累计轴此时表示数量，通过 ``marginal_cost()`` 得到数量分布。

默认的 ``strategy='step'`` 逐步传播稀疏事件矩阵。
``strategy='power'`` 将矩阵转成稠密状态核，使用快速幂；``method`` 选择卷积后端。
单步至多一件时，顺序传播的时间为 :math:`O(n^2 E)`，空间为 :math:`O(n N)`，
其中 n 是步数，E 是非零边数，N 是状态数。

.. code-block:: python

   import numpy as np
   from GGanalysis import event_count_state_dist, TransitionRewards

   events = [np.array([[0.7]]), np.array([[0.3]])]
   counts = event_count_state_dist(events, [1], 10).marginal_cost()
   reward = TransitionRewards.from_events(events)
   mean, variance = reward.cumulative_moments([1], 10)
   assert abs(mean - 3) < 1e-12
   assert abs(variance - 2.1) < 1e-12

``TransitionRewards`` 保存奖励与转移的联合一、二阶矩。
``from_events`` 从事件矩阵构造这两个矩，``cumulative_moments`` 逐步递推累计均值和方差。

``ChainAnalysis.long_run_rewards`` 用泊松方程求各闭合类的长期奖励率和方差增长率。
各类平均率不同时，整体累计方差含平方级项，其系数为 ``between_class_variance``。
独立 0/1 奖励的方差增长率为 p(1-p)，可用于核对结果。

事件、奖励与分类汇总
--------------------------------------

``rewards.py`` 中的 ``StateRewards`` 记录从各状态出发执行一步时的期望奖励。
输入是 ``{名称: 长度为 N 的权重向量}``；``expectation(p)`` 对归一化分布执行
``R @ p``，返回各名称对应的一步期望。传入逐抽稳态分布即得到长期每抽奖励率。
事件指示量的期望是事件概率，奖励数量可以大于 1，各事件也可以重叠。
因此奖励权重不是转移矩阵，不要求列和为 1，也不自动归一化。

.. code-block:: python

   from GGanalysis.markov import StateRewards, group_mass
   from GGanalysis.markov import StateSpace

   space = StateSpace.from_shape([2])

   rewards = StateRewards(space, {
       "event": [0.5, 1.0],
       "bonus": [0.5, 0.0],  # 可以和 event 同时发生
       "coins": [2.0, 5.0],
   })
   rates = rewards.expectation([2 / 3, 1 / 3])
   assert abs(rates["event"] - 2 / 3) < 1e-12
   assert abs(rates["coins"] - 3.0) < 1e-12
   assert group_mass([0.2, 0.3, 0.1], ["A", "A", "B"]) == {"A": 0.5, "B": 0.1}

``group_mass(mass, labels)`` 按同形状标签求和，适合互斥分类。
重叠事件分别设置权重。求条件概率时，例如只统计实际掷骰的落点，
用每抽进入该格子的概率除以每抽掷骰的概率。

多稀有度保底
--------------------------------------

``PriorityPityChain`` 按编号从小到大处理互斥道具。默认取原始概率与剩余概率的较小值，
``conditional=True`` 时用剩余概率乘以该类条件概率。``remove_pity=True``
使高优先级命中也重置低优先级计数。``fixed_high=True`` 使最高档按固定周期前进，
提前命中不改变周期。
状态数是各类 ``len(table)+extra_state-1`` 的乘积，类别数增加时可能迅速膨胀。
``stationary_rates`` 返回各类长期每抽概率；``interarrival_dist`` 是平稳条件下
相邻两次该类命中的间隔。``post_hit_state`` 返回刚命中后的状态分布。
指定低星 UP 或计算多件时见 :doc:`joint_pity`。

``PriorityPityChain.item_num_dist(item_type, pull, initial=None)`` 返回指定类别
在固定抽数内的数量分布。默认从随机一抽前的稳态开始，也可传入完整初态。
``stationary_item_count_distribution`` 用于单类别稳态查询，返回长度为 pulls+1
的数组。应用见 :doc:`../start_using/stationary_distribution`。

API
--------------------------------------

.. autoclass:: GGanalysis.markov.state_space.StateSpace
   :members:

.. autoclass:: GGanalysis.markov.transition.MarkovTransition
   :members:

.. autoclass:: GGanalysis.markov.builder.TransitionBuilder
   :members:

.. autoclass:: GGanalysis.markov.builder.ProbabilityMatrixBuilder
   :members:

.. automodule:: GGanalysis.markov.stationary
   :members:

.. automodule:: GGanalysis.markov.absorption
   :members:

.. automodule:: GGanalysis.markov.rewards
   :members:

.. autoclass:: GGanalysis.markov.priority_pity.PriorityPityChain
   :members:

.. autofunction:: GGanalysis.markov.priority_pity.stationary_item_count_distribution
