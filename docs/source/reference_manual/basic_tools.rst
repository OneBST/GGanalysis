一维分布与基础工具
======================================

定义位置：``GGanalysis/distribution_1d.py``。``FiniteDist.dist[t]`` 表示非负整数
花费恰为 t 的概率质量，不是第 t 抽的条件成功率。保底概率表用 ``p2dist``
或 ``FiniteDist.from_pity_p`` 转成花费分布。

可直接使用 ``from GGanalysis import FiniteDist``。基础分布运算只依赖 NumPy，
较大卷积和 FFT 按需加载 SciPy。

线性升率与硬保底
--------------------------------------

``max_pull`` 决定列出多少抽，``hard_pity`` 决定从哪一抽起必出。
仅设置表长时，按升率曲线计算到末项，超过 100% 的概率封顶。
未出货的剩余概率保留在 ``p2dist`` 的 ``tail_mass`` 中。

.. code-block:: python

   from GGanalysis import linear_p_increase, p2dist

   curve = linear_p_increase(.1, 3, .1, max_pull=5)   # 第 5 抽概率 40%
   capped = linear_p_increase(.1, 3, .1, hard_pity=5) # 第 5 抽必出
   assert abs(p2dist(curve).tail_mass - .27216) < 1e-12
   assert p2dist(capped).tail_mass == 0

构造与运算
--------------------------------------

``FiniteDist`` 接受列表、数组或另一个分布。``delta(t)`` 表示确定花费，
``from_cdf`` 从累计概率构造，``mixture`` 按权重混合多个分布。
构造器不自动归一化，概率用途应调用 ``validate()`` 检查。

.. code-block:: python

   import numpy as np
   from GGanalysis.distribution_1d import FiniteDist

   dist = FiniteDist.from_pity_p([0, 0.5, 1])
   dist.validate()
   assert np.allclose(dist.dist, [0, 0.5, 0.5])
   assert dist.exp == 1.5
   assert dist.var == 0.25
   assert np.allclose((dist ** 2).dist, [0, 0, 0.25, 0.5, 0.25])
   mixed = FiniteDist.mixture([FiniteDist.delta(1), FiniteDist.delta(3)], [0.25, 0.75])
   assert mixed.exp == 2.5

.. list-table:: 运算含义
   :header-rows: 1

   * - 表达式
     - 含义
   * - ``a * b``
     - 两个独立花费之和的分布；不要求同分布
   * - ``a ** n``
     - n 个 IID 花费之和；n 为非负整数，0 次为零花费分布
   * - ``a + b``
     - 概率系数逐项相加，不是随机变量相加
   * - ``w * a``
     - 概率质量乘权重，不是将花费乘 w
   * - ``a ** count_dist``
     - 按次数分布混合卷积幂；概率解释要求次数独立于各次 IID 花费

``mixture`` 不强制权重非负或和为 1，由调用者保证概率解释。
CDF 的第 t 项为花费不超过 t 的概率。``quantile_point(q)`` 搜索 CDF 首次达到 q
的位置；若截断数组未达到 q，返回的是数组长度，不能视为已求得的分位点。

只读视图与修改
--------------------------------------

``dist.dist`` 与 ``dist.cdf`` 为只读视图，避免绕过缓存失效机制。
通过对象下标赋值或 ``set_dist`` 修改分布；修改会使旧的统计量、卷积幂缓存、
尾质量及附加信息失效。``set_dist`` 可同时提供与新数组匹配的统计信息。

.. code-block:: python

   from GGanalysis.distribution_1d import FiniteDist

   dist = FiniteDist([0, 0.5, 0.5])
   old_mean = dist.exp
   dist[1:3] = [0.25, 0.75]
   assert dist.exp == 1.75
   dist.set_dist([0, 1], tail_mass=0)
   dist.validate()
   assert dist.exp == 1

截断、统计量与条件化
--------------------------------------

``p_sum`` 为已存储的概率和，``tail_mass`` 为未存储的质量，未知时为 ``None``。
已知尾质量时，``validate()`` 检查两者之和是否为 1。若模型提供完整的理论矩，
``exp``、``var`` 直接采用该值；否则明显缺失质量时返回 ``nan``。

``dist2p`` 和垫抽条件化将已知尾质量计入尚未命中的概率。
例如保底表 ``[0, 0.5, 0.5]`` 在首抽未命中后，第二抽成功率仍为 0.5，
剩余 0.5 在表外。``normalized()`` 则给出条件于落在表内的分布。

卷积的未表示质量对应至少一个输入落在表外，可能影响结果数组内的系数。
仅有零花费一项且概率不足 1 时，直接传入 ``FiniteDist([mass], tail_mass=...)``；
``from_cdf`` 对单元素输入返回零花费必然分布。

.. code-block:: python

   from GGanalysis.distribution_1d import FiniteDist

   partial = FiniteDist([0, 0.5, 0.25], tail_mass=0.25)
   partial.validate()
   assert partial.p_sum == 0.75
   conditional = partial.normalized()
   assert abs(conditional.exp - 4 / 3) < 1e-12

数量分布与集齐
--------------------------------------

``independent_item_num_dist(f_dist, pull, c_dist=None)`` 计算固定抽数内的目标数量。
每次等待花费须为正整数，首件使用 ``c_dist``，后续周期独立同分布。
有状态继承时使用 :doc:`state_distribution` 中的 ``stateful_item_num_dist``。

已有前 k 件的累计花费分布时，可用 ``calc_item_num_dist`` 相邻作差。
最后一项表示至少 k 件。两种方法都需要输入覆盖预算内的全部概率系数。

.. code-block:: python

   from GGanalysis.distribution_1d import independent_item_num_dist

   # 每五抽必得一个目标，三抽内必定尚未获得。
   count = independent_item_num_dist(FiniteDist.delta(5), 3)
   assert count.dist.tolist() == [1.0, 0.0, 0.0, 0.0]

不等概率集齐的低层工具定义于 ``GGanalysis/markov/coupon_collection.py``；
常规用户优先使用 :doc:`basic_models` 中的集齐模型。
固定概率的适用条件、位掩码状态和完整示例见 :doc:`coupon_collection`。

数值计算与边界
--------------------------------------

方差采用中心化公式。熵计算忽略零概率项，熵率要求正期望，
相对同均值伯努利过程的随机度要求期望大于 1。

短序列用 NumPy 直接卷积，较长序列由 SciPy 选择直接卷积或 FFT。
两侧系数都非负时，FFT 产生的微小负值按零处理，超出容差则报错。
由输入首尾的零可确定不可能取到的抽数，区间外的系数也置零。
这些处理只保证非负和取值边界，累计概率、总质量和矩的误差仍可能增大。
带符号的序列保留负系数。
整数幂按二进制拆分并缓存中间幂，0 次幂表示零花费。
FFT 的舍入噪声会影响极小尾概率。需要保留这类概率时，用
``accurate_pow`` 或 ``accurate_conv`` 全程直接卷积，仍受浮点下溢限制。

API
--------------------------------------

.. autoclass:: GGanalysis.distribution_1d.FiniteDist
   :members:

.. automodule:: GGanalysis.distribution_1d
   :members: linear_p_increase, pad_zero, cut_dist, calc_expectation, calc_variance, dist2cdf, cdf2dist, p2dist, dist2p, p2exp, p2var, calc_item_num_dist, independent_item_num_dist, calc_bernoulli_obtain, accurate_conv

集齐工具的 API 统一维护在 :doc:`coupon_collection`：
:class:`~GGanalysis.markov.coupon_collection.GeneralCouponCollection` 与
:func:`~GGanalysis.markov.coupon_collection.get_equal_coupon_collection_exp`。
