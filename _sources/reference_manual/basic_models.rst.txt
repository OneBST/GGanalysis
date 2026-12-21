基础抽卡模型
======================================

定义位置：``GGanalysis/basic_models.py``。先使用现成模型，不能表达机制时再
组合 :doc:`gacha_layers`，或使用 :doc:`state_distribution` 保留跨次状态。

选择现成模型
--------------------------------------

.. list-table:: 模型与机制
   :header-rows: 1
   :widths: 42 58

   * - 模型
     - 表达的机制
   * - ``BernoulliGachaModel``
     - 每抽以固定概率成功，计算获得指定数量目标所需抽数
   * - ``PityModel``
     - 成功概率仅由当前保底进度决定，获得目标后重置
   * - ``DualPityModel``
     - 两层保底：底层获得道具，上层按底层道具次数保底获得目标
   * - ``PityBernoulliModel``
     - 底层保底，每次底层成功后以固定概率成为目标
   * - ``DualPityBernoulliModel``
     - 两层保底后，再以固定概率筛选目标
   * - :doc:`joint_pity` 中的 ``JointPityModel``
     - 高星与低星共用抽次，低星支持长期卷积近似和逐抽联合计算
   * - ``CouponCollectorModel``
     - 每抽按固定概率获得组内物品，计算集齐指定种类数所需次数
   * - ``PityCouponCollectorModel``、``DualPityCouponCollectorModel``
     - 一层或两层保底后按固定概率获得组内物品，计算集齐所需抽数
   * - ``GeneralCouponCollectorModel``
     - 每抽各物品概率可不同，按物品名称指定已拥有和目标集合

例如保底表 ``[0, 0.5, 1]`` 表示第一抽成功概率为 0.5，失败后第二抽必定成功。
第二层表 ``[0, 0.5, 1]`` 的单位则是底层道具个数，不是抽数。

.. code-block:: python

   from GGanalysis.basic_models import DualPityModel, GeneralCouponCollectorModel

   model = DualPityModel([0, 0.5, 1], [0, 0.5, 1])
   result = model(item_num=2, item_pity=1, up_pity=0)
   result.validate()
   assert abs(result.exp - 4.0) < 1e-10

   collection = GeneralCouponCollectorModel([0.2, 0.3], item_name=["A", "B"])
   # 剩余 0.5 概率不获得这两种物品；已拥有 A，只需等到 B。
   result = collection(init_item=["A"], target_item=["A", "B"])
   assert abs(result.exp - 1 / 0.3) < 1e-8

参数与结果
--------------------------------------

* ``item_num`` 为目标数。正目标数时，``multi_dist=True`` 返回从零件到目标件数
  的累计花费分布列表。``CommonGachaModel`` 对零目标直接返回 ``FiniteDist([1])``。
* ``item_pity`` 为连续未出底层道具的抽数，``up_pity`` 通常按底层道具个数计。
* 等概率集齐用 ``initial_types`` 和 ``target_types`` 指定已有种数和目标总种数；
  不等概率集齐用 ``init_item`` 和 ``target_item`` 指定集合。已经达标时花费为零。
* ``BernoulliGachaModel`` 用 ``calc_pull`` 限定抽数，剩余概率记在 ``tail_mass``。
  省略上限时，按第 k 次成功所需抽数在表外的期望占比确定长度，再生成一次概率表。
  保留完整期望和方差，用二项分布直接计算尾质量。

组内等概率集齐
--------------------------------------

``CouponCollectorModel``、``PityCouponCollectorModel`` 和 ``DualPityCouponCollectorModel``
都可用关键字参数 ``group_p`` 指定组内总概率，默认为 1。无保底时每抽判定一次，
有保底时在最后一层保底命中后判定。组内共 m 种，已有 j 种时，本次判定获得
新种类的概率为 :math:`g(m-j)/m`，其中 g 为 ``group_p``。

.. code-block:: python

   from GGanalysis import PityCouponCollectorModel

   # 每两抽获得一件高星物品。两个目标各占高星的 35%。
   model = PityCouponCollectorModel([0, 0, 1], 2, group_p=0.7)
   ds = model(multi_dist=True, calc_pull=4)
   assert abs(ds[1].cdf[2] - 0.7) < 1e-12
   assert abs(ds[2].cdf[4] - 0.7 * 0.35) < 1e-12

.. _model_pull_budget:

只计算预算内的概率
--------------------------------------

``calc_pull=B`` 包含第 B 抽。保底伯努利模型、双重保底伯努利模型和三种等概率集齐模型
同时支持 ``calc_pull`` 与 ``multi_dist``。预算外未达标的概率保存在 ``tail_mass``，
``exp``、``var`` 仍为完整花费的期望和方差。底层输入已经截断时只计算共同覆盖的部分。

.. code-block:: python

   from GGanalysis import PityBernoulliModel, PityCouponCollectorModel

   # 每两抽出现一次高星，每次高星有一半概率是目标。
   model = PityBernoulliModel([0, 0, 1], 0.5)
   d = model(1, calc_pull=3)
   assert len(d) == 4 and d.cdf[3] == 0.5 and d.tail_mass == 0.5
   assert d.exp == 4 and d.var == 8

   # 已有一种，一次求出到达各个总种数的分布。
   collect = PityCouponCollectorModel([0, 0, 1], 4)
   ds = collect(initial_types=1, target_types=3, multi_dist=True, calc_pull=6)
   assert len(ds) == 4 and ds[1].exp == 0
   assert ds[2].cdf[2] == 0.75
   assert ds[3].cdf[4] == 0.375

集齐列表下标为总种数，已达到的各档均为零花费。非等概率集合
``GeneralCouponCollectorModel`` 可用 ``calc_pull`` 查询指定集合，保留完整期望；
各物品的身份会影响概率，仍按目标集合单独查询。

计算方式
--------------------------------------

对重置后各周期独立的模型，设首次条件分布为 ``c``，后续重置周期分布为 ``f``，获得 n 件的花费分布为
``c * f ** (n - 1)``。首次花费与后续周期独立，后续周期独立同分布。
有跨次状态依赖时，见 :doc:`../start_using/stateful_models`。

通常只需指定目标份数。已知预算时传入 ``calc_pull``，保底伯努利和等概率集齐模型
会一次递推到指定抽次。省略预算时，单阶段筛选或查询所有阶段使用自动选长的定长递推。
只求最终集齐分布时，多阶段使用生成函数 FFT。独立重复获取同一目标只求最终分布时使用卷积幂。

``e_error`` 控制期望等收敛检查，``max_dist_len`` 是停止继续扩展的阈值，
实际长度可能更长。算法细节见 :ref:`geometric_algorithms`，截断说明见 :doc:`basic_tools`。

只求期望与方差
--------------------------------------

普通保底、双重保底、伯努利筛选和等概率集齐模型支持 ``moments``。
调用 ``model(...).exp`` 会先生成抽数分布；若只需均值与方差，
``moments`` 沿层传播矩，省去多件卷积和集齐的 FFT。
不等概率集齐的期望查询见 :doc:`coupon_collection`。

.. code-block:: python

   from GGanalysis import DualPityModel, PityCouponCollectorModel

   model = DualPityModel([0, 0.5, 1], [0, 0.5, 1])
   mean, variance = model.moments(2, item_pity=1, up_pity=0)
   assert mean == 4.0
   collect = PityCouponCollectorModel([0, 0.5, 1], 2)
   assert collect.moments(initial_types=0) == (4.5, 5.25)
   assert collect.moments(initial_types=2) == (0., 0.)

已有分布可直接读取 ``exp``、``var`` 和 ``cdf``。

API
--------------------------------------

.. autoclass:: GGanalysis.basic_models.GachaModel
   :members:
   :special-members: __call__

.. autoclass:: GGanalysis.basic_models.CommonGachaModel
   :members:
   :special-members: __call__

.. autoclass:: GGanalysis.basic_models.BernoulliGachaModel
   :members:
   :special-members: __call__

.. autoclass:: GGanalysis.basic_models.PityModel
   :members:
   :inherited-members: CommonGachaModel
   :special-members: __call__

.. autoclass:: GGanalysis.basic_models.DualPityModel
   :members:
   :inherited-members: CommonGachaModel
   :special-members: __call__

.. autoclass:: GGanalysis.basic_models.PityBernoulliModel
   :members:
   :inherited-members: CommonGachaModel
   :special-members: __call__

.. autoclass:: GGanalysis.basic_models.DualPityBernoulliModel
   :members:
   :inherited-members: CommonGachaModel
   :special-members: __call__

.. autoclass:: GGanalysis.basic_models.CouponCollectorModel
   :members:
   :inherited-members: CommonGachaModel
   :special-members: __call__

.. autoclass:: GGanalysis.basic_models.PityCouponCollectorModel
   :members:
   :inherited-members: CommonGachaModel
   :special-members: __call__

.. autoclass:: GGanalysis.basic_models.DualPityCouponCollectorModel
   :members:
   :inherited-members: CommonGachaModel
   :special-members: __call__

.. autoclass:: GGanalysis.basic_models.GeneralCouponCollectorModel
   :members:
   :special-members: __call__
