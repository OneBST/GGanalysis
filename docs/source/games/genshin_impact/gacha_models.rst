.. _genshin_gacha_model:

原神抽卡模型
========================

**统计模型**

GGanalysis 使用基本的抽卡模板模型结合 `原神抽卡系统参数 <https://www.bilibili.com/read/cv10468091>`_ 定义了一系列可以直接取用的抽卡模型。

此外，还针对性编写了如下模板模型：

    适用于计算5.0版本前武器活动祈愿定轨时获取道具问题的模型
    :class:`~GGanalysis.games.genshin_impact.gacha_model.ClassicGenshin5starEPWeaponModel`

    适用于计算在活动祈愿中获得常驻祈愿五星/四星道具的模型
    :class:`~GGanalysis.games.genshin_impact.ClassicGenshinCommon5starInUPpoolModel`

.. attention::

   常驻五星角色、武器类别模型已包含“平稳机制”。普通 ``common_5star``
   仍表示任意五星。
   明光双计数器和类别权重均为机制猜想/拟合模型，不代表官方确认参数。

参数意义
------------------------

    - ``item_num`` 为目标件数，默认 1

    - ``multi_dist`` 是否以列表返回获取 0-item_num 个物品的所有分布列

    - ``item_pity`` 道具保底状态，通俗的叫法为水位、垫抽

    - ``up_pity`` UP道具保底状态，设为 1 即为玩家所说的大保底

    - ``ep_pity`` 当前武器定轨模型的命定值状态；经典武器模型使用 ``fate_point``，二者不可混用

    - ``cr_counter`` 「捕获明光」计数器，按当前模型状态定义取值；不等同于简单连歪次数

    - ``cr_counter_b`` 明光 B 计数器，默认 3；仅知道 A 不能推断 B

基本模型
------------------------

**角色活动祈愿及常驻祈愿获得五星道具的模型**

.. automethod:: GGanalysis.games.genshin_impact.gacha_model.common_5star

任意四星、任意 UP 和指定 UP 均计入五星占位。默认卷积长期目标间隔，
``.joint()`` 从当前进度逐抽计算，见 :ref:`joint_pity_model`。
区分角色、武器及非 UP 类别时用 ``joint_4star``。

.. list-table:: 四星目标
   :header-rows: 1
   :widths: 24 30 46

   * - 卡池
     - 目标
     - 入口
   * - 角色池与常驻池
     - 任意四星
     - ``common_4star``
   * - 角色池
     - 任意 UP 四星角色
     - ``up_4star_character``
   * - 角色池
     - 指定 UP 四星角色
     - ``up_4star_specific_character``
   * - 武器池
     - 任意四星
     - ``common_4star_weapon``
   * - 武器池
     - 任意 UP 四星武器
     - ``up_4star_weapon``
   * - 武器池
     - 指定 UP 四星武器
     - ``up_4star_specific_weapon``

四星联合模型
------------------------

.. autofunction:: GGanalysis.games.genshin_impact.joint_4star

.. code:: python

    from GGanalysis.games.genshin_impact import joint_4star

    # 角色活动池，抽到第 7 个指定 UP 四星角色
    d = joint_4star(7, pool="character", target="specific_up")
    print(d.exp, d.tail_mass)

    # 常驻池，距最近四星角色 17 抽、武器 6 抽。返回第 0 至 3 件的等待分布
    ds = joint_4star(3, True, pool="standard", target="character",
                     item_pity=6, character_pity=17, weapon_pity=6, five_star_pity=73)
    print(ds[3].exp)

    # 武器活动池，到第 100 抽仍未拿到两件非 UP 四星角色的概率
    d = joint_4star(2, pool="weapon", target="off_character", max_steps=100, tail_tol=0)
    print(d.tail_mass)

以下为计算采用的概率模型与假设。
同一期内固定名单，不覆盖新手指定抽、集录祈愿或跨期变更。
默认从零开始。仅知道四星进度时，类别目标沿用两类同步起算的假设，
不能当成未知历史的平稳分布。活动池的 UP 命中率采用常用模型值，
当期 UP 与非 UP 候选互斥。角色活动池与武器活动池的四星小保底命中率
分别为 50% 和 75%，未中后下次四星必为 UP。

五星优先使用概率，四星最多分到剩余概率。五星保留四星进度，
连续五星可以继续顺延。普通四星按角色和武器各自的未出抽数加权，
角色活动和常驻从第 18 抽开始，武器活动从第 15 抽开始。
两类分别按 255 或 300 起算，每次增加基础权重的十倍，较大权重优先占用
10000 上限。UP 跳过该次类别选择，仍更新对应类别进度。
两类同时达到上限时保留等待更久的一类，极端的同进度同权重按角色优先处理。

抽到四星后五星进度仍会影响下一轮。例如五星进度为 88、四星进度为 0 时，
本抽有 3.4% 概率出四星。若出了四星，下一抽必出五星。
若先出五星再出四星，随后一抽出四星的概率为 5.1%。
因此直接卷积单件间隔只给出近似结果。
模型逐抽用命中和未命中稀疏矩阵传播状态与已获件数的联合概率。
只问任意四星或 UP 时可消去类别状态，问任意四星时还可消去 UP 标志。

以各项进度为零的角色活动池为例，指定 UP 四星第七件的期望约为
241.248 抽。有限步计算的尾部保留在 ``tail_mass`` 中，
``p_sum + tail_mass`` 应在浮点误差内等于 1。
主动截断时，可读 ``p_sum`` 或 ``tail_mass`` 查询预算内的结果。
任意四星和 UP 目标会另算完整矩，角色与武器类别目标只计算指定范围内的分布。
小规模验证覆盖三种池的 17 种池与目标组合，前 14 抽前三件的各项概率
与不压缩进度的逐抽枚举一致。任意四星固定预算概率另与
``PriorityPityChain`` 的件数分布交叉核对。

角色活动祈愿模型
------------------------

**角色活动祈愿5.0版本后获得UP五星角色的模型**

.. automethod:: GGanalysis.games.genshin_impact.gacha_model.up_5star_character

.. automethod:: GGanalysis.games.genshin_impact.gacha_model.CapturingRadianceModel.moments

**角色活动祈愿5.0版本前获得UP五星角色的模型**

.. automethod:: GGanalysis.games.genshin_impact.gacha_model.classic_up_5star_character

.. code:: python

    import GGanalysis.games.genshin_impact as GI
    # 原神角色池的计算
    print('角色池在垫了20抽，有大保底，捕获明光计数器为2的情况下抽3个UP五星抽数的分布')
    dist_c = GI.up_5star_character(item_num=3, item_pity=20, up_pity=1, cr_counter=2)
    print('期望为', dist_c.exp, '方差为', dist_c.var, '分布为', dist_c.dist)

捕获明光双计数器
------------------------

初始计数器为 A=1、B=3。普通小保底不歪令 A 减 1、B 减 2，最低为零；
歪令 A 加 1、B 加 3；触发明光后重置为 (1,3)。大保底只清除保证标记，
不改变两个计数器。A=3 时必定直接触发明光，其余 A 值下概率只由 B 决定：
B=0～5 为零，6、7、8、9 分别为 1%、5%、25%、99%，B>=10 为 100%。
B 概率为用户提供的拟合估计，保留在 ``CR_B_P`` 单处定义。

这里“触发概率”是直接明光分支的概率 c，而不是原本会歪时的救回概率。
普通不歪、歪各占剩余概率 (1-c)/2；A、B 同时由结果更新，因此状态分布
存在相关性，不能分别求分布后相乘。自定义 ``cr_p``、``cr_b_p`` 时取两者
较大值；默认 A 表只有强制触发项。

模型在五星层使用 ``HitProcessAnalysis``，每件 UP 最多消耗两个五星，
保留每次命中后的 (A,B) 联合状态。得到五星件数分布后，组合普通五星
等待分布；只有首个五星使用 ``item_pity`` 条件分布。不会将 UP 周期当作 IID。

.. code-block:: python

   import GGanalysis.games.genshin_impact as GI

   dist = GI.up_5star_character(
       item_num=3, item_pity=20, up_pity=0, cr_counter=2, cr_counter_b=8,
   )
   print(dist.exp, dist.var)
   p = GI.up_5star_character.small_pity_up_rate()
   print(p)  # 默认拟合参数约为 0.5526916771149277

``small_pity_up_rate`` 返回长期小保底 UP 胜率，不计大保底，不是指定当前
计数器下的下一次胜率。若需要含大保底的五星 UP 比例，可自行转换为 1/(2-p)。
指定初态的首件期望不能用长期概率倒数代替。

.. autoclass:: GGanalysis.games.genshin_impact.CapturingRadianceModel
   :members: small_pity_up_rate

常驻五星类别模型
------------------------

``standard_5star_character`` 计算任意五星角色的等待分布；
``standard_5star_weapon`` 计算任意五星武器。二者共用
`原神抽卡全机制总结 <https://www.bilibili.com/opus/506065155991936609>`_
中的类别平稳规则，不是指定某个角色/武器的模型。

先按普通五星保底概率确定是否出五星，再选择角色/武器类别。若此前有 d 抽
未获得该类别，则本次使用等待位置 i=d+1，权重为 30+300*max(i-146,0)。
两类别权重轮盘上限为 10000，较大权重优先，不能在超过上限时仍简单除以权重和。
已有 179 抽未获得某类时，下个五星必为该类。因此达到 179 的类别进度可
精确合并，不是尾部截断；不能将此规则理解为连续两个同类五星后的保底。

``item_pity`` 为此前未获得任意五星的抽数；``character_pity`` 和
``weapon_pity`` 分别为未获得五星角色/武器的抽数，较小者必须等于 item_pity。
未指定的类别进度默认等于 item_pity，采用两类进度同时从零开始累计的初始假设，
不会自动使用稳态。每抽两类进度都增加，只在获得同类别五星时归零。

.. code-block:: python

   dist = GI.standard_5star_character(
       item_num=1, item_pity=20, character_pity=100, weapon_pity=20,
   )
   print(dist.exp, dist.var)
   # 角色/武器互换，同一个机制实现。
   weapon_dist = GI.standard_5star_weapon(
       item_num=1, item_pity=20, character_pity=20, weapon_pity=100,
   )
   multi = GI.standard_5star_character(item_num=2, multi_dist=True)

内部编码两类进度，省去可由较小值确定的五星水位，使用稀疏逐抽转移。
目标类别命中后保留另一类别进度，多件通过状态周期核计算，不能直接对首件
边缘分布求卷积幂。单件只做稀疏递推，不构造稠密周期核；多件才按需构造。
默认五星表下，任意初态首件最多 269 抽，每件周期也覆盖至 269 抽，无尾部补概率。

验证包含独立五星结果枚举、角色/武器对称性、179 抽强制类别边界、
文章等待位置索引，以及多件周期卷积与完整逐抽递推的确定性交叉对照。

.. autoclass:: GGanalysis.games.genshin_impact.StandardGenshin5starModel
   :members: __call__

武器活动祈愿模型
------------------------

**武器活动祈愿获得五星武器的模型**

.. automethod:: GGanalysis.games.genshin_impact.gacha_model.common_5star_weapon

**武器活动祈愿获得UP五星武器的模型**
    
    注意此模型建模的是获得任意一个UP五星武器即满足要求的情况

.. automethod:: GGanalysis.games.genshin_impact.gacha_model.up_5star_weapon

**武器活动祈愿无定轨情况下获得特定UP五星武器的模型**

    注意此模型建模的是2.0前无定轨情况下获得特定UP五星武器的情况

.. automethod:: GGanalysis.games.genshin_impact.gacha_model.classic_up_5star_specific_weapon

**武器活动祈愿5.0版本后定轨情况下获得特定UP五星武器的模型**

.. automethod:: GGanalysis.games.genshin_impact.gacha_model.up_5star_ep_weapon

.. code:: python

    import GGanalysis.games.genshin_impact as GI
    print('武器池已垫 30 抽，有大保底和 1 点命定值时抽到定轨武器的分布')
    dist_w = GI.up_5star_ep_weapon(item_num=1, item_pity=30, up_pity=1, ep_pity=1)
    print('期望为', dist_w.exp, '方差为', dist_w.var, '分布为', dist_w.dist)

定轨模型也支持 ``up_5star_ep_weapon.moments(item_num, item_pity, ep_pity, up_pity)``。
命定值和武器池大保底只影响首把，满命定值优先。

双 UP 武器定轨策略
------------------------------------

同一期内按单抽决策，每次获得五星后更新两把武器的剩余需求。
``up_pity`` 表示下一把五星必为 UP，``ep_pity`` 表示命定值。重设定轨只清除命定值。

.. code-block:: python

   from GGanalysis.games.genshin_impact import optimal_weapon_strategy

   plan = optimal_weapon_strategy(1, 1, course="A", ep_pity=1, up_pity=1)
   assert (plan.action, plan.target) == ("reset", "A")
   print(plan.keep_cost, plan.reset_cost)  # 约 139.78 抽和 123.14 抽
   print(plan.pulls.cdf[150])             # 150 抽内两把都拿到的概率

.. autofunction:: GGanalysis.games.genshin_impact.optimal_weapon_strategy

.. autoclass:: GGanalysis.games.genshin_impact.WeaponPlan()
   :members:

旧活动池的指定常驻五星
------------------------------------

两个入口分别用角色池和武器池的五星表。默认 ``is_last_up=False`` 表示上一金已歪，
下一个五星必为 UP。上一金为 UP 或从小保底起算时填 ``True``。
五星次数截断后，未命中的概率保留在 ``tail_mass``。完整期望和方差由马尔可夫链计算。

.. code-block:: python

   from GGanalysis.games.genshin_impact import classic_standard_5star_weapon_in_up

   mean, var = classic_standard_5star_weapon_in_up.moments(is_last_up=True)

**5.0前从角色活动祈愿中获取位于常驻祈愿的特定五星角色的模型**

.. automethod:: GGanalysis.games.genshin_impact.gacha_model.classic_standard_5star_character_in_up

**5.0前从武器活动祈愿中获取位于常驻祈愿的特定五星武器的模型**

.. automethod:: GGanalysis.games.genshin_impact.gacha_model.classic_standard_5star_weapon_in_up

其它使用示例
------------------------

.. code:: python

    # 联合角色池和武器池
    print('在前述条件下抽3个UP五星角色，1个特定UP武器所需抽数分布')
    dist_c_w = dist_c * dist_w
    print('期望为', dist_c_w.exp, '方差为', dist_c_w.var, '分布为', dist_c_w.dist)

    # 对比玩家运气
    dist_c = GI.up_5star_character(item_num=10)
    dist_w = GI.up_5star_ep_weapon(item_num=3)
    print('在同样抽了10个UP五星角色，3个特定UP五星武器的玩家中，仅花费1000抽的玩家排名前', str(round(100*sum((dist_c * dist_w)[:1001]), 2))+'%')
