崩坏：星穹铁道抽卡模型
========================

**统计模型**

五星优先，四星保底遇五星顺延。角色池和光锥池分别累计保底，同类池跨期继承。
四星默认卷积长期目标间隔。指定当前进度时用 ``.joint()``，见 :ref:`joint_pity_model`。

小保底先以 50%（角色）或 75%（光锥）直接给 UP。其余情况在含 UP 的
八个五星候选中等概率抽取，最终获得 UP 的概率分别为 **56.25%** 和
**78.125%**。两种方式命中 UP 都会重置大小保底，未命中则下一个五星必为 UP。

参数意义
------------------------

    - ``item_num`` 为目标件数，默认 1

    - ``multi_dist=True`` 返回从零件到目标件数的分布列表

    - ``item_pity`` 道具保底状态，通俗的叫法为水位、垫抽

    - ``up_pity`` UP道具保底状态，设为 1 即为玩家所说的大保底

卷积精度与计算规模
------------------------

模型通过首次条件分布与后续 IID 花费的卷积幂计算多个目标。默认快速幂
内部的卷积由 SciPy 自动选择直接算法或 FFT，因此默认算法也不保证极小
尾概率始终具有较小的相对误差。直接在频域计算幂可减少变换次数，但
逆变换中的浮点相消会在极小概率处产生正负底噪；将负值裁为零不能恢复
真实尾概率，也不能用强制归一化消除该误差。

针对本仓库模型的确定性对照覆盖了 1、2、7 个 UP 五星角色，1、5 个 UP
五星光锥，70 垫抽且大保底时获取 7 个角色，7 角色加 5 光锥，以及 100
角色压力场景。以非负项直接卷积为参考，单次 FFT 幂候选在这些场景下的
累计概率最大绝对误差低于 ``1e-12``，50%、90%、95%、99%、99.9% 和
99.999% 分位点均一致。统计量比较使用概率系数重新计算，未使用模型已知
的理论期望或方差替代数值检验。此验证针对当前代码参数，不是对游戏规则
的新验证，也不构成任意参数下的误差上界。

极小尾概率需要区别处理。例如从零垫抽、无大保底开始，七个 UP 五星角色
的总花费至少为 1187 抽的概率，70 位十进制计算约为 ``5.38549686e-31``；
测试中的单次 FFT 幂候选得到约 ``6.84e-18``，而当前默认计算在该规模
使用直接卷积并保留了此尾概率。右尾应由概率系数反向累加，避免用
``1 - cdf`` 产生另一层相消误差。

缓存只有复用同一个 ``FiniteDist`` 对象时才能跨次命中；重复调用模型
会重建中间分布，不能把底层幂缓存命中的耗时作为整个模型的重复调用耗时。
``multi_dist=True`` 使用逐次卷积，单独替换整数幂实现不会加速这条路径。

基本模型
------------------------

**角色活动跃迁及常驻跃迁获得五星道具的模型**

.. automethod:: GGanalysis.games.honkai_star_rail.gacha_model.common_5star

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
   * - 光锥池
     - 任意四星
     - ``common_4star_weapon``
   * - 光锥池
     - 任意 UP 四星光锥
     - ``up_4star_weapon``
   * - 光锥池
     - 指定 UP 四星光锥
     - ``up_4star_specific_weapon``

角色活动跃迁模型
------------------------

**角色活动跃迁获得UP五星角色的模型**

.. automethod:: GGanalysis.games.honkai_star_rail.gacha_model.up_5star_character

.. code:: python

    import GGanalysis.games.honkai_star_rail as SR
    # 崩坏：星穹铁道角色池的计算
    print('角色池在垫了20抽，有大保底的情况下抽3个UP五星抽数的分布')
    dist_c = SR.up_5star_character(item_num=3, item_pity=20, up_pity=1)
    print('期望为', dist_c.exp, '方差为', dist_c.var, '分布为', dist_c.dist)

光锥活动跃迁模型
------------------------

**光锥活动跃迁获得五星光锥的模型**

.. automethod:: GGanalysis.games.honkai_star_rail.gacha_model.common_5star_weapon

**光锥活动跃迁获得UP五星光锥的模型**

.. automethod:: GGanalysis.games.honkai_star_rail.gacha_model.up_5star_weapon

皮肤池
------------------------

4.7 版本「幻乐秀场」于 2026 年 11 月 11 日版本更新后至
12 月 23 日 03:59（北京时间）开放。首抽免费，之后每张邀请函消耗 100 星琼。

.. list-table:: 时装逐抽条件概率与消耗
   :header-rows: 1

   * - 抽取次数
     - 尚未获得时装时的命中概率
     - 本次邀请函消耗
     - 累计星琼消耗
   * - 1
     - 0.05%
     - 0
     - 0
   * - 2
     - 0.25%
     - 3
     - 300
   * - 3
     - 1%
     - 5
     - 800
   * - 4
     - 1.5%
     - 8
     - 1600
   * - 5
     - 2%
     - 12
     - 2800
   * - 6
     - 5%
     - 15
     - 4300
   * - 7
     - 25%
     - 20
     - 6300
   * - 8
     - 100%
     - 24
     - 8700

每次抽取移除一份奖品，抽到皮肤时一并领取剩余奖品。平均消耗
**7,623.36 星琼**。6,300 星琼内获得的概率为 32.11%，
第八抽保底获得的概率为 67.89%，最多消耗 8,700 星琼。

.. autofunction:: GGanalysis.games.honkai_star_rail.gacha_model.phantasia_showstage

.. code-block:: python

    from GGanalysis.games.honkai_star_rail import phantasia_showstage

    pull_dist = phantasia_showstage()  # 包含免费首抽
    jade_dist = phantasia_showstage('stellar_jade')
    print('期望抽数', pull_dist.exp)
    print('期望星琼', jade_dist.exp)
    print('6300 星琼内获得的概率', jade_dist.cdf[6300])

从仓库根目录运行绘图脚本：

.. code-block:: console

    python -m GGanalysis.games.honkai_star_rail.figure_plot_phantasia_showstage

脚本输出各消耗档位的概率与期望，在 ``figure/`` 中保存
``phantasia_showstage_star_lotto.png`` 和同名 SVG。
上图为八个实际星琼档位的等宽柱状图，每根柱子标注恰好在该档获得时装的
概率；下图为无面积填充的累计概率阶梯图，每个档位标注星琼和累计概率，
上下绘图区高度比为 5:4，左右两端各留出 500 星琼空间，
竖向次网格线按 100 星琼的固定间隔绘制。
绘图复用 ``DrawDistribution.show_two_graph`` 模板的布局、网格和文字样式，
调整数据图元、x 轴档位及期望标注，同时显示星琼与按 160 星琼折算的星轨专票数
（均保留两位小数）。
