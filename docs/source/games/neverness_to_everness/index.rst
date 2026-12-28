异环
========================

**理论模型**

本模型使用仓库中保存的测试服棋盘规则与数据，不代表自动同步的最新游戏规则。
模型标识符统一使用 ``weapon`` 表示武器、``5star`` 表示游戏中的 S 级；
常量使用大写 ``WEAPON`` / ``5STAR``，综合概率返回键使用 ``5star``。
A/B 稀有度及棋盘格子编码保持原样。

规则定义见 ``gacha_data.py``，位置移动规则位于 ``gacha_kernel.py``。

角色棋盘模型
--------------------------------------

完整状态为 ``(连续未获得 S 的抽数, 棋盘位置)``，边界状态只保留位置。
获得 S 后保底计数归零、棋盘位置继承，因此相邻命中周期一般不独立同分布。
当前参数为 73 个位置、90 抽硬保底；连续未命中 70 抽后切换变格棋盘。
硬保底抽原地获得 S，不掷骰、不再次领取落点奖励。花费单位为一次主抽取，
不在花费中扣除格子奖励的骰子或兑换资源；附加事件的掷骰也不计作主抽取。

.. code-block:: python

   from GGanalysis.games.neverness_to_everness import up_5star_character

   first = up_5star_character(item_num=1, start_pos=0, item_pity=0)
   second = up_5star_character(item_num=2, start_pos=16, item_pity=25)
   mean, variance = up_5star_character.moments(2, start_pos=16, item_pity=25)
   assert abs(second.exp-mean) < 1e-10
   kernel = up_5star_character.kernel
   kernel.validate(atol=1e-11)
   assert kernel.coeff.shape == (91, 73, 73)

   # 固定抽数下的 S 数量：首件条件分布加位置继承周期，不使用 IID 卷积。
   counts = up_5star_character.item_num_dist(100, start_pos=16, item_pity=25)
   # 多件花费默认顺序应用；快速幂须显式选择。
   third = up_5star_character(3, strategy="power", method="fft")

数量查询的 multi_dist 遍历投入抽数，多件花费查询的 multi_dist 遍历目标件数。
两个查询都保留位置依赖；只有输出时才汇总边界状态。


变格棋盘数据修正（2026-11-06）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

两类棋盘的主环 2、14、26、38、50 号学徒箱在变格后升级为勇者箱，
对应 S 概率从 0.2% 变为 3%，并按勇者箱规则附赠 2 枚失纬棋子。
此前两张变格表遗漏了这五格；仅修改 H→G 不足以重现变格地图。
依据为 `棋盘前后对照图 <https://www.ntestation.com/斯卡布罗集市>`_；
该图展示限定池，常驻同布局依据共通规则与两池相同的公示阶段概率推定。
画面右侧为 55—63，左侧为 64—72；55 号格原本就是直接 S 格。

当前完整位置与保底过程的长期第71—89抽阶段率为19.59053672%，
含第90抽硬保底的第71—90抽阶段率为19.83856646%，不可混用。
长期综合出率为1.87769101%，每S平均53.25689863抽；它仍不精确等于
历史公示1.8700%，因此不能宣称所有公示数值均已复现。

构建与复用
--------------------------------------

``gacha_kernel.py`` 定义游戏移动规则并生成一次掷骰的位置转移矩阵。
命中概率取决于落点，因此对该矩阵按行乘以概率，得到普通、变格阶段各自的命中与
未命中矩阵。硬保底层单独使用单位命中矩阵和零未命中矩阵。

随后调用 :meth:`GGanalysis.markov.hit_process.HitProcess.from_layers`，显式指定两个状态空间和
重置到第零层的 ``embed``。完整编号偏移、概率守恒检查、分层传播以及周期核生成
均由公共 Markov 工具负责。周期核只记录 73 个边界状态，不构造 6570 状态的稠密核。

``build_nte_analysis`` 是唯一的配置分析入口。同一组概率图及切换阈值共享一个
``HitProcessAnalysis(process, max_steps)``，不绑定初始位置或垫抽。
``build_cycle_kernel``、``build_nte_transition`` 与模型、稳态统计使用同一份内部缓存，
公开矩阵及核均返回独立副本，不再保证多次调用返回同一个对象。
棋盘移动规则集中在矩阵构建函数中，通过 ``ProbabilityMatrixBuilder.add_rule``
自动遍历状态和合并边，不再单独缓存逐位置的掷骰结果。

格子奖励标签、沉眠地追逐事件属于游戏规则，继续留在 ``stationary_statistic.py``。
该模块声明 ``StateRewards`` 的事件权重，由公共 ``expectation`` 计算每抽事件率；
``group_mass`` 按基础格子类型汇总，游戏显式除以实际掷骰率得到条件概率。
``C`` 与普通奖励重叠，单独保留；沉眠地统计复用已计算的 ``C`` 触发率。
模拟器保留独立的逐抽实现，便于交叉验证，不改成采样解析转移矩阵。

本次重构以旧实现保存的 16 组矩阵、周期核、不同垫抽首件分布、三件分布及稳态数组
做确定性比较，周期核系数逐项一致；另检查随机重置的局部层组装与逐边构建一致。
这些验证脚本保存在被忽略的 ``test/`` 目录。

作为新模型模板
--------------------------------------

构造层级和职责如下，箭头表示构建或使用关系::

   游戏数据与移动规则（gacha_data.py / gacha_kernel.py）
       │
       ├─ StateSpace：完整状态、边界状态及编码
       └─ ProbabilityMatrixBuilder：规则遍历、边累加、移动矩阵
               │ 游戏声明每层命中/未命中矩阵与 embed
               ▼
       HitProcess.from_layers：组装、验证、逐抽与首次命中递推
               │
               ▼
       HitProcessAnalysis：共享周期核和稳态，不绑定初态
               ├─ 初态参数 → first_state_dist / nth_state_dist / iter_state_dists
               │               └─ StateDist / StateKernel → FiniteDist
               └─ steady_full_state
                       │
   游戏声明事件权重 ── StateRewards.expectation：事件率、奖励期望
                       │
                       └─ group_mass：分类汇总
                               └─ NTEStationaryAnalysis：游戏名称、条件统计、追逐规则

``NTEMonopolyModel`` 是用户调用入口，负责解释位置、垫抽和目标数量等游戏参数，
多件递推交给 ``HitProcessAnalysis``，再将联合分布转换为 ``FiniteDist``。
公共文件职责：``builder.py`` 负责构建；``transition.py`` 负责转移与配套验证；
``hit_process.py`` 负责命中过程及分析；``stationary.py`` 求平稳分布，``rewards.py`` 计算奖励期望和分类汇总。
不为奖励统计另建模块。

.. code-block:: python

   import numpy as np
   from GGanalysis.games.neverness_to_everness import (
       build_nte_analysis, character_stationary,
       CHARACTER_POOL_NORMAL_MAP_5, CHARACTER_POOL_PITY_MAP_5, PITY_START,
   )

   analysis = build_nte_analysis(
       CHARACTER_POOL_NORMAL_MAP_5, CHARACTER_POOL_PITY_MAP_5, PITY_START,
   )
   positions = analysis.process.boundary_space
   # 改初态只改变方法参数，周期核和长期统计继续共享。
   a = analysis.first_state_dist(positions.delta([0]), initial_layer=0)
   b = analysis.nth_state_dist(2, positions.delta([16]), initial_layer=25)
   assert abs(a.total_mass() - 1) < 1e-11
   assert abs(b.total_mass() - 1) < 1e-11
   rates = character_stationary.event_rewards.expectation(analysis.steady_full_state)
   assert np.isclose(rates["C"], character_stationary.nacupeda_statistics.trigger_probability_per_pull)

新游戏只需替换规则数据、状态空间、命中判定与重置、事件权重。不要复制周期卷积、
稳态求解或通用分类求和；也不要让公共模块理解棋盘格字符串。

长期统计
--------------------------------------

``model.stationary`` 提供命中后位置分布、逐抽位置和保底分布、格子进入率及沉眠地统计。
长期 S 概率由公共分析的稳态周期期望倒数给出。零垫抽的首件分布与稳态周期分布不同，
不可互换；格子进入率还需排除不掷骰的硬保底抽。

角色棋盘的集点赠礼
--------------------------------------

按集点赠礼规则，每累计 10 次主抽额外赠送一件 A 级道具，20% 为 A 角色、
80% 为 A 弧盘。该赠礼不替换落格奖励，自然获得 A 或 S 不重置赠礼进度；
原地 S 硬保底也计入主抽次数。限定棋盘之间共享赠礼计数。
因此角色棋盘没有用于该赠礼的“连续未出 A”计数，不采用武器池的 A 保底转移。

.. code-block:: python

   from GGanalysis.games.neverness_to_everness import character_stationary

   rates = character_stationary.a_grade_stationary_rates
   # 接下来抽 21 次，已有 9 点赠礼进度：固定获得三次额外赠礼。
   gift = character_stationary.point_gift_dist(pull=21, gift_pity=9)
   assert abs(gift["A_character"].exp - 0.6) < 1e-12
   assert abs(gift["A_weapon"].exp - 2.4) < 1e-12

``point_gift_dist`` 只含额外赠礼，返回两类数量的边缘分布；二者之和是固定赠礼总数，
不能按独立分布卷积。单次赠礼类型按独立的 20%/80% 抽样建模。
``a_grade_stationary_rates`` 将 A/W 落格率分别加上 0.02/0.08，得到每主抽的
A 角色/A 弧盘期望数量。当前保存的棋盘计算结果约为 11.6749446731%、
11.3156000590%，合计 22.9905447322%。这是含额外奖励的等效产率，
同抽允许获得两件 A，不是“至少得到一个 A”的事件概率。
原 ``tile_entry_probabilities`` 仍只记录棋盘落格事件。

公示文案为 11.6700%/11.3100%，合计 22.9800%；当前模型不通过修改移动概率
或强制归一化拟合该数值。规则来源为用户提供的集点赠礼条款，公开资料可参考
`卡池规则转载 <https://kater.me/c/7v9wd2rmnj?bid=73>`_；
`官方限定棋盘公告 <https://steamcommunity.com/app/4508340/allnews/?l=schinese>`_
亦明确限定棋盘共享集点赠礼计数。

装扮首次获得与长期重访
--------------------------------------

本仓库位置编号以起点 0 为基准；普通和变格限定棋盘上的风向标 ``HD3`` 均在
位置 3，涂装 ``HD2`` 在位置 56，时装 ``HD1`` 在位置 65。
分别在同名棋盘累计 50/120/200 次主抽可领取一次装扮礼遇，不因提前落格获得而
重置累计进度，也不作为每次获得后反复重置的保底。同名棋盘累计进度继承；
两类首获查询均假设尚未拥有目标装扮、装扮累计从零开始，并在到点时立即领取。
零初态取位置 0、S 进度 0；平稳起态取长期刚出 S 后的位置稳态、S 进度 0。
后者不是随机主抽时点的位置与 S 进度联合稳态。
重复时装/涂装/滑翔翼分别兑换 16/16/4 失纬棋子，不改变棋盘运动。

设 P 为完整角色过程转移，J 为实际进入目标装扮格的转移，K=P-J。
J 必须排除原地 S 硬保底；停留在目标格并不等于再次领取格子奖励。
正式实现位于 ``cosmetic_model.py``，以 ``NTECosmeticModel`` 组合已有角色转移、
``first_hitting_time`` 和 ``FiniteDist``，不新增公共 Markov 算法。
将 J 汇入额外吸收态，只计算剩余领取期限 C 之前的首达概率；最后仍未获得的
路径全部在 C 领取，得到 min(自然首达时间, C) 的完整分布，tail_mass 为零。
这不是无限尾部分布的截断，不归一化、不递推至 2000 抽。
计算过程保留 S 进度、位置及出 S 后的位置继承。

.. code-block:: python

   from GGanalysis.games.neverness_to_everness import up_5star_character

   wing = up_5star_character.cosmetics["wing"]  # 另有 paint/outfit
   initial = wing()                           # 位置0、S进度0、装扮累计0
   stationary = wing.stationary_start_dist()  # 长期刚出S后的位置稳态，S/装扮进度0
   conditional = wing(start_pos=16, item_pity=25, cosmetic_pity=10)
   print(initial.exp, stationary.exp)         # 两种有限首获分布的期望
   print(wing.stationary_probability)         # 长期每主抽实际落格概率
   print(wing.revisit_expectation)            # 直接取上述概率的倒数
   # 如需表达某一起态的首获“等效综合率”，可取期望倒数，不能当作长期落格率。
   print(1 / stationary.exp)

.. list-table:: 从零初态出发的期望与长期实际落格重访（主抽）
   :header-rows: 1

   * - 装扮
     - 位置
     - 含累计领取首获均值
     - 平稳位置起态含领取首获均值
     - 长期落格重访均值
   * - 滑翔翼
     - 3
     - 29.1775698399
     - 32.6063786601
     - 58.4396568852
   * - 车辆涂装
     - 56
     - 97.4666386588
     - 96.8561827960
     - 301.2871610332
   * - 角色时装
     - 65
     - 147.4996607732
     - 145.3324467394
     - 301.2871610332

长期均值直接取目标实际进入率的倒数；一次性的累计领取不贡献无限长期产率。
模型只提供长期落格概率与平均重访，不生成无保底的重访分布。
两类首获分布均与独立的按 S 进度层递推核验，概率完整；另检查领取期限、
已达领取次数、原地 S 硬保底不领格子奖励但照常累计领取进度等边界。

公示“首次综合概率”不能直接作为独立伯努利概率使用，其起态口径未由这些条款
唯一确定。上表明确区分两种起态，不强制使其期望倒数等于公示综合概率。
验证脚本及首获分布 CSV 保留在被忽略的 ``test/``。

弧盘研募：UP S 与综合概率
--------------------------------------

弧盘研募按逐件判定，参数随模型版本更新。每件基础 S 概率 3%，
其中 UP 占 25%，基础 A 概率 7%；60 件保 S、80 件保 UP、10 件保 A。
优先级为 UP 保底、S 保底、A 保底。A级保底不挤占 S，剩余概率全部给 A。

计算指定 UP S 的花费时，自然抽取递推到 UP 保底前一件，未命中的概率计入保底当件。
UP 同时清 S/UP 计数，非 UP S 只清 S。所有 S 均不清 A 计数；实际 A 才清 A，
未出 A 的计数在 9 饱和，遇到 S 优先时继续等待 A。计数跨期继承。
综合概率使用抽取前状态 ``(连续未出 S 件数, 连续未出 UP 件数, 连续未出 A 件数)``，
从零状态枚举 29555 个可达状态，构造稀疏转移，再通过公共稳态求解和
``StateRewards`` 加权计算长期每件率，不使用模拟。

.. code-block:: python

   from GGanalysis.games.neverness_to_everness import (
       up_5star_weapon, common_4star_weapon, weapon_stationary_rates,
   )

   first = up_5star_weapon()
   five = up_5star_weapon(item_num=5)
   conditional = up_5star_weapon(item_pity=20, up_pity=70)
   a = common_4star_weapon.joint(3, high_pity=(20, 70), item_pity=5)
   rates = weapon_stationary_rates()
   # S 包含 UP；互斥品质为 S/A/B，不能再加一次 UP。
   assert abs(rates["5star"] + rates["A"] + rates["B"] - 1) < 1e-11
   assert abs(rates["UP"] - 1 / first.exp) < 1e-11

``common_4star_weapon`` 按件计算 A 级弧盘，默认卷积长期相邻间隔。
``.joint()`` 用 ``high_pity=(S 进度, UP 进度)`` 和 ``item_pity`` 的 A 级进度精算，
见 :ref:`joint_pity_model`。两项高星进度相同时可传一个整数。

长期 S、UP、A、B 综合概率分别约为 4.1981424982%、1.6830092953%、
13.4752295660%、82.3266279358%。这些是每件长期率，不是指定预算的获得概率。
该实现与参考逐件规则在所有可达状态逐项核对，并检查概率守恒、稳态残差和
UP 更新周期率；1—5 把 UP 的花费分布另用独立数量递推核验。

``up_5star_weapon`` 只返回 UP S 的累计逐件花费分布。UP 后 S/UP 计数归零，
A 计数虽然继承，但不影响下次 S/UP 的概率，因此后续 UP 周期可以 IID 卷积。
零状态首 UP 均值约为 59.4173783123 件。不再提供 ``first_5star_weapon``
普通 S 等待分布入口；任意 S 目前只计算长期综合概率。

十连支付成本
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

若只能以十连支付，取得第 k 把 UP 的总件数为 T，则钥匙花费为
``10 * ceil(T / 10)``。应先计算累计件数的分布，再整体取整；
不能将每把的等待分别取整后相加，否则会丢失同一十连里的多把 UP。
这是相同逐件过程的支付观察，不改变包内保底规则。

.. code-block:: python

   import numpy as np
   from GGanalysis.distribution_1d import FiniteDist

   total = up_5star_weapon(item_num=5)
   # 下标为支付的十连包数，乘 10 后为钥匙数。
   package_index = (np.arange(len(total.dist)) + 9) // 10
   paid_packages = FiniteDist(np.bincount(package_index, weights=total.dist))
   expected_keys = 10 * paid_packages.exp

零状态首 UP 的十连支付平均成本约为 61.5283479968 钥匙。

API
--------------------------------------

活动盲盒模型
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``NTEBlindBoxModel`` 在 ``blind_box_model.py`` 中实现加权不放回抽取，
并通过 ``gacha_model.py`` 与游戏包导出。输入每类奖品权重、份数和逐抽价格，
每次以「剩余份数 × 权重 / 剩余总权重」抽取并移除一份，直到获得指定目标。
同权重、同规则的非目标奖品可以合并数量以减少状态数；每份奖品包中包含
多少材料不等于该奖品在池内可被抽取多少次。

一维权重适用于全程固定权重，二维权重可描述逐抽变化或某些抽次零权重。
模型不自行假设「前五抽不能获得车辆」，是否存在限制必须由输入数据明确。
活动最大抽数等于初始奖品总份数；获得目标不自动领取其他剩余奖品。
计算使用有限状态递推，无模拟、无概率截断、无强制归一化。

中途继续抽取需要输入完整 ``remaining``，不能只传已抽次数。
模型由剩余份数推导已抽次数，继续使用该进度下的价格和权重；花费只统计
从当前状态开始的新增投入。当前不校验所给剩余奖池是否能由历史权重实际到达。

**版本配置：** ``BLIND_BOX_CONFIGS`` 保存各期奖品分类、数量及前五抽/第六抽起
权重，``BLIND_BOX_COSTS`` 保存逐抽价格；``blind_boxes["1.1"]`` 至
``blind_boxes["1.4"]`` 使用同一计算模型。1.1、1.3、1.4 价格相同，1.2 价格更低；
奖池并非前三者完全相同：1.1 与 1.2 主载具抽次分布相同，1.3 多一项权重 5 的
奖品并减少一份权重 99 的奖品，1.4 的两辆车在前五抽都为零权重。
1.3 三套时装依次为灿阳逐浪（权重 3）、夏日澄空和海盐金平糖（均为权重 5）。
其概率显示表的「其他」含一份权重 10 的手写信及九份权重 99 的奖励；
模型将手写信单列，配置中的「其他」仅指后九份，二者统计口径不同。

来源为 2026-10-31 更新的《异环盲盒官方公告收集.md》：价格取用户提供的
`视频价格表 <https://www.bilibili.com/video/BV1Nwaw6aEPP>`_，
数量和权重取 `NTE攻略Lab <https://game.technophere.com/nte/mystery-box/>`_
整理的 DT_GashaponLotteryGlobal；属于第三方整理，不标作四期完整官方公示。
1.4 国服规则截图支持剩余数量乘权重的公式及 1:3:5 示例；尚未逐项核验各服参数。
更新资料补充了
`玩家提取快照（提交标为 1.4.13 CN） <https://github.com/Waifus-Grace/NTE_Assets/blob/1816e237ffe9edf687dd6942d028e89cce121381/DataTable/GashaponLottery/DT_GashaponLotteryGlobal.json>`_
中的四期概率显示表和历史快照对照；1.4 两辆车的全部 15 抽显示值另有玩家实机截图佐证。
标为 CN 与 Global 的 1.3 快照字段一致，但属于同一提取者的资料，不能替代各服独立验证。
``BLIND_BOX_918_PUBLISHED_PERCENT`` 原样保存官方显示百分数，存在舍入误差；
其结构符合各抽次的无条件分布，不能作为本模型输入的奖品权重，也不能作为
``p2dist`` 的逐抽条件概率。原始图见
`官方概率图 <https://ntevmg.perfectworld.com/webops/nte/cn.png>`_。

按当前配置从完整奖池抽到主载具即停止，解析结果如下；两种货币支付方式分别计算：

.. list-table:: 主载具获得期望
   :header-rows: 1

   * - 期次 / 目标
     - 活动抽取次数
     - 环石
     - 万方斯
   * - 1.1 / Porsche 918 Spyder
     - 14.37
     - 11724.16
     - 1761.25
   * - 1.2 / Draco
     - 14.37
     - 5419.43
     - 1057.20
   * - 1.3 / Tide
     - 14.22
     - 11454.01
     - 1715.23
   * - 1.4 / Taycan Turbo GT
     - 14.37
     - 11715.38
     - 1759.67

目标索引对应配置中的 ``prizes``，0 为主载具；1.4 的索引 1 是 911，期望
9621.04 环石或 1384.46 万方斯。1.4 返场的 918 使用 1.1 模型，并通过
``remaining`` 继承此前奖池进度，不与骏影疾驰共用抽取记录。

.. code-block:: python

   from GGanalysis.games.neverness_to_everness import blind_boxes

   model = blind_boxes["1.2"]
   dist = model(target=0, unit="annulith")
   means = model.expectations(target=0)
   print(f"期望 {means['annulith']:.2f} 环石；全用方斯时 {means['fons_10k']:.2f} 万方斯")
   # 5419.43 环石，或 1057.20 万方斯；两种支付结果不能相加。

``expectations`` 直接按累计价格加权，适合大金额单位；若需要完整分布，
建议方斯按万为索引单位，以免分配千万长度的数组。不同货币支付结果分别表示
全程使用该货币，不扣除奖品中的资源返还，也不按商城礼包价格换算。
本地验证包括独立有理数路径枚举、等权重多份目标、逐抽权重、继承剩余奖池后
的价格档位、概率质量与输入检查；1.1 五个单独奖品逐抽分布及「其他」当次
概率在官方表显示精度内一致。1.2 官方图与 1.1 数值相同，见
`1.2 官方公告 <https://nte.perfectworld.com/en/article/news/gameevent/20260708/263085.html>`_。
新增表格复核覆盖四期各五个单列奖项，共 300 个概率值；与模型结果的差异均小于
0.005 个百分点。权重与提取表可能同源，此项是内部一致性检查。
「其他」栏单独核验：1.4 第 11 抽模型为约 45.54535%，显示为 45.6%，
偏差约 0.05465 个百分点，略超一位小数的通常舍入界限；原因未明，保留原始
显示值与计算值的差异，不调整权重或强制归一化来拟合显示表。

从仓库根目录运行以下命令，在 ``figure/`` 中生成各期主载具的 PNG 和 SVG。

.. code-block:: bash

   python -m GGanalysis.games.neverness_to_everness.figure_plot

``plot_blind_box(version="1.1", target=0)`` 返回指定奖品的花费双图。
上图显示各档首次获得奖品的概率，下图显示累计概率。横轴为累计消耗的环石。

.. autoclass:: GGanalysis.games.neverness_to_everness.blind_box_model.NTEBlindBoxModel
   :members: __call__, expectations

棋盘与弧盘接口
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: GGanalysis.games.neverness_to_everness.gacha_kernel.build_cycle_kernel

.. autofunction:: GGanalysis.games.neverness_to_everness.gacha_kernel.build_nte_analysis

.. autoclass:: GGanalysis.games.neverness_to_everness.gacha_model.NTEMonopolyModel
   :members: __call__, moments, stationary_probability, cosmetics

.. autoclass:: GGanalysis.games.neverness_to_everness.cosmetic_model.NTECosmeticModel
   :members: __call__, stationary_start_dist, stationary_probability, revisit_expectation

.. autoclass:: GGanalysis.games.neverness_to_everness.stationary_statistic.NTEStationaryAnalysis
   :members:

.. autoclass:: GGanalysis.games.neverness_to_everness.gacha_model.NTEWeaponUPModel
   :members: __call__, moments

.. autofunction:: GGanalysis.games.neverness_to_everness.stationary_statistic.weapon_stationary_rates
