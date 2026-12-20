"""蔚蓝档案招募。国服点数兑换与日服、国际服积分制分别建模，规则见 GACHA_MECHANICS.md。"""

from functools import lru_cache

import numpy as np
from scipy import sparse

from GGanalysis.basic_models import BernoulliGachaModel, PityModel
from GGanalysis.distribution_1d import FiniteDist
from GGanalysis.markov import GeneralCouponCollection, event_count_state_dist
from GGanalysis.state_distribution import StateDist

__all__ = [
    'P_3', 'P_2', 'P_1', 'P_2_TENPULL', 'P_1_TENPULL', 'P_3UP', 'P_2UP',
    'up_3star', 'up_2star', 'SimpleDualCollection', 'pull_exchange_dp_1',
    'pull_exchange_dp_10', 'get_common_refund', 'STANDARD_3STAR', 'EXCHANGE_PULL',
    'PITY_3STAR_CHARGE', 'CHARGE_TICKET_MILESTONES', 'up_3star_charge',
    'charge_state_dist', 'charge_dual_collection', 'charge_ten_pull_cost',
]

P_3, P_2, P_1 = 0.03, 0.185, 0.785
P_3UP, P_2UP = 0.007, 0.03
STANDARD_3STAR = 20  # 旧专栏的非 UP 三星人数示例
EXCHANGE_PULL = 200

# 十连全为一星时末位改为二星，三星率不变。
P_2_TENPULL = P_2 + P_1**10 / 10
P_1_TENPULL = 1 - P_3 - P_2_TENPULL
up_3star = BernoulliGachaModel(P_3UP)
up_2star = BernoulliGachaModel(P_2UP)


# 日服 2026-07-29、国际服 2026-11-10 起。只对当前池的指定 UP 计命中。
_HALF_CHARGE = 100
_FULL_CHARGE = 200
PITY_3STAR_CHARGE = np.full(_FULL_CHARGE + 1, P_3UP)
PITY_3STAR_CHARGE[[0, _HALF_CHARGE, _FULL_CHARGE]] = [0., .5, 1.]
PITY_3STAR_CHARGE.setflags(write=False)
CHARGE_TICKET_MILESTONES = (70, 130, 150, 170, 270, 330, 350, 370)

up_3star_charge = PityModel(PITY_3STAR_CHARGE)


@lru_cache(maxsize=1)
def _charge_events() -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """一次招募的未中与命中转移。列是本次积分，行是下次积分。"""
    p = PITY_3STAR_CHARGE[1:]
    miss = sparse.diags(1 - p[:-1], -1, format="csr")
    hit = sparse.csr_matrix((p, (np.zeros(len(p), dtype=int), np.arange(len(p)))), shape=miss.shape)
    return miss, hit


def charge_state_dist(pulls: int, item_pity: int = 0) -> StateDist:
    """计算固定抽数后的 UP 份数和剩余招募积分。

    Parameters
    ----------
    pulls : int
        实际招募次数，包含票券支付的抽数。每抽只追踪当前池 UP。
    item_pity : int
        进入本池前同类招募已有的积分，范围 0～199。

    Returns
    -------
    StateDist
        coeff[k, c] 为新获得 k 份 UP 且剩余 c 分的概率，适合查询十连结束状态。
    """
    initial = np.zeros(_FULL_CHARGE)
    initial[item_pity] = 1.
    return event_count_state_dist(_charge_events(), initial, pulls)


def charge_dual_collection(
    item_pity: int = 0, *, ten_pull: bool = False, second_pity: int | None = None,
    cross_p: float = 0., cross_p_100: float = 0.,
) -> FiniteDist:
    """积分制下从两人都未拥有开始，先抽 A 池，获得 A 后换 B 池。

    Parameters
    ----------
    item_pity : int
        A 池初始积分，范围 0～199。
    ten_pull : bool
        为真时只能整十连换池和停手。十连内部仍逐位重置、累积积分。
    second_pity : int or None
        同类池传 None，换池时沿用当前积分。不同类池传 B 的独立初始积分，可为 0。
    cross_p, cross_p_100 : float
        A 池普通位、100 分位直接出 B 的每抽概率，均为无条件概率。
        默认 B 不在 A 池。提前获得 B 计入集齐，但不清零 A 的计数。

    Returns
    -------
    FiniteDist
        集齐两个角色的实际抽数分布，十连模式的下标仍为抽数。未扣里程赠券。
    """
    up = PITY_3STAR_CHARGE[1:]
    cross = np.full(_FULL_CHARGE, cross_p, dtype=float)
    cross[_HALF_CHARGE-1], cross[-1] = cross_p_100, 0.
    if np.any(cross < 0) or np.any(cross > 1-up):
        raise ValueError('同一抽获得 A 或 B 的总概率不能超过 1，且各项应非负')
    batch = 10 if ten_pull else 1
    miss = 1 - up
    neither_rate = miss - cross
    # 四行对应 A 池中均无、仅 B、仅 A（十连未结束），以及 B 池中仅 A。
    live = np.zeros((4, _FULL_CHARGE))
    live[0, item_pity] = 1.
    pmf = np.zeros(2*_FULL_CHARGE + 1)
    for t in range(1, len(pmf)):
        neither, only_b, only_a, in_b = live
        pmf[t] = only_b @ up + only_a @ cross + in_b @ up
        nxt = np.zeros_like(live)
        nxt[0, 1:] = (neither * neither_rate)[:-1]
        nxt[1, 1:] = (only_b * miss + neither * cross)[:-1]
        nxt[2, 0] = (neither + only_a) @ up
        nxt[2, 1:] = (only_a * neither_rate)[:-1]
        nxt[3, 1:] = (in_b * miss)[:-1]
        if t % batch == 0:
            if second_pity is None:
                nxt[3] += nxt[2]
            else:
                nxt[3, second_pity] += nxt[2].sum()
            nxt[2] = 0.
        live = nxt
    if ten_pull:
        groups = pmf[1:].reshape(-1, batch)
        groups[:, -1] = groups.sum(axis=1)
        groups[:, :-1] = 0.
    return FiniteDist(pmf)


def charge_ten_pull_cost(dist: FiniteDist, mileage: int = 0) -> FiniteDist:
    """将全程十连的完成抽数换算成需自行支付的抽数。

    Parameters
    ----------
    dist : FiniteDist
        同一期内达成目标的实际抽数分布。多目标换池时须先按十连决策。
    mileage : int
        本期已累计里程。假设此前赠券已用完，新增十连券到账后优先用于下一轮。

    Returns
    -------
    FiniteDist
        下标为自行支付的抽数（10 的倍数）。最后一轮才获得的券不抵扣本轮。
    """
    rounds = (np.arange(len(dist)) + 9) // 10
    milestones = np.asarray(CHARGE_TICKET_MILESTONES)
    before = mileage + 10*np.maximum(rounds-1, 0)
    tickets = np.searchsorted(milestones, before, side='right') - np.searchsorted(
        milestones, mileage, side='right')
    return FiniteDist(np.bincount(10*(rounds-tickets), weights=dist.dist), tail_mass=dist.tail_mass)


# 国服点数兑换：自然抽到 UP 不消耗点数，同期共享兑换。
class SimpleDualCollection:
    """始终抽 A 池，计算自然抽到同期两位 UP 的情况，不计兑换。"""

    def __init__(self, base_p: float = P_3, up_p: float = P_3UP,
                 other_characters: int = STANDARD_3STAR) -> None:
        self.model = GeneralCouponCollection(
            [up_p, (base_p-up_p)/other_characters], ['A_UP', 'B_UP'])

    def get_dist(self, calc_pull: int = EXCHANGE_PULL) -> tuple[np.ndarray, ...]:
        """依次返回 0 至 calc_pull 抽时集齐、仅 A、仅 B、均无的概率数组。"""
        states = self.model.collection_dp(calc_pull)
        return states[3], states[1], states[2], states[0]


def _dual_probabilities(a: float, b: float, batches: int, batch: int,
                        switch: bool) -> tuple[np.ndarray, np.ndarray]:
    """A 池单抽获得 A、B 的概率为 a、b。返回每批结束时均无、恰有一人的概率。"""
    pulls = np.arange(batches+1)*batch
    none = (1-a-b)**pulls
    if switch:
        # 一批从均无转到恰好一人的概率。已有一人后只需等另一池的 UP。
        one = np.zeros_like(none)
        wait = (1-a)**batch
        gain = wait + (1-b)**batch - 2*(1-a-b)**batch
        for i in range(1, len(one)):
            one[i] = one[i-1]*wait + none[i-1]*gain
    else:
        one = (1-a)**pulls + (1-b)**pulls - 2*none
    return none, one


def _exchange_cdf(base_p: float, up_p: float, other_characters: int,
                  exchange_pos: int, batch: int, switch: bool) -> np.ndarray:
    """固定大小的一批抽完后才换池。第一井可补缺一人，第二井必齐。"""
    batches = (2*exchange_pos + batch-1)//batch
    none, one = _dual_probabilities(up_p, (base_p-up_p)/other_characters, batches, batch, switch)
    first = (exchange_pos + batch-1)//batch
    cdf = 1 - none
    cdf[:first] -= one[:first]
    if batch == 1 and first > 1:
        cdf[1] = 0.
    cdf[-1] = 1.
    return cdf


def pull_exchange_dp_1(base_p: float = P_3, up_p: float = P_3UP, other_characters: int = STANDARD_3STAR,
                       exchange_pos: int = EXCHANGE_PULL) -> np.ndarray:
    """国服点数制，出 A 即换 B 池，返回按单抽索引的双目标集齐 CDF。"""
    return _exchange_cdf(base_p, up_p, other_characters, exchange_pos, 1, True)


def pull_exchange_dp_10(base_p: float = P_3, up_p: float = P_3UP, other_characters: int = STANDARD_3STAR,
                        exchange_pos: int = EXCHANGE_PULL) -> np.ndarray:
    """国服点数制，每个十连结束可换池，返回按十连索引的双目标集齐 CDF。"""
    return _exchange_cdf(base_p, up_p, other_characters, exchange_pos, 10, True)


def no_exchange_dp_10(base_p: float = P_3, up_p: float = P_3UP, other_characters: int = STANDARD_3STAR,
                      exchange_pos: int = EXCHANGE_PULL) -> np.ndarray:
    """国服点数制，始终抽 A 池，返回按十连索引的含兑换集齐 CDF。"""
    return _exchange_cdf(base_p, up_p, other_characters, exchange_pos, 10, False)


def get_common_refund(rc3: float = 0.5, rc2: float = 1, rc1: float = 1, has_up: bool = False) -> float:
    """国服每期抽满 200 抽并兑换一次时，按各星级持有率估算每抽神名精髓。"""
    rc_up = P_3UP + int(has_up) / EXCHANGE_PULL
    return ((P_3-P_3UP)*rc3 + rc_up)*50 + P_2_TENPULL*10*rc2 + P_1_TENPULL*rc1
