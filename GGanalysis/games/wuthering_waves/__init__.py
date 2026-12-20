"""鸣潮角色与武器唤取、余波珊瑚兑换策略。"""

from .gacha_model import (
    __all__ as _model_all, PITY_4STAR, PITY_5STAR, common_4star, common_5star,
    up_4star_character, up_4star_specific_character, up_4star_specific_weapon,
    up_4star_weapon, up_5star_character, up_5star_weapon,
)
from .strategy import CoralPlan, optimal_coral_strategy

__all__ = [*_model_all, "CoralPlan", "optimal_coral_strategy"]
