import os, re
from pathlib import Path

GOAL_METHODS = [
    "generate_high_level_goals",
    "build_goal_weights",
    "survival_weight",
    "apply_ambition_weights",
    "apply_despair_override",
    "add_role_goals",
    "add_weighted_goal",
    "add_weighted_survival_goals",
    "can_experiment",
    "has_salient_signal_nearby",
    "add_experiment_goal",
    "add_prayer_goal",
    "add_reproduction_goal",
    "population_pressure_priority",
    "best_social_target",
    "add_social_and_explore_goals",
    "add_redstone_goal",
    "add_intrinsic_goals",
    "track_intrinsic_completion",
    "apply_contextual_goal_biases",
]

SUPPORT_METHODS = [
    "goal_step",
    "add_sibling_goals",
    "merge_metadata",
    "step_metadata",
    "route_trace",
    "belief_signal",
    "location_support_modifier",
    "target_support_modifier",
    "support_trace",
    "causal_bias",
    "counterfactual_bias",
    "norm_compliance_bias",
    "concept_modulation",
    "evaluate_support",
    "strongest_signal",
    "best_nearby_social_target",
    "best_goal_support",
    "preferred_survival_replan",
    "should_proactively_replenish_food",
    "should_replenish_before_eating",
    "goal_support_candidates",
]

DECOMPOSERS = [
    "decompose_get_food", "choose_food_route",
    "decompose_rest", "choose_rest_route",
    "decompose_socialize", "choose_social_route",
    "decompose_explore", "choose_explore_route",
    "decompose_accumulate_wealth", "choose_wealth_route",
    "decompose_seek_knowledge", "choose_knowledge_route",
    "decompose_form_family",
    "decompose_experiment", "decompose_pray",
    "decompose_mischief", "decompose_welfare", "decompose_craft", "decompose_build"
]

ALL_EXTRACTED = GOAL_METHODS + SUPPORT_METHODS + DECOMPOSERS

# Fix goal_builder.py
GB = Path('village_sim/cognition/planning/goal_builder.py')
text = GB.read_text(encoding='utf-8')
for method in ALL_EXTRACTED:
    if method not in GOAL_METHODS:
        # If it's called without 'planner.', add it (if it has no leading underscore)
        text = re.sub(r'(?<!planner\.)\b' + method + r'\(planner,', r'planner._' + method + '(', text)
        text = re.sub(r'(?<!planner\.)\b' + method + r'\(planner\)', r'planner._' + method + '()', text)
        # Also handle cases where underscore was removed
        text = re.sub(r'(?<!planner\.)\b' + method + r'\(', r'planner._' + method + '(', text)
        
GB.write_text(text, encoding='utf-8')

# Fix support_engine.py
SE = Path('village_sim/cognition/planning/support_engine.py')
text = SE.read_text(encoding='utf-8')
for method in ALL_EXTRACTED:
    if method not in SUPPORT_METHODS:
        text = re.sub(r'(?<!planner\.)\b' + method + r'\(planner,', r'planner._' + method + '(', text)
        text = re.sub(r'(?<!planner\.)\b' + method + r'\(planner\)', r'planner._' + method + '()', text)
        text = re.sub(r'(?<!planner\.)\b' + method + r'\(', r'planner._' + method + '(', text)
SE.write_text(text, encoding='utf-8')

print('Fixed cross-module calls to use planner._method')
