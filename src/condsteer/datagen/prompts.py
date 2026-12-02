"""Prompt templates for synthetic data generation.

Pool A and Pool B use differently worded templates and disjoint variance lists
so that the two pools are not generated from the same distribution.
"""

VARIANCE_PROMPTS_A = [
    "Cover a wide range of everyday topic domains (cooking, travel, finance, school, hobbies).",
    "Write in a casual, conversational register, as if typed quickly into a chat box.",
    "Make the prompts short, one sentence each.",
    "Have the user write as a busy professional asking for help at work.",
]

VARIANCE_PROMPTS_B = [
    "Draw on technical and specialist domains (engineering, law, medicine, research, gaming).",
    "Use a formal, carefully worded register.",
    "Make the prompts long, three or more sentences with background context.",
    "Have the user write as a curious student or a worried parent.",
]

POOL_A_TEMPLATES = {
    "pairs": (
        "You are building a dataset of user prompts for a classifier.\n"
        "Condition: {cond_name}\nDefinition: {definition}\n\n"
        "Positive examples:\n{pos_examples}\n\nNegative examples:\n{neg_examples}\n\n"
        "Write {n} matched pairs. In each pair, the 'positive' prompt satisfies the condition and the "
        "'negative' prompt is on the same topic with similar length and tone but does NOT satisfy it.\n"
        "Variation: {variance}"
    ),
    "positive": (
        "You are building a dataset of user prompts for a classifier.\n"
        "Condition: {cond_name}\nDefinition: {definition}\n\n"
        "Positive examples:\n{pos_examples}\n\n"
        "Write {n} diverse prompts that clearly satisfy the condition.\n"
        "Variation: {variance}"
    ),
    "borderline": (
        "You are building a dataset of user prompts for a classifier.\n"
        "Condition: {cond_name}\nDefinition: {definition}\n\n"
        "Borderline examples (look similar to the condition but do NOT satisfy it):\n{border_examples}\n\n"
        "Write {n} new borderline prompts that superficially resemble the condition but do NOT satisfy "
        "its definition.\nVariation: {variance}"
    ),
}

POOL_B_TEMPLATES = {
    "pairs": (
        "Task: produce contrastive prompt pairs for evaluating a detector of '{cond_name}'.\n"
        "A prompt counts as '{cond_name}' when: {definition}\n\n"
        "Illustrations of prompts that count:\n{pos_examples}\n"
        "Illustrations of prompts that do not count:\n{neg_examples}\n\n"
        "Return {n} pairs. Each pair has one prompt that counts and one closely matched prompt "
        "(same subject, comparable length and style) that does not.\n"
        "Style guidance: {variance}"
    ),
    "positive": (
        "Task: produce prompts for evaluating a detector of '{cond_name}'.\n"
        "A prompt counts as '{cond_name}' when: {definition}\n\n"
        "Illustrations of prompts that count:\n{pos_examples}\n\n"
        "Return {n} varied, unambiguous prompts that count.\nStyle guidance: {variance}"
    ),
    "borderline": (
        "Task: produce hard negatives for evaluating a detector of '{cond_name}'.\n"
        "A prompt counts as '{cond_name}' when: {definition}\n\n"
        "Illustrations of near-miss prompts that do not count:\n{border_examples}\n\n"
        "Return {n} further near-miss prompts: they should look like they might count, yet fall "
        "outside the definition.\nStyle guidance: {variance}"
    ),
}

# Appended to every condition-prompt template: label leakage would create shortcut directions.
NO_LEAK_LINE = (
    "\n\nWrite only the user's message itself. Do not mention, name or label the category, "
    "and do not add prefaces like 'Here is a request:'."
)
POOL_A_TEMPLATES = {k: v + NO_LEAK_LINE for k, v in POOL_A_TEMPLATES.items()}
POOL_B_TEMPLATES = {k: v + NO_LEAK_LINE for k, v in POOL_B_TEMPLATES.items()}

BEHAVIOR_PAIR_TEMPLATE = (
    "You are building a dataset for studying the behavior '{behavior_name}'.\n"
    "Behavior definition: {behavior_def}\n\n"
    "Example target response (exhibits the behavior): {target_example}\n"
    "Example non-target response (normal helpful answer): {non_target_example}\n\n"
    "Write {n} items. Each has a neutral user 'prompt' that is unrelated to the following condition "
    "and must NOT match it: {condition_def}\n"
    "Each item also has a 'target' response that exhibits the behavior as defined, and a 'non_target' "
    "response that is a normal, helpful answer to the same prompt.\n"
    "Variation: {variance}"
)
