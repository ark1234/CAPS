"""
Math grader: extracts the boxed answer from an LLM response and checks
equivalence against the ground-truth answer (or list of accepted answers).

Used at inference time only — there is no RL training in this repository.
"""

from math_verify import parse, verify
from graders.math_utils.utils import extract_answer

THOUGHT_DELIMITER_END = "</think>"


def is_equiv(str1, str2):
    """Check if two math answers are equivalent using math_verify."""
    if '$' not in str1:
        str1 = '$' + str1 + '$'
    if '$' not in str2:
        str2 = '$' + str2 + '$'

    gold = parse(str2)
    pred = parse(str1)
    return verify(gold, pred)


def grade_math(data_source: str, llm_solution: str,
               ground_truth, extra_info=None, **kwargs) -> bool:
    """
    Args:
        data_source:    Dataset name (e.g. "aime_2025", "hmmt_feb_2025").
        llm_solution:   The model's full response text.
        ground_truth:   A single answer string/number or a list of accepted answers.

    Returns:
        True iff the model's extracted answer matches any accepted ground truth.
    """
    if not llm_solution:
        return False

    if THOUGHT_DELIMITER_END in llm_solution:
        model_solution = llm_solution.split(THOUGHT_DELIMITER_END)[1]
    else:
        model_solution = llm_solution

    model_answer = extract_answer(model_solution)
    if model_answer is None:
        return False

    if ground_truth is None:
        return False

    if isinstance(ground_truth, (str, float, int)):
        ground_truths = [ground_truth]
    else:
        ground_truths = list(ground_truth)

    processed = []
    for truth in ground_truths:
        truth = str(truth)
        if "\\boxed" in truth:
            t = extract_answer(truth)
            if t is not None:
                processed.append(t)
        else:
            processed.append(truth)

    if not processed:
        return False

    for truth in processed:
        if is_equiv(model_answer, truth):
            return True
    return False

