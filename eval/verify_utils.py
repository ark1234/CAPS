import re
import json
import random
import numpy as np
from termcolor import colored
from graders.math_utils.utils import extract_answer, grade_answer_mathd, grade_answer_sympy
from graders.math_grader import THOUGHT_DELIMITER_END


def create_pairwise_prompt(problem: str, code_A: str, code_B: str) -> str:
    """
    Build the pairwise-judging prompt requesting tagged ratings similar to aggregator style.
    """
    return (
        "You are an expert code reviewer. Compare two solutions to a programming problem and rate their correctness.\n\n"
        "**Evaluation Guidelines:**\n"
        "- Analyze the problem's requirements and constraints.\n"
        "- Mentally trace each solution with test cases (including edge cases) to verify correctness.\n"
        "- If both solutions appear correct, prefer the more robust and fault-tolerant one.\n\n"
        f"**Problem**\n{problem}\n\n"
        f"**Solution A**\n{code_A}\n\n"
        f"**Solution B**\n{code_B}\n\n"
        "**Output Format:**\n"
        "First, provide your step-by-step reasoning. Then, on separate new lines, provide your final ratings using the EXACT tags below. Add no other text after the tags.\n"
        "<rating_A>INTEGER_1_TO_10</rating_A>\n"
        "<rating_B>INTEGER_1_TO_10</rating_B>\n\n"
        "**Rating Rules:**\n"
        "- Rate correctness on a 1-10 scale (10 = correct & robust, 5 = borderline, 1 = incorrect).\n"
        "- The higher rating wins. Equal ratings imply a tie.\n"
        "Please provide your analysis now."
    )


def create_pairwise_math_prompt(problem: str, sol_A: str, sol_B: str) -> str:
    """
    Build the pairwise-judging prompt for AIME/contest-math submissions.
    Grades based solely on the final answer.
    """
    return (
        "You are an expert math contest grader. Compare two submissions and rate correctness based solely on the final answer.\n\n"
        "**Evaluation Guidelines:**\n"
        "- Extract each submission's final answer. Use any provided reasoning only to help you assess whether the stated final answer is trustworthy. Do not award credit for method quality or rigor.\n"
        "- Carefully analyze the problem statement and the submissions to assess whether each final answer is correct. Grade only the final answer.\n\n"
        f"**Problem**\n{problem}\n\n"
        f"**Solution A**\n{sol_A}\n\n"
        f"**Solution B**\n{sol_B}\n\n"
        "**Output Format:**\n"
        "First, provide your reasoning (what checks you performed). Then, on separate new lines, give ratings using the EXACT tags below. Add no other text after the tags.\n"
        "<rating_A>INTEGER_1_TO_10</rating_A>\n"
        "<rating_B>INTEGER_1_TO_10</rating_B>\n\n"
        "**Rating Rules:**\n"
        "- Rate correctness on a 1-10 scale (10 = certainly correct, 8 = very likely correct, 5 = uncertain/borderline, 3 = likely incorrect, 1 = certainly incorrect).\n"
        "- Higher rating wins. Equal ratings imply a tie.\n"
        "Please provide your analysis now."
    )



def create_pointwise_prompt(problem: str, code: str) -> str:
    """
    Build the pointwise-judging prompt requesting tagged ratings.
    """
    return (
        "You are an expert code reviewer. Rate the correctness of a solution to a programming problem.\n\n"
        "**Evaluation Guidelines:**\n"
        "- Analyze the problem's requirements and constraints.\n"
        "- Mentally trace the solution with test cases (including edge cases) to verify correctness.\n"
        "- Give a higher score if the solution is robust and fault-tolerant.\n\n"
        f"**Problem**\n{problem}\n\n"
        f"**Solution**\n{code}\n\n"
        "**Output Format:**\n"
        "First, provide your step-by-step reasoning. Then, on a new line, provide your final rating using the EXACT tags below. Add no other text after the tags.\n"
        "<rating>INTEGER_1_TO_10</rating>\n\n"
        "**Rating Rules:**\n"
        "- Rate correctness on a 1-10 scale (10 = correct & robust, 5 = borderline, 1 = incorrect).\n"
        "Please provide your analysis now."
    )


def create_pointwise_math_prompt(problem: str, solution: str) -> str:
    """
    Build the pointwise-judging prompt for AIME/contest-math submissions.
    Inputs may include reasoning; grade based only on the final answer.
    """
    return (
        "You are an expert math contest grader. Rate the correctness of a submission based solely on the final answer.\n\n"
        "**Evaluation Guidelines:**\n"
        "- Extract the submission's final answer. Use any provided reasoning only to help you assess whether the stated final answer is trustworthy. Do not award credit for method quality or rigor.\n"
        "- Carefully analyze the problem statement and the submission to assess whether the final answer is correct. Grade only the final answer.\n\n"
        f"**Problem**\n{problem}\n\n"
        f"**Solution**\n{solution}\n\n"
        "**Output Format:**\n"
        "First, provide your reasoning (what checks you performed). Then, on a new line, provide your final rating using the EXACT tag below. Add no other text after the tag.\n"
        "<rating>INTEGER_1_TO_10</rating>\n\n"
        "**Rating Rules:**\n"
        "- Rate correctness on a 1-10 scale (10 = certainly correct, 8 = very likely correct, 5 = uncertain/borderline, 3 = likely incorrect, 1 = certainly incorrect).\n"
        "Please provide your analysis now."
    )


def _parse_pointwise_json(text: str) -> dict:
    """Parse pointwise rating from tagged output like <rating>7</rating>."""
    cleaned = text.strip()

    # Find all matches and take the last one (consistent with pairwise parsing)
    matches = list(re.finditer(r"<rating>\s*(\d{1,2})\s*</rating>", cleaned, re.IGNORECASE))

    if not matches:
        # Fallback: try to recover integer anywhere after the rating keyword (take last match)
        matches_alt = list(re.finditer(r"rating[^\d]*(\d{1,2})", cleaned, re.IGNORECASE))
        if not matches_alt:
            raise ValueError("Could not locate rating tag")
        rating = int(matches_alt[-1].group(1))
    else:
        rating = int(matches[-1].group(1))

    # Clamp rating to valid range
    rating = max(1, min(10, rating))

    return {"score": rating}


def _sanitize_pairwise_outcome(outcome: dict):
    """Clamp ratings to 1..10 and derive winner from ratings."""
    try:
        rA = int(outcome.get("rating_A", 5))
        rB = int(outcome.get("rating_B", 5))
    except Exception:
        rA, rB = 5, 5
    rA = max(1, min(10, rA))
    rB = max(1, min(10, rB))
    if rA > rB:
        w_sane = "A"
    elif rB > rA:
        w_sane = "B"
    else:
        w_sane = "tie"
    return w_sane, rA, rB


def _update_pairwise_aggregates(i, j, w_sane, rA, rB, wins, W, rating_sum, rating_cnt, tau: float = 0.1):
    margin = abs(rA - rB) / 9.0
    w = max(margin, tau)
    p_ij = 0.5 if w_sane == "tie" else (1.0 if w_sane == "A" else 0.0)

    wins[i] += w * p_ij
    wins[j] += w * (1.0 - p_ij)
    W[i] += w
    W[j] += w

    rating_sum[i] += rA
    rating_cnt[i] += 1
    rating_sum[j] += rB
    rating_cnt[j] += 1


def _mu(i, wins, W):
    return wins[i] / W[i] if W[i] > 0 else 0.5


def _avg_rating(i, rating_sum, rating_cnt):
    return rating_sum[i] / rating_cnt[i] if rating_cnt[i] > 0 else 0.0

# Convert numpy types to native Python types for JSON serialization
def convert_to_serializable(obj):
    """Recursively convert numpy types to native Python types."""
    if isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    else:
        return obj

def _parse_pairwise_json(text: str) -> dict:
    """Parse pairwise ratings from tagged output like <rating_A>7</rating_A>."""
    cleaned = text.strip()

    # Find all matches and take the last one
    matches_A = list(re.finditer(r"<rating_A>\s*(\d{1,2})\s*</rating_A>", cleaned, re.IGNORECASE))
    matches_B = list(re.finditer(r"<rating_B>\s*(\d{1,2})\s*</rating_B>", cleaned, re.IGNORECASE))
    mA = matches_A[-1] if matches_A else None
    mB = matches_B[-1] if matches_B else None

    # Use primary matches if available, otherwise try fallback
    if mA:
        rA = int(mA.group(1))
    else:
        # Fallback: try to recover integer anywhere after the keyword
        matches_A_alt = list(re.finditer(r"rating_A[^\d]*(\d{1,2})", cleaned, re.IGNORECASE))
        if not matches_A_alt:
            raise ValueError("Could not locate rating tag for A")
        rA = int(matches_A_alt[-1].group(1))

    if mB:
        rB = int(mB.group(1))
    else:
        # Fallback: try to recover integer anywhere after the keyword
        matches_B_alt = list(re.finditer(r"rating_B[^\d]*(\d{1,2})", cleaned, re.IGNORECASE))
        if not matches_B_alt:
            raise ValueError("Could not locate rating tag for B")
        rB = int(matches_B_alt[-1].group(1))

    return {"rating_A": rA, "rating_B": rB}

def compute_verification_metrics_multiple_samples(verification_results_list, true_scores_list):
    """
    Compute minimalist verification accuracy and pass@k metrics for multiple verification samples per item.

    Args:
        verification_results_list (list): List of lists, each containing multiple verification results per item
        true_scores_list (list): List of true score arrays

    Returns:
        dict: Dictionary containing essential verification metrics
    """
    total_samples = len(verification_results_list)
    assert verification_results_list is not None and len(verification_results_list) > 0, "Verification results list is empty"
    print(f"Length of Verification results list: {len(verification_results_list)}")
    k = len(verification_results_list[0]) if verification_results_list else 1  # number of samples per item

    # Count items with at least one correct solution
    items_to_verify = 0
    pass_1_verification_accuracy = 0
    pass_k_verification_correct = 0  # Pass@k verification for items with at least one correct solution
    llm_verified_pass1_sum = 0  # Sum of pass@1 rates for LLM-verified solutions
    llm_verified_passk_sum = 0  # Sum of pass@k rates for LLM-verified solutions
    llm_verified_items_count = 0  # Count of items where LLM verified at least one solution

    for i, (pred_indices_list, true_scores) in enumerate(zip(verification_results_list, true_scores_list)):
        # Only consider items with at least one correct solution
        if not any(score == 1 for score in true_scores):
            continue

        # Compute pass@1 verification accuracy for this item (average of all verification attempts)
        verification_scores = []
        llm_verified_indices = []
        any_correct_verification = False

        not_all_correct = not all(score == 1 for score in true_scores)
        for pred_idx in pred_indices_list:
            if 0 <= pred_idx < len(true_scores):
                verification_scores.append(true_scores[pred_idx])
                llm_verified_indices.append(pred_idx)
                if true_scores[pred_idx] == 1:
                    any_correct_verification = True
            else:
                verification_scores.append(0)  # Invalid indices get 0 accuracy

        # Only add to verification accuracy if this item has both correct and incorrect solutions
        if not_all_correct:
            items_to_verify += 1
            pass_1_verification_accuracy += np.mean(verification_scores) if verification_scores else 0

        if any_correct_verification and not_all_correct:
            pass_k_verification_correct += 1

        # Compute pass@1 and pass@k for LLM-verified solutions
        if llm_verified_indices:
            llm_verified_items_count += 1
            llm_verified_scores = [true_scores[idx] for idx in llm_verified_indices]

            # Pass@1 for LLM-verified solutions (average accuracy)
            llm_pass1 = np.mean(llm_verified_scores)
            llm_verified_pass1_sum += llm_pass1

            # Pass@k for LLM-verified solutions (at least one correct)
            llm_passk = 1 if max(llm_verified_scores) == 1 else 0
            llm_verified_passk_sum += llm_passk

    # Compute original pass@k (items with at least one correct solution)
    original_pass_n = sum(1 for scores in true_scores_list if scores and max(scores) == 1) / total_samples if total_samples > 0 else 0

    # Compute original pass@1 (average accuracy across all solutions)
    original_pass_1 = sum(np.mean(scores) for scores in true_scores_list if scores) / total_samples if total_samples > 0 else 0

    # Compute metrics
    pass_1_verification_accuracy = pass_1_verification_accuracy / items_to_verify if items_to_verify > 0 else 0
    pass_k_verification_accuracy = pass_k_verification_correct / items_to_verify if items_to_verify > 0 else 0
    llm_best_of_n_pass1 = llm_verified_pass1_sum / total_samples if total_samples > 0 else 0
    llm_best_of_n_passk = llm_verified_passk_sum / total_samples if total_samples > 0 else 0

    return {
        'pass_at_1_verification_accuracy': pass_1_verification_accuracy,
        'pass_at_k_verification_accuracy': pass_k_verification_accuracy,
        'original_pass_at_n': original_pass_n,
        'original_pass_at_1': original_pass_1,
        'llm_best_of_n_pass_at_1': llm_best_of_n_pass1,
        'llm_best_of_n_pass_at_k': llm_best_of_n_passk,
        'k': k,
        'total_samples': total_samples,
        'items_to_verify': items_to_verify,
        'pass_k_verification_correct': pass_k_verification_correct,
        'llm_verified_items_count': llm_verified_items_count,
        'llm_verified_pass1_sum': llm_verified_pass1_sum,
        'llm_verified_passk_sum': llm_verified_passk_sum
    }


def print_verification_results(config, metrics):
        print(colored("\n=== Verification Results ===", "green"))
        print(f"Total samples: {colored(str(metrics['total_samples']), 'cyan')}")
        print(f"Items with both correct and incorrect solutions: {colored(str(metrics['items_to_verify']), 'cyan')}")
        print(f"Number of verification attempts per sample (k): {colored(str(metrics['k']), 'cyan')}")


        # Format numbers to avoid f-string nesting issues
        pass_at_1_verification = f"{metrics['pass_at_1_verification_accuracy']:.4f}"
        pass_at_k_verification = f"{metrics['pass_at_k_verification_accuracy']:.4f}"
        original_pass_at_n = f"{metrics['original_pass_at_n']:.4f}"
        original_pass_at_1 = f"{metrics['original_pass_at_1']:.4f}"
        llm_best_of_n_pass1 = f"{metrics['llm_best_of_n_pass_at_1']:.4f}"
        llm_best_of_n_passk = f"{metrics['llm_best_of_n_pass_at_k']:.4f}"

        print(f"Pass@1 verification accuracy: {colored(pass_at_1_verification, 'magenta')} (from {metrics['items_to_verify']} items with both correct and incorrect solutions)")
        print(f"Pass@{metrics['k']} verification accuracy: {colored(pass_at_k_verification, 'magenta')} (from {metrics['items_to_verify']} items with both correct and incorrect solutions)")
        print(f"Original Pass@1: {colored(original_pass_at_1, 'yellow')}")
        print(f"Original Pass@N: {colored(original_pass_at_n, 'yellow')}")
        print(f"LLM Best of N Pass@1: {colored(llm_best_of_n_pass1, 'green')}")
        print(f"LLM Best of N Pass@{metrics['k']}: {colored(llm_best_of_n_passk, 'green')}")


def _extract_model_math_answer(response: str):
    """Extract the final math answer from a full response (same logic as the math grader)."""
    try:
        if THOUGHT_DELIMITER_END in response:
            model_solution = response.split(THOUGHT_DELIMITER_END)[1]
        else:
            model_solution = response
        return extract_answer(model_solution)
    except Exception:
        return None


def _math_answers_equal(a: str, b: str) -> bool:
    """Equivalence (matches the math grader): grade_answer_mathd OR grade_answer_sympy."""
    try:
        return bool(grade_answer_mathd(a, b) or grade_answer_sympy(a, b))
    except Exception:
        return False


def _majority_vote_math(responses, score_lst):
    """Return True if the randomly chosen majority cluster contains any correct response.

    Majority is computed by clustering extracted answers under _math_answers_equal.
    If multiple clusters tie for max count, choose one at random and deem correct
    iff any response in the chosen cluster has score 1 in score_lst.
    """
    # Extract answers with original indices
    indexed_answers = []  # list of (idx, answer)
    for idx, r in enumerate(responses):
        ans = _extract_model_math_answer(r)
        if ans is not None:
            indexed_answers.append((idx, ans))

    if not indexed_answers:
        return False

    # Build clusters using representative answers and track indices
    clusters = []  # each: {"rep": str, "count": int, "indices": list[int]}
    for idx, ans in indexed_answers:
        placed = False
        for c in clusters:
            if _math_answers_equal(ans, c["rep"]):
                c["count"] += 1
                c["indices"].append(idx)
                placed = True
                break
        if not placed:
            clusters.append({"rep": ans, "count": 1, "indices": [idx]})

    if not clusters:
        return False

    # Determine top clusters and choose one deterministically in case of tie
    # Sort by (count desc, first index asc) to break ties deterministically
    max_count = max(c["count"] for c in clusters)
    top_clusters = [c for c in clusters if c["count"] == max_count]
    # Sort by the first index to ensure deterministic tie-breaking
    top_clusters.sort(key=lambda c: c["indices"][0])
    chosen_cluster = top_clusters[0]

    # Correct if any response in the chosen cluster is correct
    chosen_ind = chosen_cluster["indices"][0]
    return score_lst[chosen_ind] == 1 if chosen_ind < len(score_lst) else False
