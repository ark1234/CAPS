"""
Inference-time graders.

This package decides whether a candidate solution is correct: it runs the
generated code against unit tests (for code benchmarks) or compares the
extracted boxed answer to the ground-truth answer (for math benchmarks).

There is NO RL training in this repository. The package is named "graders"
deliberately to avoid confusion with reinforcement-learning rewards.
"""
import json
from typing import List, Union

from graders.code_grader import grade_code
from graders.math_grader import grade_math, THOUGHT_DELIMITER_END


def grade(data_source: str, llm_solution: str,
          ground_truth: Union[str, List[str], dict],
          extra_info=None,
          disable_multiprocessing: bool = False, **kwargs) -> bool:
    """
    Single-entry grader: dispatches to the code grader or the math grader
    based on the dataset name.
    """
    if data_source in ("code_contests", "livecodebench", "livecodebench_v6"):
        try:
            ground_truth = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
        except (json.JSONDecodeError, TypeError):
            return False
        return grade_code(data_source, llm_solution, ground_truth,
                          disable_multiprocessing=disable_multiprocessing, **kwargs)
    if "aime" in data_source or "hmmt" in data_source or "math" in data_source:
        return grade_math(data_source, llm_solution, ground_truth,
                          extra_info=extra_info, **kwargs)
    raise ValueError(f"Unsupported data source: {data_source}")


__all__ = ["grade", "grade_code", "grade_math", "THOUGHT_DELIMITER_END"]
