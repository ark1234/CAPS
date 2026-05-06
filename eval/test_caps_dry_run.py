"""
CAPS Dry-Run Test — Validates full pipeline logic without LLM calls.

Uses mock judge functions that return deterministic W/L/Tie verdicts
based on solution content. Tests:
  1. Clustering / dedup
  2. Stage A (E0 elimination)
  3. Stage B (E1 elimination)
  4. Stage C (E2 finalist round-robin)
  5. Rescue mechanism
  6. Ablation variants (no dedup, no evidence cascade)
  7. Output format compatibility with V1 aggregation

Run: python eval/test_caps_dry_run.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eval.verify_caps import rank_caps, cluster_candidates
from eval.verify_utils_caps import (
    extract_evidence, compute_e0_signature, parse_caps_wlt, caps_wlt_to_pairwise_scores
)


class MockConfig:
    """Minimal config mock that supports attribute and .get() access."""
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            if isinstance(v, dict):
                setattr(self, k, MockConfig(**v))
            else:
                setattr(self, k, v)

    def get(self, key, default=None):
        return getattr(self, key, default)


def make_config(coverage_strategy="caps", finalist_count=4, rescue_enabled=False,
                rescue_margin=0.2, e2_format="wlt", enable_dedup=True,
                enable_evidence_cascade=True, math_mode=False, skip_e0=False):
    return MockConfig(
        data=MockConfig(math_mode=math_mode),
        verifier=MockConfig(
            coverage_strategy=coverage_strategy,
            caps_finalist_count=finalist_count,
            caps_rescue_enabled=rescue_enabled,
            caps_rescue_margin=rescue_margin,
            caps_e2_format=e2_format,
            caps_enable_dedup=enable_dedup,
            caps_enable_evidence_cascade=enable_evidence_cascade,
            caps_skip_e0=skip_e0,
            tau=0.1,
        ),
    )


def mock_judge_pair_v1(problem, solA, solB, cache_tag):
    """Mock V1 judge: returns {rating_A, rating_B} based on solution length."""
    rA = min(10, max(1, 5 + len(solA) % 5))
    rB = min(10, max(1, 5 + len(solB) % 3))
    return {"rating_A": rA, "rating_B": rB}, "mock_text", 100, 50


def mock_judge_pair_caps(problem, evidA, evidB, level, cache_tag):
    """Mock CAPS judge: returns {winner, confidence} deterministically."""
    # Simple heuristic: longer evidence = better
    if len(evidA) > len(evidB) + 5:
        winner, conf = "A", "HIGH"
    elif len(evidB) > len(evidA) + 5:
        winner, conf = "B", "HIGH"
    elif len(evidA) > len(evidB):
        winner, conf = "A", "LOW"
    elif len(evidB) > len(evidA):
        winner, conf = "B", "LOW"
    else:
        winner, conf = "TIE", "LOW"
    return {"winner": winner, "confidence": conf}, f"mock_{level}", 80, 30


def generate_math_solutions(n=16, n_correct=3):
    """Generate N math solutions with n_correct having answer=42, rest random."""
    solutions = []
    for i in range(n):
        thinking = f"<think>Step {i}: reasoning about the problem in detail, doing calculation {i*7}={i*7}</think>\n"
        if i < n_correct:
            solutions.append(thinking + f"The answer is \\boxed{{42}}.")
        else:
            solutions.append(thinking + f"The answer is \\boxed{{{i + 10}}}.")
    return solutions


def generate_code_solutions(n=16, n_correct=4):
    """Generate N code solutions with n_correct identical correct ones."""
    solutions = []
    for i in range(n):
        thinking = f"<think>Thinking about approach {i} for this problem step by step</think>\n"
        if i < n_correct:
            solutions.append(thinking + "```python\ndef solve(n):\n    return n + 1\n```")
        else:
            solutions.append(thinking + f"```python\ndef solve(n):\n    return n * {i + 2}\n```")
    return solutions


def test_clustering():
    """Test 1: Clustering / dedup."""
    print("Test 1: Clustering...")

    # Math: 3 with answer=42, 1 with answer=7
    solutions = generate_math_solutions(n=5, n_correct=3)
    result = cluster_candidates(solutions, math_mode=True)
    n_clusters = len(result["representatives"])
    assert n_clusters < 5, f"Expected clustering to reduce, got {n_clusters} clusters from 5 solutions"
    assert result["cluster_sizes"][result["representatives"][0]] >= 3, "Answer=42 cluster should have ≥3 members"
    print(f"  Math: 5 solutions → {n_clusters} clusters ✓")

    # Code: 4 identical + 12 different
    solutions = generate_code_solutions(n=16, n_correct=4)
    result = cluster_candidates(solutions, math_mode=False)
    n_clusters = len(result["representatives"])
    assert n_clusters < 16, f"Expected dedup, got {n_clusters}"
    print(f"  Code: 16 solutions → {n_clusters} clusters ✓")


def test_caps_core_math():
    """Test 2: Full CAPS-Core pipeline on math."""
    print("Test 2: CAPS-Core (math)...")

    solutions = generate_math_solutions(n=16, n_correct=5)
    config = make_config(math_mode=True, finalist_count=4)

    result = rank_caps(
        "What is 6 * 7?", solutions, 0, 0, config,
        mock_judge_pair_v1, mock_judge_pair_caps, None, seed=42
    )

    assert "ranking" in result, "Missing 'ranking' key"
    assert "caps_metadata" in result, "Missing 'caps_metadata' key"
    assert len(result["ranking"]) == 16, f"Ranking should cover all 16, got {len(result['ranking'])}"
    assert result["caps_metadata"]["total_comparisons"] > 0, "Should have made comparisons"
    assert result["caps_metadata"]["dedup_reduction"] > 0, "Should have deduped some solutions"

    meta = result["caps_metadata"]
    print(f"  Dedup: {meta['original_n']} → {meta['num_clusters']} clusters (reduced {meta['dedup_reduction']})")
    print(f"  Stages: {[s['name'] for s in meta['stages']]}")
    print(f"  Total comparisons: {meta['total_comparisons']}")
    print(f"  Best candidate: index {result['ranking'][0]}")
    print(f"  ✓")


def test_caps_core_code():
    """Test 3: CAPS-Core on code."""
    print("Test 3: CAPS-Core (code)...")

    solutions = generate_code_solutions(n=16, n_correct=4)
    config = make_config(math_mode=False, finalist_count=4)

    result = rank_caps(
        "Given n, return n+1.", solutions, 0, 0, config,
        mock_judge_pair_v1, mock_judge_pair_caps, None, seed=42
    )

    assert len(result["ranking"]) == 16
    meta = result["caps_metadata"]
    print(f"  Clusters: {meta['num_clusters']}, Comparisons: {meta['total_comparisons']}")
    print(f"  Stages: {[s['name'] for s in meta['stages']]}")
    print(f"  ✓")


def test_no_dedup():
    """Test 4: CAPS without dedup."""
    print("Test 4: CAPS without dedup...")

    solutions = generate_math_solutions(n=16, n_correct=5)
    config = make_config(math_mode=True, enable_dedup=False)

    result = rank_caps(
        "What is 6 * 7?", solutions, 0, 0, config,
        mock_judge_pair_v1, mock_judge_pair_caps, None, seed=42
    )

    meta = result["caps_metadata"]
    assert meta["dedup_reduction"] == 0, "Should not dedup"
    assert meta["num_clusters"] == 16, "All 16 should remain"
    print(f"  No dedup: {meta['num_clusters']} clusters, {meta['total_comparisons']} comparisons ✓")


def test_no_evidence_cascade():
    """Test 5: CAPS without evidence cascade (all E2)."""
    print("Test 5: CAPS without evidence cascade...")

    solutions = generate_math_solutions(n=16, n_correct=5)
    config = make_config(math_mode=True, enable_evidence_cascade=False)

    result = rank_caps(
        "What is 6 * 7?", solutions, 0, 0, config,
        mock_judge_pair_v1, mock_judge_pair_caps, None, seed=42
    )

    meta = result["caps_metadata"]
    # Without evidence cascade, all stages should use E2
    stage_names = [s["name"] for s in meta["stages"]]
    assert not any("e0" in s for s in stage_names), "Should not have E0 stage"
    assert not any("e1" in s for s in stage_names), "Should not have E1 stage"
    print(f"  Stages: {stage_names}, Comparisons: {meta['total_comparisons']} ✓")


def test_rescue():
    """Test 6: CAPS-R rescue mechanism."""
    print("Test 6: CAPS-R rescue...")

    solutions = generate_math_solutions(n=16, n_correct=5)
    config = make_config(math_mode=True, rescue_enabled=True, rescue_margin=0.9,
                         coverage_strategy="caps_r")

    result = rank_caps(
        "What is 6 * 7?", solutions, 0, 0, config,
        mock_judge_pair_v1, mock_judge_pair_caps, None, seed=42
    )

    meta = result["caps_metadata"]
    # With high rescue_margin, rescue should trigger
    print(f"  Rescue triggered: {meta.get('rescue_triggered', False)}")
    if meta.get("rescue_triggered"):
        print(f"  Rescue success: {meta.get('rescue_success', False)}")
        print(f"  Rescue margin: {meta.get('rescue_margin', 'N/A')}")
    print(f"  ✓")


def test_v1_rating_format():
    """Test 7: CAPS with V1's 1-10 rating format for E2."""
    print("Test 7: V1 rating format for E2...")

    solutions = generate_math_solutions(n=8, n_correct=3)
    config = make_config(math_mode=True, finalist_count=4, e2_format="v1_rating")

    result = rank_caps(
        "What is 6 * 7?", solutions, 0, 0, config,
        mock_judge_pair_v1, mock_judge_pair_caps, None, seed=42
    )

    assert len(result["ranking"]) == 8
    print(f"  Comparisons: {result['caps_metadata']['total_comparisons']} ✓")


def test_small_n():
    """Test 8: Edge cases with small N."""
    print("Test 8: Small N edge cases...")

    for n in [1, 2, 3, 4, 5]:
        solutions = generate_math_solutions(n=n, n_correct=min(n, 2))
        config = make_config(math_mode=True, finalist_count=min(4, n))

        result = rank_caps(
            "What is 6 * 7?", solutions, 0, 0, config,
            mock_judge_pair_v1, mock_judge_pair_caps, None, seed=42
        )

        assert len(result["ranking"]) == n, f"N={n}: ranking should have {n} elements"

    print(f"  N=1,2,3,4,5 all handled correctly ✓")


def test_output_format_v1_compatible():
    """Test 9: Verify output format matches V1's rank_swiss return format."""
    print("Test 9: V1 output format compatibility...")

    solutions = generate_math_solutions(n=8, n_correct=3)
    config = make_config(math_mode=True)

    result = rank_caps(
        "What is 6 * 7?", solutions, 0, 0, config,
        mock_judge_pair_v1, mock_judge_pair_caps, None, seed=42
    )

    required_keys = ["pairs", "ranking", "mu", "avg_rating", "wins", "weights"]
    for key in required_keys:
        assert key in result, f"Missing V1-compatible key: {key}"

    assert len(result["mu"]) == 8
    assert len(result["wins"]) == 8
    assert all(0 <= m <= 1 for m in result["mu"]), f"mu values out of range: {result['mu']}"

    # Verify pair details have required fields
    for pair in result["pairs"]:
        assert "i" in pair and "j" in pair
        assert "stage" in pair  # CAPS-specific
        assert "evidence_level" in pair  # CAPS-specific

    print(f"  All V1-compatible keys present ✓")
    print(f"  Pair details have CAPS stage/level annotations ✓")


def test_finalist_count_sweep():
    """Test 10: Finalist count = 2, 4, 6."""
    print("Test 10: Finalist count sweep...")

    solutions = generate_math_solutions(n=16, n_correct=5)

    for fc in [2, 4, 6]:
        config = make_config(math_mode=True, finalist_count=fc)
        result = rank_caps(
            "What is 6 * 7?", solutions, 0, 0, config,
            mock_judge_pair_v1, mock_judge_pair_caps, None, seed=42
        )
        meta = result["caps_metadata"]
        n_finalists = len(meta["finalist_indices"])
        assert n_finalists <= fc, f"Finalist count {fc}: got {n_finalists} finalists"
        print(f"  fc={fc}: {n_finalists} finalists, {meta['total_comparisons']} comparisons ✓")


def test_skip_e0():
    """Test 11: skip_e0 option — Stage A should use E1 instead of E0."""
    print("Test 11: skip_e0 (code modality)...")

    solutions = generate_code_solutions(n=16)

    # With skip_e0=True: Stage A uses E1, Stage B uses E2
    config = make_config(math_mode=False, skip_e0=True)
    result = rank_caps(
        "def solve():\n    pass", solutions, 0, 0, config,
        mock_judge_pair_v1, mock_judge_pair_caps, None, seed=42
    )
    meta = result["caps_metadata"]
    assert meta["skip_e0"] == True, "skip_e0 should be True"
    stage_names = [s["name"] for s in meta["stages"]]
    assert "stage_a_e0" not in stage_names, f"E0 stage should not appear when skip_e0=True: {stage_names}"
    # Stage A should use E1, Stage B should use E2
    assert any("stage_a_e1" in name for name in stage_names), f"Stage A should use E1: {stage_names}"
    assert any("stage_b_e2" in name for name in stage_names), f"Stage B should use E2 when skip_e0: {stage_names}"
    print(f"  Stages: {stage_names} ✓")

    # With skip_e0="auto" and math_mode=False: should skip E0
    config_auto = make_config(math_mode=False, skip_e0="auto")
    result_auto = rank_caps(
        "def solve():\n    pass", solutions, 0, 0, config_auto,
        mock_judge_pair_v1, mock_judge_pair_caps, None, seed=42
    )
    meta_auto = result_auto["caps_metadata"]
    assert meta_auto["skip_e0"] == True, "auto skip_e0 should be True for code"
    print(f"  skip_e0=auto (code): skipped ✓")

    # With skip_e0="auto" and math_mode=True: should NOT skip E0
    math_solutions = generate_math_solutions(n=16, n_correct=5)
    config_math_auto = make_config(math_mode=True, skip_e0="auto")
    result_math = rank_caps(
        "What is 6 * 7?", math_solutions, 0, 0, config_math_auto,
        mock_judge_pair_v1, mock_judge_pair_caps, None, seed=42
    )
    meta_math = result_math["caps_metadata"]
    assert meta_math["skip_e0"] == False, "auto skip_e0 should be False for math"
    math_stage_names = [s["name"] for s in meta_math["stages"]]
    assert any("stage_a_e0" in name for name in math_stage_names), f"Math should keep E0: {math_stage_names}"
    print(f"  skip_e0=auto (math): kept E0 ✓")


if __name__ == "__main__":
    print("=" * 60)
    print("CAPS Dry-Run Test Suite")
    print("=" * 60)

    test_clustering()
    test_caps_core_math()
    test_caps_core_code()
    test_no_dedup()
    test_no_evidence_cascade()
    test_rescue()
    test_v1_rating_format()
    test_small_n()
    test_output_format_v1_compatible()
    test_finalist_count_sweep()
    test_skip_e0()

    print("\n" + "=" * 60)
    print("ALL 11 TESTS PASSED")
    print("=" * 60)
