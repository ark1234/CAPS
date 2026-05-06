"""
CAPS: Cascaded Adaptive Pairwise Selection

Three-axis cascade for efficient pairwise verification:
  Axis 1 — Candidates: Opportunistic dedup via E0 signatures
  Axis 2 — Evidence: E0 → E1 → E2 progressive context
  Axis 3 — Judge strength: Cheap judge (E0/E1) → Strong judge (E2)

Variants:
  CAPS-Core:  Dedup → E0 elim (16→8) → E1 elim (8→4) → E2 finalist Swiss
  CAPS-XF:    + Cross-family judge for E2 finals
  CAPS-R:     + Best-loser rescue after E2 finals
"""
import random
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from termcolor import colored

from eval.verify_utils import (
    _sanitize_pairwise_outcome, _update_pairwise_aggregates, _mu, _avg_rating,
    create_pairwise_prompt, create_pairwise_math_prompt, _parse_pairwise_json,
)
from eval.verify_utils_caps import (
    extract_evidence, compute_e0_signature, parse_caps_wlt, caps_wlt_to_pairwise_scores,
    create_caps_e0_code_prompt, create_caps_e0_math_prompt,
    create_caps_e1_code_prompt, create_caps_e1_math_prompt,
    create_caps_e2_code_prompt, create_caps_e2_math_prompt,
)


def cluster_candidates(solutions: list, math_mode: bool = False) -> dict:
    """
    Cluster candidates by E0 signature (answer / code fingerprint).

    Returns:
        dict with keys:
            - clusters: dict mapping signature → list of original indices
            - representatives: list of representative indices (one per cluster)
            - cluster_sizes: dict mapping representative_idx → cluster size
            - index_to_cluster: dict mapping original index → signature
    """
    clusters = defaultdict(list)
    for idx, sol in enumerate(solutions):
        sig = compute_e0_signature(sol, math_mode=math_mode)
        clusters[sig].append(idx)

    # Pick the first member of each cluster as representative
    representatives = []
    cluster_sizes = {}
    index_to_cluster = {}

    for sig, members in clusters.items():
        rep = members[0]
        representatives.append(rep)
        cluster_sizes[rep] = len(members)
        for m in members:
            index_to_cluster[m] = sig

    return {
        "clusters": dict(clusters),
        "representatives": representatives,
        "cluster_sizes": cluster_sizes,
        "index_to_cluster": index_to_cluster,
    }


def rank_caps(
    problem_text: str,
    solutions: list,
    sample_idx: int,
    data_idx: int,
    config,
    judge_pair_fn,
    judge_pair_caps_fn,
    tokenizer,
    seed: int = 0,
):
    """
    CAPS ranking algorithm.

    Args:
        problem_text: The problem statement.
        solutions: List of candidate solutions (strings).
        sample_idx: Verification sample index.
        data_idx: Data item index.
        config: Hydra config object.
        judge_pair_fn: Function to judge a pair using V1's E2 format.
                       Signature: (problem, solA, solB, cache_tag) -> (outcome, raw_text, prompt_len, resp_len)
        judge_pair_caps_fn: Function to judge a pair using CAPS W/L/Tie format at a given evidence level.
                            Signature: (problem, evidA, evidB, level, cache_tag) -> (wlt_dict, raw_text, prompt_len, resp_len)
        tokenizer: Tokenizer for token counting.
        seed: Random seed.

    Returns:
        dict with keys matching V1's rank_swiss output format:
            - pairs: list of pair detail dicts
            - ranking: sorted indices (best first)
            - mu: weighted win rates
            - avg_rating: average ratings
            - wins / weights: raw aggregation data
            - caps_metadata: CAPS-specific metadata (clusters, stages, etc.)
    """
    n = len(solutions)
    math_mode = config.data.get("math_mode", False)
    rng = random.Random(seed)

    # Read CAPS config
    caps_cfg = config.verifier
    coverage_strategy = caps_cfg.get("coverage_strategy", "caps")
    finalist_count = caps_cfg.get("caps_finalist_count", 4)
    # Auto-enable rescue for caps_r variant
    rescue_enabled = caps_cfg.get("caps_rescue_enabled", False) or coverage_strategy == "caps_r"
    rescue_margin = caps_cfg.get("caps_rescue_margin", 0.2)
    caps_e2_format = caps_cfg.get("caps_e2_format", "wlt")  # "wlt" or "v1_rating"
    enable_dedup = caps_cfg.get("caps_enable_dedup", True)
    enable_evidence_cascade = caps_cfg.get("caps_enable_evidence_cascade", True)
    # E0 can be skipped for code where answer-signature evidence is weak
    skip_e0 = caps_cfg.get("caps_skip_e0", False)
    if skip_e0 == "auto":
        skip_e0 = not math_mode  # Auto: skip E0 for code, keep for math

    # Aggregation state (over ALL original candidates, not just active)
    wins = [0.0] * n
    W = [0.0] * n
    rating_sum = [0] * n
    rating_cnt = [0] * n
    pair_details = []
    used = 0

    tau = caps_cfg.get("tau", 0.1)

    def process_pairs_parallel(pairs_with_tags):
        """Process a batch of pairs in parallel. Returns list of results in order."""
        if not pairs_with_tags:
            return []
        results = [None] * len(pairs_with_tags)
        with ThreadPoolExecutor(max_workers=max(1, len(pairs_with_tags))) as executor:
            futures = {}
            for idx, item in enumerate(pairs_with_tags):
                i, j, tag, level = item
                if level == "E2" and caps_e2_format == "v1_rating":
                    # Use V1's judge_pair which returns {rating_A, rating_B}
                    future = executor.submit(judge_pair_fn, problem_text, solutions[i], solutions[j], tag)
                elif level == "E2":
                    # Use CAPS W/L/Tie format with full solutions as evidence
                    future = executor.submit(judge_pair_caps_fn, problem_text, solutions[i], solutions[j], level, tag)
                else:
                    evid_A = extract_evidence(solutions[i], level, math_mode=math_mode)
                    evid_B = extract_evidence(solutions[j], level, math_mode=math_mode)
                    future = executor.submit(judge_pair_caps_fn, problem_text, evid_A, evid_B, level, tag)
                futures[future] = idx
            for future in as_completed(futures):
                idx = futures[future]
                results[idx] = future.result()
        return results

    def record_pair(i, j, out_raw, raw_text, prompt_len, response_len, stage_name, level):
        """Record a pair result and update aggregation."""
        nonlocal used

        if level == "E2" and caps_e2_format == "v1_rating":
            # V1-style: out_raw is {rating_A, rating_B}
            w_sane, rA, rB = _sanitize_pairwise_outcome(out_raw)
        else:
            # CAPS W/L/Tie format: out_raw is {winner, confidence}
            w_sane, rA, rB = caps_wlt_to_pairwise_scores(out_raw)

        _update_pairwise_aggregates(i, j, w_sane, rA, rB, wins, W, rating_sum, rating_cnt, tau=tau)
        pair_details.append({
            "i": i, "j": j,
            "raw": out_raw,
            "sanitized": {"winner": w_sane, "rating_A": rA, "rating_B": rB},
            "raw_text": raw_text[:2000] if raw_text else "",
            "prompt_length": prompt_len,
            "response_length": response_len,
            "stage": stage_name,
            "evidence_level": level,
        })
        used += 1

    # =========================================================================
    # Step 1: Opportunistic Dedup
    # =========================================================================
    caps_metadata = {
        "original_n": n,
        "enable_dedup": enable_dedup,
        "enable_evidence_cascade": enable_evidence_cascade,
        "skip_e0": skip_e0,
        "stages": [],
    }

    if enable_dedup:
        cluster_info = cluster_candidates(solutions, math_mode=math_mode)
        active = list(cluster_info["representatives"])
        caps_metadata["num_clusters"] = len(active)
        caps_metadata["cluster_sizes"] = cluster_info["cluster_sizes"]
        caps_metadata["dedup_reduction"] = n - len(active)
    else:
        active = list(range(n))
        cluster_info = None
        caps_metadata["num_clusters"] = n
        caps_metadata["dedup_reduction"] = 0

    # Deterministic seeding: sort by cluster size (desc), then by index for stability.
    # This pairs high-frequency representatives against low-frequency ones (like
    # tournament seeding), reducing order sensitivity across runs.
    if enable_dedup and cluster_info:
        active.sort(key=lambda idx: (-cluster_info["cluster_sizes"].get(idx, 1), idx))
    else:
        active.sort()
    # Apply seeded permutation AFTER deterministic sort — same seed = same pairing
    rng.shuffle(active)

    # Handle trivial cases
    if len(active) <= 1:
        order = active + [i for i in range(n) if i not in active]
        return {
            "pairs": pair_details,
            "ranking": order,
            "mu": [_mu(i, wins, W) for i in range(n)],
            "avg_rating": [_avg_rating(i, rating_sum, rating_cnt) for i in range(n)],
            "wins": wins,
            "weights": W,
            "caps_metadata": caps_metadata,
        }

    # =========================================================================
    # Step 2: Stage A — E0 elimination (active → half)
    # When skip_e0 is True, use E1 for first elimination instead of E0.
    # =========================================================================
    first_elim_level = "E1" if skip_e0 else "E0"
    if enable_evidence_cascade and len(active) > finalist_count * 2:
        level = first_elim_level
        stage_a_target = max(finalist_count * 2, len(active) // 2)

        # Pair up adjacent candidates for E0 comparison
        pairs_with_tags = []
        for k in range(0, len(active) - 1, 2):
            i, j = active[k], active[k + 1]
            tag = f"|pair:{i}-{j}|sample:{sample_idx}|item:{data_idx}|caps:{level.lower()}"
            pairs_with_tags.append((i, j, tag, level))

        results = process_pairs_parallel(pairs_with_tags)

        winners_a = []
        losers_a = []
        for idx, result in enumerate(results):
            i, j = active[idx * 2], active[idx * 2 + 1]
            out_raw, raw_text, prompt_len, response_len = result
            record_pair(i, j, out_raw, raw_text, prompt_len, response_len, f"stage_a_{level.lower()}", level)

            # Determine winner
            w_sane, _, _ = caps_wlt_to_pairwise_scores(out_raw)
            if w_sane == "A" or w_sane == "a":
                winners_a.append(i)
                losers_a.append(j)
            elif w_sane == "B" or w_sane == "b":
                winners_a.append(j)
                losers_a.append(i)
            else:
                # Tie: keep both (or randomly pick winner)
                winners_a.append(i)
                winners_a.append(j)

        # If odd number, the unpaired last candidate advances
        if len(active) % 2 == 1:
            winners_a.append(active[-1])

        # Trim to target if we have too many (ties can inflate)
        if len(winners_a) > stage_a_target:
            rng.shuffle(winners_a)
            overflow = winners_a[stage_a_target:]
            losers_a.extend(overflow)
            winners_a = winners_a[:stage_a_target]

        active = winners_a
        caps_metadata["stages"].append({
            "name": f"stage_a_{level.lower()}",
            "input_size": len(winners_a) + len(losers_a),
            "output_size": len(active),
            "comparisons": len(results),
        })
    else:
        losers_a = []

    # =========================================================================
    # Step 3: Stage B — E1 elimination (active → finalist_count)
    # When skip_e0=True, Stage A used E1, so Stage B escalates to E2.
    # =========================================================================
    losers_b = []
    second_elim_level = "E2" if skip_e0 else "E1"
    if enable_evidence_cascade and len(active) > finalist_count:
        level = second_elim_level

        # Pair up for E1 comparison
        pairs_with_tags = []
        for k in range(0, len(active) - 1, 2):
            i, j = active[k], active[k + 1]
            tag = f"|pair:{i}-{j}|sample:{sample_idx}|item:{data_idx}|caps:{level.lower()}"
            pairs_with_tags.append((i, j, tag, level))

        results = process_pairs_parallel(pairs_with_tags)

        winners_b = []
        for idx, result in enumerate(results):
            i, j = active[idx * 2], active[idx * 2 + 1]
            out_raw, raw_text, prompt_len, response_len = result
            record_pair(i, j, out_raw, raw_text, prompt_len, response_len, f"stage_b_{level.lower()}", level)

            w_sane, _, _ = caps_wlt_to_pairwise_scores(out_raw)
            if w_sane == "A" or w_sane == "a":
                winners_b.append(i)
                losers_b.append(j)
            elif w_sane == "B" or w_sane == "b":
                winners_b.append(j)
                losers_b.append(i)
            else:
                # Tie: keep both
                winners_b.append(i)
                winners_b.append(j)

        # Unpaired last candidate
        if len(active) % 2 == 1:
            winners_b.append(active[-1])

        # Trim to finalist_count
        if len(winners_b) > finalist_count:
            rng.shuffle(winners_b)
            overflow = winners_b[finalist_count:]
            losers_b.extend(overflow)
            winners_b = winners_b[:finalist_count]

        active = winners_b
        caps_metadata["stages"].append({
            "name": f"stage_b_{level.lower()}",
            "input_size": len(winners_b) + len(losers_b),
            "output_size": len(active),
            "comparisons": len(results),
        })

    # If evidence cascade is disabled, we may have more than finalist_count active.
    # Do a single round of E2 elimination to get down to finalist_count.
    losers_e2_elim = []  # Track losers for rescue when evidence cascade is disabled
    if not enable_evidence_cascade and len(active) > finalist_count:
        # Iteratively halve using E2 until at finalist_count
        while len(active) > finalist_count:
            level = "E2"
            pairs_with_tags = []
            for k in range(0, len(active) - 1, 2):
                i, j = active[k], active[k + 1]
                tag = f"|pair:{i}-{j}|sample:{sample_idx}|item:{data_idx}|caps:e2_elim"
                pairs_with_tags.append((i, j, tag, level))

            results = process_pairs_parallel(pairs_with_tags)

            winners = []
            for idx, result in enumerate(results):
                i, j = active[idx * 2], active[idx * 2 + 1]
                out_raw, raw_text, prompt_len, response_len = result

                if caps_e2_format == "v1_rating":
                    record_pair(i, j, out_raw, raw_text, prompt_len, response_len, "e2_elim", level)
                    w_sane, _, _ = _sanitize_pairwise_outcome(out_raw)
                else:
                    record_pair(i, j, out_raw, raw_text, prompt_len, response_len, "e2_elim", level)
                    w_sane, _, _ = caps_wlt_to_pairwise_scores(out_raw)

                if w_sane == "A":
                    winners.append(i)
                    losers_e2_elim.append(j)
                elif w_sane == "B":
                    winners.append(j)
                    losers_e2_elim.append(i)
                else:
                    winners.append(i)
                    winners.append(j)

            if len(active) % 2 == 1:
                winners.append(active[-1])

            if len(winners) > finalist_count:
                rng.shuffle(winners)
                overflow = winners[finalist_count:]
                losers_e2_elim.extend(overflow)
                winners = winners[:finalist_count]

            active = winners

    # =========================================================================
    # Step 4: Stage C — E2 finalist round-robin (full solution, strong judge)
    # =========================================================================
    level = "E2"
    finalist_pairs = [(active[i], active[j])
                      for i in range(len(active))
                      for j in range(i + 1, len(active))]

    pairs_with_tags = []
    for i, j in finalist_pairs:
        tag = f"|pair:{i}-{j}|sample:{sample_idx}|item:{data_idx}|caps:e2_finals"
        pairs_with_tags.append((i, j, tag, level))

    results = process_pairs_parallel(pairs_with_tags)

    for idx, result in enumerate(results):
        i, j = finalist_pairs[idx]
        out_raw, raw_text, prompt_len, response_len = result
        record_pair(i, j, out_raw, raw_text, prompt_len, response_len, "stage_c_e2", level)

    caps_metadata["stages"].append({
        "name": "stage_c_e2_finals",
        "input_size": len(active),
        "output_size": len(active),
        "comparisons": len(finalist_pairs),
    })

    # =========================================================================
    # Step 5: CAPS-R Rescue (optional)
    # =========================================================================
    all_losers_combined = list(set(losers_a + losers_b + losers_e2_elim))
    if rescue_enabled and all_losers_combined:
        # Find the weakest finalist and strongest eliminated candidate
        finalist_mus = [(idx, _mu(idx, wins, W)) for idx in active]
        finalist_mus.sort(key=lambda x: x[1])
        weakest_finalist_idx, weakest_mu = finalist_mus[0]

        # Gather all eliminated candidates
        all_losers = all_losers_combined
        loser_mus = [(idx, _mu(idx, wins, W)) for idx in all_losers]
        loser_mus.sort(key=lambda x: -x[1])

        if loser_mus:
            strongest_loser_idx, strongest_loser_mu = loser_mus[0]

            # Trigger rescue if margin is within threshold
            margin = weakest_mu - strongest_loser_mu
            if margin < rescue_margin:
                tag = f"|pair:{strongest_loser_idx}-{weakest_finalist_idx}|sample:{sample_idx}|item:{data_idx}|caps:rescue"
                rescue_pairs = [(strongest_loser_idx, weakest_finalist_idx, tag, "E2")]
                rescue_results = process_pairs_parallel(rescue_pairs)

                if rescue_results:
                    out_raw, raw_text, prompt_len, response_len = rescue_results[0]
                    record_pair(strongest_loser_idx, weakest_finalist_idx, out_raw, raw_text,
                               prompt_len, response_len, "rescue", "E2")

                    # Check if loser won the rescue
                    if caps_e2_format == "v1_rating":
                        w_sane, _, _ = _sanitize_pairwise_outcome(out_raw)
                    else:
                        w_sane, _, _ = caps_wlt_to_pairwise_scores(out_raw)

                    caps_metadata["rescue_triggered"] = True
                    caps_metadata["rescue_margin"] = margin
                    if w_sane == "A":
                        # Loser beats finalist: swap
                        active.remove(weakest_finalist_idx)
                        active.append(strongest_loser_idx)
                        caps_metadata["rescue_success"] = True
                    else:
                        caps_metadata["rescue_success"] = False
            else:
                caps_metadata["rescue_triggered"] = False
    else:
        caps_metadata["rescue_triggered"] = False

    # =========================================================================
    # Final ranking: sort all candidates by mu (finalists have real scores,
    # non-finalists may have partial scores from earlier stages)
    # =========================================================================
    order = sorted(
        range(n),
        key=lambda t: (-_mu(t, wins, W), -_avg_rating(t, rating_sum, rating_cnt))
    )

    caps_metadata["total_comparisons"] = used
    caps_metadata["finalist_indices"] = active

    return {
        "pairs": pair_details,
        "ranking": order,
        "mu": [_mu(i, wins, W) for i in range(n)],
        "avg_rating": [_avg_rating(i, rating_sum, rating_cnt) for i in range(n)],
        "wins": wins,
        "weights": W,
        "caps_metadata": caps_metadata,
    }
