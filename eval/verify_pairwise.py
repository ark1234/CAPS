# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
LLM-based verification of generated code solutions.
Loads data containing scores and responses, uses an LLM to verify correctness,
and computes verification accuracy and new pass@1 metrics.
"""
import numpy as np
import os
import json
import random
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from termcolor import colored
from transformers import AutoTokenizer
from eval.utils import (
    generate_with_api, load_client_and_dataset, load_data, save_data_to_shards,
    generate_cache_key, load_cache_entry, save_cache_entry, extract_code_solution
)
from eval.verify_utils import (
    compute_verification_metrics_multiple_samples, print_verification_results,
    create_pairwise_prompt, create_pairwise_math_prompt, _parse_pairwise_json,
    _sanitize_pairwise_outcome, _update_pairwise_aggregates, _mu, _avg_rating,
)
from eval.verify_caps import rank_caps
from eval.verify_utils_caps import (
    create_caps_e0_code_prompt, create_caps_e0_math_prompt,
    create_caps_e1_code_prompt, create_caps_e1_math_prompt,
    create_caps_e2_code_prompt, create_caps_e2_math_prompt,
    parse_caps_wlt,
)

os.environ['NCCL_DEBUG'] = 'WARN'
API_BASE = None  # Initialize with default value


def process_verification_sample(data_idx, data_item, config, tokenizer, client=None, model_name=None,
                               use_cache=True, cache_dir="./cache", api_base=None, num_verification_samples=None, seed=None):
    """
    Process a single verification sample using the API, generating n_samples verification results.
    
    Args:
        data_idx (int): Index of the current data point
        data_item (dict): Data item containing problem, responses, and scores
        config: Configuration object
        client: API client (if using external API)
        model_name (str): Model name to use
        use_cache (bool): Whether to use caching
        cache_dir (str): Cache directory
        
    Returns:
        tuple: (data_idx, generated_texts_list, verification_results_list, true_scores, metadata)
               metadata is a dict with keys:
                 - original_response_count: number of responses
                 - skip_reason: reason for skipping verification (if any)
                 - num_verification_calls: number of pairwise comparisons made
    """
    if model_name is None:
        model_name = "model"
    if api_base is None:
        api_base = API_BASE

    if data_idx == 0:
        print(colored(f"Sample verification item: {list(data_item.keys())}", "cyan"))

    # Track metadata for logging
    metadata = {
        "original_response_count": len(data_item["responses"]),
        "skip_reason": None,
        "num_verification_calls": 0,
    }

    # Extract problem and responses
    problem = data_item["problem"]
    responses = data_item["responses"]
    true_scores = data_item.get("scores", None)

    if true_scores is not None:
        if all(score == 1 for score in true_scores):
            if data_idx == 0:
                print(colored(f"All responses are correct. No need to verify.", "cyan"))
            skip_message = "All responses are correct. No need to verify."
            metadata["skip_reason"] = "all_correct"
            return data_idx, [skip_message] * config.data.n_samples, [0] * config.data.n_samples, true_scores, metadata
        if all(score == 0 for score in true_scores):
            if data_idx == 0:
                print(colored(f"All responses are incorrect. No need to verify.", "cyan"))
            skip_message = "All responses are incorrect. No need to verify."
            metadata["skip_reason"] = "all_incorrect"
            return data_idx, [skip_message] * config.data.n_samples, [0] * config.data.n_samples, true_scores, metadata
    
    # Extract code solutions from responses
    model_solutions = []
    fallback_res = "The response is not a valid solution."
    for response in responses:
        try:
            if config.data.get("math_mode", False):
                response = response.split('</think>')[-1].strip() if '</think>' in response else response.strip()
                response = response.split('</thinking>')[-1].strip() if '</thinking>' in response else response.strip()
                solution = response
            else:
                solution = extract_code_solution(response, code_only=config.verifier.code_only)
            model_solutions.append(solution)
        except Exception as e:
            print(colored(f"Error extracting solution from response: {e}", "yellow"))
            model_solutions.append(fallback_res)

    def judge_pair(problem_text: str, solA: str, solB: str, cache_tag: str):
        """Call the LLM to judge a pair. Returns (outcome_dict, raw_text, prompt_length)."""
        if config.data.get("math_mode", False):
            prompt = create_pairwise_math_prompt(problem_text, solA, solB)
        else:
            prompt = create_pairwise_prompt(problem_text, solA, solB)
        messages = [{"role": "user", "content": prompt}]
        
        # Calculate prompt length in tokens
        input_length = len(tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True))

        # Caching per-pair prompt
        # Use seed from parameter or fallback to config (seed_judge takes priority over seed)
        cache_seed = seed if seed is not None else config.rollout.get("seed_judge", config.rollout.get("seed", None))
        flexible_think = config.rollout.get("flexible_think", False)
        cache_key = generate_cache_key(
            prompt + str(config.data.output_path) + cache_tag,
            "api_base",
            model_name or "model",
            config.rollout.temperature,
            config.rollout.response_length,
            top_p=config.rollout.top_p,
            top_k=config.rollout.top_k,
            count=0,
            seed=cache_seed,
            n_samples=config.data.n_samples,
            flexible_think=flexible_think,
        )
        if use_cache:
            cached_result = None
            if config.rollout.load_cache:
                cached_result = load_cache_entry(cache_key, cache_dir)
            if cached_result is not None:
                print(colored(f"Judge Pairwise Cache hit! Returning cached result for key: {cache_key[:16]}...", "green"))
                try:
                    outcome = _parse_pairwise_json(cached_result)
                    cached_response_length = len(tokenizer.encode(cached_result)) if cached_result else 0
                    return outcome, cached_result, input_length, cached_response_length
                except Exception:
                    pass  # fallthrough to re-query if cached unparsable

        # Make API call for verification
        max_tokens = max(32, config.rollout.response_length - input_length)
        if client is not None:
            completion_kwargs = {
                "model": model_name,
                "messages": messages,
                "stream": False,
                "temperature": config.rollout.temperature,
                "max_tokens": max_tokens,
            }
            if config.model.use_gptoss:
                completion_kwargs["reasoning_effort"] = config.rollout.reasoning_effort
            response = client.chat.completions.create(**completion_kwargs)
        else:
            flexible_think = config.rollout.get("flexible_think", False)
            response = generate_with_api(config, messages, api_base, model_name, flexible_think=flexible_think)
        generated_text = response.choices[0].message.content
        if config.model.get("use_gptoss", False):
            reasoning_text = response.choices[0].message.reasoning_content
            generated_text = f"<think>{reasoning_text}</think>\n{generated_text}"

        # Parse strict JSON (be robust to minor formatting)
        try:
            outcome = _parse_pairwise_json(generated_text)
        except Exception as e:
            print(colored(f"Pairwise JSON parse failed: {str(e)}. Using tie fallback.", "yellow"))
            outcome = {"winner": "tie", "rating_A": 5, "rating_B": 5}

        if use_cache:
            save_cache_entry(cache_key, generated_text, cache_dir)
        
        # Calculate response token length before any truncation
        response_length = len(tokenizer.encode(generated_text)) if generated_text else 0

        return outcome, generated_text, input_length, response_length

    def judge_pair_caps(problem_text: str, evidence_A: str, evidence_B: str, level: str, cache_tag: str):
        """
        CAPS judge: compare two candidates at a given evidence level using W/L/Tie output format.
        Returns (wlt_dict, raw_text, prompt_length, response_length).
        """
        math_mode = config.data.get("math_mode", False)

        if level == "E0":
            prompt = create_caps_e0_math_prompt(problem_text, evidence_A, evidence_B) if math_mode \
                else create_caps_e0_code_prompt(problem_text, evidence_A, evidence_B)
        elif level == "E1":
            prompt = create_caps_e1_math_prompt(problem_text, evidence_A, evidence_B) if math_mode \
                else create_caps_e1_code_prompt(problem_text, evidence_A, evidence_B)
        elif level == "E2":
            prompt = create_caps_e2_math_prompt(problem_text, evidence_A, evidence_B) if math_mode \
                else create_caps_e2_code_prompt(problem_text, evidence_A, evidence_B)
        else:
            raise ValueError(f"Unknown CAPS evidence level: {level}")

        messages = [{"role": "user", "content": prompt}]
        input_length = len(tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True))

        cache_seed = seed if seed is not None else config.rollout.get("seed_judge", config.rollout.get("seed", None))
        flexible_think = config.rollout.get("flexible_think", False)
        cache_key = generate_cache_key(
            prompt + str(config.data.output_path) + cache_tag + f"|caps_level:{level}",
            "api_base",
            model_name or "model",
            config.rollout.temperature,
            config.rollout.response_length,
            top_p=config.rollout.top_p,
            top_k=config.rollout.top_k,
            count=0,
            seed=cache_seed,
            n_samples=config.data.n_samples,
            flexible_think=flexible_think,
        )
        if use_cache:
            cached_result = None
            if config.rollout.load_cache:
                cached_result = load_cache_entry(cache_key, cache_dir)
            if cached_result is not None:
                try:
                    wlt = parse_caps_wlt(cached_result)
                    cached_response_length = len(tokenizer.encode(cached_result)) if cached_result else 0
                    return wlt, cached_result, input_length, cached_response_length
                except Exception:
                    pass

        max_tokens = max(32, config.rollout.response_length - input_length)
        if client is not None:
            completion_kwargs = {
                "model": model_name,
                "messages": messages,
                "stream": False,
                "temperature": config.rollout.temperature,
                "max_tokens": max_tokens,
            }
            if config.model.use_gptoss:
                completion_kwargs["reasoning_effort"] = config.rollout.reasoning_effort
            response = client.chat.completions.create(**completion_kwargs)
        else:
            response = generate_with_api(config, messages, api_base, model_name, flexible_think=flexible_think)
        generated_text = response.choices[0].message.content
        if config.model.get("use_gptoss", False):
            reasoning_text = response.choices[0].message.reasoning_content
            generated_text = f"<think>{reasoning_text}</think>\n{generated_text}"

        try:
            wlt = parse_caps_wlt(generated_text)
        except Exception as e:
            print(colored(f"CAPS W/L/T parse failed: {str(e)}. Using TIE fallback.", "yellow"))
            wlt = {"winner": "TIE", "confidence": "LOW"}

        if use_cache:
            save_cache_entry(cache_key, generated_text, cache_dir)

        response_length = len(tokenizer.encode(generated_text)) if generated_text else 0
        return wlt, generated_text, input_length, response_length

    def rank_random(problem_text: str, solutions: list, sample_idx: int, data_idx: int,
                    budget: int, seed: int = 0):
        """
        Random baseline: randomly pick `budget` pairs and run them all in parallel.
        Returns a report similar to rank_swiss including pairs and ranking.
        """
        n = len(solutions)
        if n < 2:
            return {
                "pairs": [],
                "ranking": list(range(n)),
                "mu": [0.5] * n,
                "avg_rating": [5.0] * n,
                "wins": [0.0] * n,
                "weights": [0.0] * n,
            }

        rng = random.Random(seed)
        wins = [0.0] * n
        W = [0.0] * n
        rating_sum = [0] * n
        rating_cnt = [0] * n
        pair_details = []
        tau = config.verifier.get("tau", 0.1)

        # Generate all possible pairs
        all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

        # Randomly select up to `budget` pairs
        rng.shuffle(all_pairs)
        pairs_to_judge = all_pairs[:budget]

        if not pairs_to_judge:
            order = list(range(n))
            return {
                "pairs": [],
                "ranking": order,
                "mu": [0.5] * n,
                "avg_rating": [5.0] * n,
                "wins": wins,
                "weights": W,
            }

        # Prepare all pairs for parallel execution
        pairs_with_tags = [(i, j, f"|pair:{i}-{j}|sample:{sample_idx}|item:{data_idx}|random")
                          for i, j in pairs_to_judge]

        # Process all pairs in parallel (single batch)
        results = []
        if pairs_with_tags:
            results_raw = [None] * len(pairs_with_tags)
            with ThreadPoolExecutor(max_workers=len(pairs_with_tags)) as executor:
                futures = {executor.submit(judge_pair, problem_text, solutions[i], solutions[j], tag): idx
                          for idx, (i, j, tag) in enumerate(pairs_with_tags)}
                for future in as_completed(futures):
                    idx = futures[future]
                    out_raw, raw_text, prompt_len, response_len = future.result()
                    i, j, tag = pairs_with_tags[idx]
                    results_raw[idx] = (i, j, out_raw, raw_text, prompt_len, response_len)
            results = results_raw

        # Process results
        for i, j, out_raw, raw_text, prompt_len, response_len in results:
            w_sane, rA, rB = _sanitize_pairwise_outcome(out_raw)
            _update_pairwise_aggregates(i, j, w_sane, rA, rB, wins, W, rating_sum, rating_cnt, tau=tau)
            pair_details.append({
                "i": i, "j": j,
                "raw": out_raw,
                "sanitized": {"winner": w_sane, "rating_A": rA, "rating_B": rB},
                "raw_text": raw_text[:2000],
                "prompt_length": prompt_len,
                "response_length": response_len,
            })

        # Compute final ranking
        order = sorted(
            range(n),
            key=lambda t: (-_mu(t, wins, W), -_avg_rating(t, rating_sum, rating_cnt))
        )

        return {
            "pairs": pair_details,
            "ranking": order,
            "mu": [_mu(i, wins, W) for i in range(n)],
            "avg_rating": [_avg_rating(i, rating_sum, rating_cnt) for i in range(n)],
            "wins": wins,
            "weights": W,
        }

    def rank_swiss_parallel(problem_text: str, solutions: list, sample_idx: int, data_idx: int,
                            budget: int, seed: int = 0, max_window: int = None):
        """
        Swiss-parallel: Run ALL pairs in parallel upfront, then apply swiss algorithm
        using pre-computed results (no additional LLM calls during algorithm execution).
        """
        n = len(solutions)
        if n < 2:
            return {
                "pairs": [],
                "ranking": list(range(n)),
                "mu": [0.5] * n,
                "avg_rating": [5.0] * n,
                "wins": [0.0] * n,
                "weights": [0.0] * n,
            }

        rng = random.Random(seed)
        tau = config.verifier.get("tau", 0.1)
        rr_thresh = config.verifier.round_robin_threshold
        min_degree = config.verifier.min_degree

        # Step 1: Run ALL pairs in parallel upfront
        all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        pairs_with_tags = [(i, j, f"|pair:{i}-{j}|sample:{sample_idx}|item:{data_idx}|swiss_parallel")
                          for i, j in all_pairs]

        # Execute all pairs in parallel
        precomputed = {}  # (i, j) -> (out_raw, raw_text, prompt_len, response_len)
        all_results = []
        if pairs_with_tags:
            results_raw = [None] * len(pairs_with_tags)
            with ThreadPoolExecutor(max_workers=len(pairs_with_tags)) as executor:
                futures = {executor.submit(judge_pair, problem_text, solutions[i], solutions[j], tag): idx
                          for idx, (i, j, tag) in enumerate(pairs_with_tags)}
                for future in as_completed(futures):
                    idx = futures[future]
                    out_raw, raw_text, prompt_len, response_len = future.result()
                    i, j, tag = pairs_with_tags[idx]
                    results_raw[idx] = (i, j, out_raw, raw_text, prompt_len, response_len)
            all_results = results_raw
            # Store in lookup dict (both directions for easy access)
            for i, j, out_raw, raw_text, prompt_len, response_len in all_results:
                precomputed[(i, j)] = (out_raw, raw_text, prompt_len, response_len)
                precomputed[(j, i)] = (out_raw, raw_text, prompt_len, response_len)  # symmetric

        # Step 2: Apply swiss algorithm using precomputed results
        wins = [0.0] * n
        W = [0.0] * n
        rating_sum = [0] * n
        rating_cnt = [0] * n
        counts = [[0] * n for _ in range(n)]
        pair_details = []
        used = 0

        def use_precomputed_pair(i, j):
            """Look up precomputed result and update aggregates."""
            nonlocal used
            if (i, j) not in precomputed:
                return  # Should not happen, but safety check
            out_raw, raw_text, prompt_len, response_len = precomputed[(i, j)]
            w_sane, rA, rB = _sanitize_pairwise_outcome(out_raw)
            _update_pairwise_aggregates(i, j, w_sane, rA, rB, wins, W, rating_sum, rating_cnt, tau=tau)
            counts[i][j] += 1
            counts[j][i] += 1
            pair_details.append({
                "i": i, "j": j,
                "raw": out_raw,
                "sanitized": {"winner": w_sane, "rating_A": rA, "rating_B": rB},
                "raw_text": raw_text[:2000],
                "prompt_length": prompt_len,
                "response_length": response_len,
            })
            used += 1

        # Round-robin for small n (same logic as rank_swiss but using precomputed)
        if n <= rr_thresh and n > 1:
            pairs_shuffled = all_pairs.copy()
            rng.shuffle(pairs_shuffled)
            for i, j in pairs_shuffled[:budget]:
                use_precomputed_pair(i, j)
            order = sorted(
                range(n),
                key=lambda t: (-_mu(t, wins, W), -_avg_rating(t, rating_sum, rating_cnt))
            )
            return {
                "pairs": pair_details,
                "ranking": order,
                "mu": [_mu(i, wins, W) for i in range(n)],
                "avg_rating": [_avg_rating(i, rating_sum, rating_cnt) for i in range(n)],
                "wins": wins,
                "weights": W,

            }

        # Round 0 (connectivity)
        idx = list(range(n))
        rng.shuffle(idx)
        pairs = [(idx[k], idx[k + 1]) for k in range(0, n - 1, 2)]
        for i, j in pairs[:budget - used]:
            use_precomputed_pair(i, j)

        # Ensure minimum coverage (degree >= min_degree)
        def compute_mu_list():
            return [_mu(i, wins, W) for i in range(n)]
        mu_list = compute_mu_list()
        degrees = [sum(1 for jj in range(n) if counts[ii][jj] > 0) for ii in range(n)]

        while used < budget and any(d < min_degree for d in degrees):
            needers = [ii for ii in range(n) if degrees[ii] < min_degree]
            if not needers:
                break
            needers.sort(key=lambda ii: degrees[ii])

            for i in needers:
                if used >= budget:
                    break
                candidates = [jj for jj in range(n) if jj != i and counts[i][jj] == 0]
                if not candidates:
                    degrees[i] = min_degree
                    continue
                j = min(candidates, key=lambda jj: (abs(mu_list[i] - mu_list[jj]), degrees[jj]))
                use_precomputed_pair(i, j)
                degrees[i] += 1
                degrees[j] += 1
            mu_list = compute_mu_list()

        if used >= budget or n <= 2:
            order = sorted(
                range(n),
                key=lambda t: (-_mu(t, wins, W), -_avg_rating(t, rating_sum, rating_cnt))
            )
            return {
                "pairs": pair_details,
                "ranking": order,
                "mu": [_mu(i, wins, W) for i in range(n)],
                "avg_rating": [_avg_rating(i, rating_sum, rating_cnt) for i in range(n)],
                "wins": wins,
                "weights": W,

            }

        # Swiss rounds
        while used < budget:
            order = sorted(
                range(n),
                key=lambda t: (-_mu(t, wins, W), -_avg_rating(t, rating_sum, rating_cnt))
            )
            mu_list = [_mu(i, wins, W) for i in range(n)]
            used_in_round = set()
            pairs = []

            if max_window is None:
                max_window = n
            k = 0
            while k < n:
                i = order[k]
                if i in used_in_round:
                    k += 1
                    continue
                candidates = []
                for t in range(k + 1, min(k + 1 + max_window, n)):
                    j = order[t]
                    if j in used_in_round:
                        continue
                    score = (
                        0 if counts[i][j] == 0 else 1,
                        abs(mu_list[i] - mu_list[j]),
                        counts[i][j]
                    )
                    candidates.append((score, j))
                if candidates:
                    candidates.sort(key=lambda x: x[0])
                    j = candidates[0][1]
                    pairs.append((i, j))
                    used_in_round.add(i)
                    used_in_round.add(j)
                k += 1

            if not pairs:
                break
            for i, j in pairs[:budget - used]:
                use_precomputed_pair(i, j)

        order = sorted(
            range(n),
            key=lambda t: (-_mu(t, wins, W), -_avg_rating(t, rating_sum, rating_cnt))
        )
        return {
            "pairs": pair_details,
            "ranking": order,
            "mu": [_mu(i, wins, W) for i in range(n)],
            "avg_rating": [_avg_rating(i, rating_sum, rating_cnt) for i in range(n)],
            "wins": wins,
            "weights": W,

        }

    def rank_swiss(problem_text: str, solutions: list, sample_idx: int, data_idx: int,
                   budget: int, seed: int = 0, max_window: int = None):
        """
        Swiss-style ranking with a limited budget of judge calls - PARALLELIZED.
        Returns a report similar to the single-round method including pairs and ranking.
        """
        n = len(solutions)
        rng = random.Random(seed)
        wins = [0.0] * n
        W = [0.0] * n
        rating_sum = [0] * n
        rating_cnt = [0] * n
        counts = [[0] * n for _ in range(n)]
        pair_details = []
        used = 0

        coverage_strategy = config.verifier.coverage_strategy
        rr_thresh = config.verifier.round_robin_threshold
        min_degree = config.verifier.min_degree
        tau = config.verifier.get("tau", 0.1)

        def judge_pair_wrapper(i, j, cache_tag):
            """Wrapper for parallel execution. Returns (i, j, out_raw, raw_text, prompt_len, response_len)."""
            out_raw, raw_text, prompt_len, response_len = judge_pair(problem_text, solutions[i], solutions[j], cache_tag)
            return i, j, out_raw, raw_text, prompt_len, response_len

        def process_pairs_parallel(pairs_with_tags):
            """Process a batch of pairs in parallel. Returns list of results in order."""
            if not pairs_with_tags:
                return []
            results = [None] * len(pairs_with_tags)
            with ThreadPoolExecutor(max_workers=len(pairs_with_tags)) as executor:
                futures = {executor.submit(judge_pair_wrapper, i, j, tag): idx
                          for idx, (i, j, tag) in enumerate(pairs_with_tags)}
                for future in as_completed(futures):
                    idx = futures[future]
                    results[idx] = future.result()
            return results

        # Small-n round-robin: compare all pairs (within budget) - PARALLELIZED
        if coverage_strategy == "round_robin" or (coverage_strategy == "auto" and n <= rr_thresh and n > 1):
            all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
            rng.shuffle(all_pairs)
            # Limit to budget and prepare for parallel execution
            pairs_to_judge = all_pairs[:budget]
            pairs_with_tags = [(i, j, f"|pair:{i}-{j}|sample:{sample_idx}|item:{data_idx}|rr")
                              for i, j in pairs_to_judge]

            results = process_pairs_parallel(pairs_with_tags)

            for i, j, out_raw, raw_text, prompt_len, response_len in results:
                w_sane, rA, rB = _sanitize_pairwise_outcome(out_raw)
                _update_pairwise_aggregates(i, j, w_sane, rA, rB, wins, W, rating_sum, rating_cnt, tau=tau)
                counts[i][j] += 1
                counts[j][i] += 1
                pair_details.append({
                    "i": i, "j": j,
                    "raw": out_raw,
                    "sanitized": {"winner": w_sane, "rating_A": rA, "rating_B": rB},
                    "raw_text": raw_text[:2000],
                    "prompt_length": prompt_len,
                    "response_length": response_len,
                })
                used += 1
            order = sorted(
                range(n),
                key=lambda t: (-_mu(t, wins, W), -_avg_rating(t, rating_sum, rating_cnt))
            )
            return {
                "pairs": pair_details,
                "ranking": order,
                "mu": [_mu(i, wins, W) for i in range(n)],
                "avg_rating": [_avg_rating(i, rating_sum, rating_cnt) for i in range(n)],
                "wins": wins,
                "weights": W,

            }

        # Round 0 (connectivity) - also used for coverage_strategy == "none" - PARALLELIZED
        idx = list(range(n))
        rng.shuffle(idx)
        
        # For "none" strategy, ensure we pair everyone once (including odd case) -- tournament first round, pair 2 without overlap
        if coverage_strategy == "none":
            pairs = [(idx[k], idx[k + 1]) for k in range(0, n - 1, 2)]
            if n % 2 == 1 and n > 1:
                pairs.append((idx[-1], idx[-2]))
            cache_suffix = ""
        else:
            pairs = [(idx[k], idx[k + 1]) for k in range(0, n - 1, 2)]
            cache_suffix = "|swiss:r0"
        
        # Limit to budget and prepare for parallel execution
        pairs_to_judge = pairs[:budget - used]
        pairs_with_tags = [(i, j, f"|pair:{i}-{j}|sample:{sample_idx}|item:{data_idx}{cache_suffix}")
                          for i, j in pairs_to_judge]

        results = process_pairs_parallel(pairs_with_tags)

        for i, j, out_raw, raw_text, prompt_len, response_len in results:
            w_sane, rA, rB = _sanitize_pairwise_outcome(out_raw)
            _update_pairwise_aggregates(i, j, w_sane, rA, rB, wins, W, rating_sum, rating_cnt, tau=tau)
            counts[i][j] += 1
            counts[j][i] += 1
            pair_details.append({
                "i": i, "j": j,
                "raw": out_raw,
                "sanitized": {"winner": w_sane, "rating_A": rA, "rating_B": rB},
                "raw_text": raw_text[:2000],
                "prompt_length": prompt_len,
                "response_length": response_len,
            })
            used += 1

        # For "none" strategy, return after Round 0
        if coverage_strategy == "none":
            order = sorted(
                range(n),
                key=lambda t: (-_mu(t, wins, W), -_avg_rating(t, rating_sum, rating_cnt))
            )
            return {
                "pairs": pair_details,
                "ranking": order,
                "mu": [_mu(i, wins, W) for i in range(n)],
                "avg_rating": [_avg_rating(i, rating_sum, rating_cnt) for i in range(n)],
                "wins": wins,
                "weights": W,

            }

        # Ensure minimum coverage (degree >= min_degree) when n is larger - PARALLELIZED
        if coverage_strategy in ("min_degree", "auto"):
            def compute_mu_list():
                return [_mu(i, wins, W) for i in range(n)]
            mu_list = compute_mu_list()
            degrees = [sum(1 for jj in range(n) if counts[ii][jj] > 0) for ii in range(n)]
            if min_degree == 1:
                assert not any(d < min_degree for d in degrees), "no item should have degree < 1 after round 0"

            # Greedily add pairs to lift low-degree items up to min_degree - BATCHED
            while used < budget and any(d < min_degree for d in degrees):
                # Collect non-overlapping pairs for this batch
                needers = [ii for ii in range(n) if degrees[ii] < min_degree]
                if not needers:
                    break
                
                # Sort needers by degree (lowest first) to prioritize
                needers.sort(key=lambda ii: degrees[ii])
                
                # Greedily select non-overlapping pairs
                batch_pairs = []
                used_in_batch = set()
                for i in needers:
                    if i in used_in_batch:
                        continue
                    if used + len(batch_pairs) >= budget:
                        break
                    candidates = [jj for jj in range(n) if jj != i and jj not in used_in_batch and counts[i][jj] == 0]
                    if not candidates:
                        degrees[i] = min_degree  # Mark as satisfied if no candidates
                        continue
                    # Choose closest in mu; tie-breaker by candidate degree (lower first)
                    j = min(candidates, key=lambda jj: (abs(mu_list[i] - mu_list[jj]), degrees[jj]))
                    batch_pairs.append((i, j))
                    used_in_batch.add(i)
                    used_in_batch.add(j)
                
                if not batch_pairs:
                    break
                
                # Process batch in parallel
                pairs_with_tags = [(i, j, f"|pair:{i}-{j}|sample:{sample_idx}|item:{data_idx}|cov:deg2")
                                  for i, j in batch_pairs]
                results = process_pairs_parallel(pairs_with_tags)
    

                for i, j, out_raw, raw_text, prompt_len, response_len in results:
                    w_sane, rA, rB = _sanitize_pairwise_outcome(out_raw)
                    _update_pairwise_aggregates(i, j, w_sane, rA, rB, wins, W, rating_sum, rating_cnt, tau=tau)
                    counts[i][j] += 1
                    counts[j][i] += 1
                    pair_details.append({
                        "i": i, "j": j,
                        "raw": out_raw,
                        "sanitized": {"winner": w_sane, "rating_A": rA, "rating_B": rB},
                        "raw_text": raw_text[:2000],
                        "prompt_length": prompt_len,
                        "response_length": response_len,
                    })
                    used += 1
                    degrees[i] += 1
                    degrees[j] += 1

                # Update mu after batch
                mu_list = compute_mu_list()

        if used >= budget or n <= 2:
            order = sorted(
                range(n),
                key=lambda t: (-_mu(t, wins, W), -_avg_rating(t, rating_sum, rating_cnt))
            )
            return {
                "pairs": pair_details,
                "ranking": order,
                "mu": [_mu(i, wins, W) for i in range(n)],
                "avg_rating": [_avg_rating(i, rating_sum, rating_cnt) for i in range(n)],
                "wins": wins,
                "weights": W,

            }

        # Swiss rounds with uncertainty-aware neighbor pairing
        while used < budget:
            order = sorted(
                range(n),
                key=lambda t: (-_mu(t, wins, W), -_avg_rating(t, rating_sum, rating_cnt))
            )

            mu_list = [_mu(i, wins, W) for i in range(n)]
            used_in_round = set()
            pairs = []

            # Greedily pair items with the smallest |mu_i - mu_j|, preferring unseen pairs
            # Limit candidate window to keep O(n)–O(n log n) behavior
            if max_window is None:
                max_window = n  # Default to n for backward compatibility
            k = 0
            while k < n:
                i = order[k]
                if i in used_in_round:
                    k += 1
                    continue
                # collect candidates ahead in the order within a small window
                candidates = []
                for t in range(k + 1, min(k + 1 + max_window, n)):
                    j = order[t]
                    if j in used_in_round:
                        continue
                    # scoring tuple: prefer unseen pairs, then smaller mu gap, then fewer prior comparisons
                    score = (
                        0 if counts[i][j] == 0 else 1,
                        abs(mu_list[i] - mu_list[j]),
                        counts[i][j]
                    )
                    candidates.append((score, j))

                if candidates:
                    candidates.sort(key=lambda x: x[0])
                    j = candidates[0][1]
                    pairs.append((i, j))
                    used_in_round.add(i)
                    used_in_round.add(j)
                # advance to next unpaired index
                k += 1

            # Parallelize Swiss round pairs
            pairs_to_judge = pairs[:budget - used]
            if not pairs_to_judge:
                break  # No more pairs can be formed, exit Swiss rounds
            pairs_with_tags = [(i, j, f"|pair:{i}-{j}|sample:{sample_idx}|item:{data_idx}|swiss:sr")
                              for i, j in pairs_to_judge]

            results = process_pairs_parallel(pairs_with_tags)

            for i, j, out_raw, raw_text, prompt_len, response_len in results:
                w_sane, rA, rB = _sanitize_pairwise_outcome(out_raw)
                _update_pairwise_aggregates(i, j, w_sane, rA, rB, wins, W, rating_sum, rating_cnt, tau=tau)
                counts[i][j] += 1
                counts[j][i] += 1
                pair_details.append({
                    "i": i, "j": j,
                    "raw": out_raw,
                    "sanitized": {"winner": w_sane, "rating_A": rA, "rating_B": rB},
                    "raw_text": raw_text[:2000],
                    "prompt_length": prompt_len,
                    "response_length": response_len,
                })
                used += 1

        order = sorted(
            range(n),
            key=lambda t: (-_mu(t, wins, W), -_avg_rating(t, rating_sum, rating_cnt))
        )
        return {
            "pairs": pair_details,
            "ranking": order,
            "mu": [_mu(i, wins, W) for i in range(n)],
            "avg_rating": [_avg_rating(i, rating_sum, rating_cnt) for i in range(n)],
            "wins": wins,
            "weights": W,

        }

    # Generate multiple verification samples (each with its own pairing shuffle)
    generated_texts_list = []  # per sample: store details of pairs and ranking
    verification_results_list = []  # per sample: best index

    # Index mapping: use all solutions as-is
    orig_idx = list(range(len(model_solutions)))
    model_solutions_filtered = model_solutions

    n_for_budget = len(model_solutions)  # budget scales with original candidate count
    n = len(model_solutions_filtered)    # ranking operates on filtered solutions

    # Determine how many verification samples to run. Default to config.data.n_samples
    k = num_verification_samples if num_verification_samples is not None else config.data.n_samples

    # Handle degenerate cases gracefully
    if n == 0:
        generated_texts_list = [{"pairs": [], "ranking": []} for _ in range(k)]
        verification_results_list = [-1] * k
        metadata["skip_reason"] = "no_valid_solutions"
        metadata["num_verification_calls"] = 0
        return data_idx, generated_texts_list, verification_results_list, true_scores, metadata

    elif n == 1:
        only_original = orig_idx[0]
        generated_texts_list = [{"pairs": [], "ranking": [only_original]} for _ in range(k)]
        verification_results_list = [only_original] * k
        metadata["skip_reason"] = "only_one_solution"
        metadata["num_verification_calls"] = 0
        return data_idx, generated_texts_list, verification_results_list, true_scores, metadata

    else:
        total_verification_calls = 0
        coverage_strategy = config.verifier.coverage_strategy
        for sample_idx in range(k):
            try:
                swiss_seed = sample_idx
                swiss_budget = max(
                    n_for_budget,
                    int(config.verifier.swiss_budget_multiplier * n_for_budget),
                )

                max_window = config.verifier.get("max_window", None)

                # Select ranking algorithm based on coverage_strategy
                if coverage_strategy in ("caps", "caps_xf", "caps_r"):
                    report = rank_caps(
                        problem,
                        model_solutions_filtered,
                        sample_idx,
                        data_idx,
                        config=config,
                        judge_pair_fn=judge_pair,
                        judge_pair_caps_fn=judge_pair_caps,
                        tokenizer=tokenizer,
                        seed=swiss_seed,
                    )
                elif coverage_strategy == "random":
                    report = rank_random(
                        problem,
                        model_solutions_filtered,
                        sample_idx,
                        data_idx,
                        budget=swiss_budget,
                        seed=swiss_seed,
                    )
                elif coverage_strategy == "swiss_parallel":
                    report = rank_swiss_parallel(
                        problem,
                        model_solutions_filtered,
                        sample_idx,
                        data_idx,
                        budget=swiss_budget,
                        seed=swiss_seed,
                        max_window=max_window,
                    )
                else:
                    report = rank_swiss(
                        problem,
                        model_solutions_filtered,
                        sample_idx,
                        data_idx,
                        budget=swiss_budget,
                        seed=swiss_seed,
                        max_window=max_window,
                    )

                # Track verification calls from this report
                num_pairs_in_report = len(report.get("pairs", []))
                total_verification_calls += num_pairs_in_report

                # ---- Map ranking from filtered -> original index space ----
                order_filtered = report.get("ranking", list(range(n)))
                order_original = [orig_idx[i] for i in order_filtered if 0 <= i < n]
                best_original_idx = order_original[0] if order_original else -1

                # ---- Map pairs from filtered -> original index space ----
                pairs = report.get("pairs", [])
                pairs_original = []
                for p in pairs:
                    if not isinstance(p, dict):
                        pairs_original.append(p)
                        continue
                    i_f = p.get("i", None)
                    j_f = p.get("j", None)
                    if isinstance(i_f, int) and 0 <= i_f < n:
                        p["i"] = orig_idx[i_f]
                    if isinstance(j_f, int) and 0 <= j_f < n:
                        p["j"] = orig_idx[j_f]
                    pairs_original.append(p)

                # ---- Map mu values from filtered to original index space ----
                mu_filtered = report.get("mu", [])
                mu_by_original_idx = {}
                for j, mu_val in enumerate(mu_filtered):
                    if j < len(orig_idx):
                        mu_by_original_idx[orig_idx[j]] = mu_val
                report["mu_by_original_idx"] = mu_by_original_idx

                # ---- Append the COMPLETE report (but in original index space) ----
                report["ranking"] = order_original
                report["pairs"] = pairs_original

                generated_texts_list.append(report)
                verification_results_list.append(best_original_idx)

            except Exception as e:
                print(colored(
                    f"Error in pairwise verification for sample {data_idx}, attempt {sample_idx}: {str(e)}",
                    "red"
                ))
                generated_texts_list.append({"error": str(e)})
                verification_results_list.append(-1)

        metadata["num_verification_calls"] = total_verification_calls
    return data_idx, generated_texts_list, verification_results_list, true_scores, metadata