"""
LLM-based pointwise verification of generated solutions.
Scores each solution independently (1-10) and selects the highest-scored one.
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
    create_pointwise_prompt, create_pointwise_math_prompt, _parse_pointwise_json,
)

os.environ['NCCL_DEBUG'] = 'WARN'
API_BASE = None  # Initialize with default value


def process_verification_sample(data_idx, data_item, config, tokenizer, client=None, model_name=None,
                               use_cache=True, cache_dir="./cache", api_base=None, seed=None):
    """
    Process a single verification sample using pointwise scoring.

    Scores each solution independently (1-10) and returns the best-scoring one.

    Args:
        data_idx (int): Index of the current data point
        data_item (dict): Data item containing problem, responses, and optionally scores
        config: Configuration object
        tokenizer: Tokenizer for token counting
        client: API client (if using external API)
        model_name (str): Model name to use
        use_cache (bool): Whether to use caching
        cache_dir (str): Cache directory
        api_base (str): API base URL
        seed (int, optional): Random seed for reproducibility

    Returns:
        tuple: (data_idx, generated_texts_list, verification_results_list, true_scores, metadata)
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
            metadata["skip_reason"] = "all_correct"
            return data_idx, ["All responses are correct."], [0], true_scores, metadata
        if all(score == 0 for score in true_scores):
            metadata["skip_reason"] = "all_incorrect"
            return data_idx, ["All responses are incorrect."], [0], true_scores, metadata

    # Extract solutions from responses (code or math)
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

    n = len(model_solutions)

    def judge_single_response(problem_text: str, sol: str, cache_tag: str, solution_idx: int):
        """Call the LLM to judge a single response. Returns (outcome_dict, raw_text, prompt_length, response_length)."""
        math_mode = config.data.get("math_mode", False)
        if math_mode:
            prompt = create_pointwise_math_prompt(problem_text, sol)
        else:
            prompt = create_pointwise_prompt(problem_text, sol)
        messages = [{"role": "user", "content": prompt}]

        # Calculate prompt length in tokens
        input_length = len(tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True))

        # Caching per-solution prompt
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
                print(colored(f"Judge Pointwise Cache hit! Returning cached result for key: {cache_key[:16]}...", "green"))
                try:
                    outcome = _parse_pointwise_json(cached_result)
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

        # Parse rating
        try:
            outcome = _parse_pointwise_json(generated_text)
        except Exception as e:
            print(colored(f"Pointwise JSON parse failed: {str(e)}. Using neutral score fallback.", "yellow"))
            outcome = {"score": 5}

        if use_cache:
            save_cache_entry(cache_key, generated_text, cache_dir)

        response_length = len(tokenizer.encode(generated_text)) if generated_text else 0
        return outcome, generated_text, input_length, response_length

    def rank_pointwise_n_responses(problem_text: str, solutions: list, data_idx: int):
        """Score all solutions individually and rank by score - PARALLELIZED."""
        n = len(solutions)
        pointwise_scores = [0.0] * n
        response_details = [None] * n

        def judge_solution(i, soln):
            cache_tag = f"|solution:{i}|item:{data_idx}|pointwise"
            out_raw, raw_text, prompt_len, response_len = judge_single_response(problem_text, soln, cache_tag, i)
            return i, out_raw, raw_text, prompt_len, response_len

        # Parallelize judge calls
        with ThreadPoolExecutor(max_workers=n) as executor:
            futures = [executor.submit(judge_solution, i, soln) for i, soln in enumerate(solutions)]
            for future in as_completed(futures):
                i, out_raw, raw_text, prompt_len, response_len = future.result()
                score = out_raw.get("score", 1)
                pointwise_scores[i] = score
                response_details[i] = {
                    "raw": out_raw,
                    "raw_text": raw_text[:2000],
                    "prompt_length": prompt_len,
                    "response_length": response_len,
                }

        order = sorted(range(n), key=lambda t: -pointwise_scores[t])

        return {
            "ranking": order,
            "scores": pointwise_scores,
            "response_details": response_details,
            "num_calls": n,
        }

    # Handle degenerate cases
    if n == 0:
        generated_texts_list = [{"ranking": [], "response_details": []}]
        verification_results_list = [-1]
        metadata["skip_reason"] = "no_valid_solutions"
        return data_idx, generated_texts_list, verification_results_list, true_scores, metadata

    if n == 1:
        generated_texts_list = [{"ranking": [0], "response_details": []}]
        verification_results_list = [0]
        metadata["skip_reason"] = "only_one_solution"
        return data_idx, generated_texts_list, verification_results_list, true_scores, metadata

    try:
        report = rank_pointwise_n_responses(problem, model_solutions, data_idx)

        metadata["num_verification_calls"] = report.get("num_calls", 0)

        order = report.get("ranking", list(range(n)))
        best_idx = order[0] if order else -1

        generated_texts_list = [report]
        verification_results_list = [best_idx]

    except Exception as e:
        print(colored(f"Error in pointwise verification for sample {data_idx}: {str(e)}", "red"))
        generated_texts_list = [{"error": str(e)}]
        verification_results_list = [-1]

    return data_idx, generated_texts_list, verification_results_list, true_scores, metadata
