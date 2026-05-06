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
Generate responses given a dataset of prompts
"""
import numpy as np
import hydra
import os
import json
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import random

# Set random seed for reproducibility (especially for majority voting tie-breaking)
# Seed will be set from config in main() function
import polars as pl
from termcolor import colored
from sglang.utils import wait_for_server, launch_server_cmd, terminate_process
from transformers import AutoTokenizer
from eval.utils import (
    generate_with_api, load_client_and_dataset, save_data_to_shards,
    generate_cache_key, load_cache_entry, save_cache_entry, extract_code_solution
)
from eval.verify_pairwise import process_verification_sample as judge_pairwise
from eval.eval_results_parallel import evaluate_results_parallel
from eval.verify_utils import (
    compute_verification_metrics_multiple_samples, print_verification_results, convert_to_serializable
)
from dataclasses import dataclass, asdict

os.environ['NCCL_DEBUG'] = 'WARN'
API_BASE = None  # Initialize with default value


def load_generations(generations_path: str):
    """
    Load pre-generated responses from a parquet file (e.g., from a previous run).

    Args:
        generations_path: Path to parquet file containing a 'responses' column.

    Returns:
        List of lists of response strings, one list per problem.
    """
    print(colored(f"\n=== Loading Pre-Generated Responses ===", "cyan"))
    print(colored(f"Path: {generations_path}", "cyan"))

    if not os.path.exists(generations_path):
        raise FileNotFoundError(f"Generations file not found: {generations_path}")

    df = pl.read_parquet(generations_path)

    if "responses" not in df.columns:
        raise ValueError(f"Parquet file must contain a 'responses' column. Found: {df.columns}")

    responses_list = df["responses"].to_list()

    print(colored(f"Loaded {len(responses_list)} items, each with {len(responses_list[0])} responses", "green"))
    return responses_list


def process_verification_sample(data_idx, data_item, config, tokenizer, model_name=None,
                               use_cache=True, cache_dir="./cache", api_base=None, seed=None):
    # Thin wrapper: call shared judge with k=1 and no scores
    judge_item = {
        "problem": data_item["problem"],
        "responses": data_item["responses"],
    }
    _, generated_texts_list, verification_results_list, _, metadata = judge_pairwise(
        data_idx,
        judge_item,
        config,
        tokenizer,
        client=None,
        model_name=model_name,
        use_cache=use_cache,
        cache_dir=cache_dir,
        api_base=api_base,
        num_verification_samples=1,
        seed=seed,
    )
    best_idx = verification_results_list[0] if verification_results_list else -1
    judge_response = generated_texts_list[0] if generated_texts_list else ""
    return data_idx, best_idx, judge_response, metadata


def process_sample(data_idx, chat, tokenizer, config, model_name=None,
                   use_cache=True, cache_dir="./cache", preloaded_responses=None):
    """
    Process a single sample: generate candidates (or use preloaded) and verify via pairwise comparison.

    Args:
        data_idx (int): Index of the current data point
        chat: The chat data point. For math mode and humaneval_prompt, chat is a string.
              For other code modes (livecodebench_v6_prompt), chat is a list of messages.
        tokenizer: The tokenizer to use
        config: Configuration object
        preloaded_responses: Optional list of pre-generated responses for this item

    Returns:
        tuple: (data_idx, responses, verification_result, judge_response, verification_metadata)
    """
    if model_name is None:
        model_name = "model"

    if data_idx == 0:
        print(colored(f"chat: {chat}", "cyan"))

    # Build the prompt based on math vs code mode
    if config.data.get("math_mode", False):
        # Math mode: use raw prompt as-is (parquet files already have instructions)
        if isinstance(chat, list) and len(chat) > 0 and isinstance(chat[0], dict):
            original_problem = chat[0].get("content", "")
        elif isinstance(chat, str):
            original_problem = chat
        else:
            raise ValueError(f"For math mode, chat must be a string or list of message dicts, got {type(chat)}")
        if data_idx == 0:
            print(colored(f"Using raw prompt (math mode)", "cyan"))
        modified_chat = [{"role": "user", "content": original_problem}]

    else:
        code_prompt_template = config.data.get("code_prompt_template", None)
        if code_prompt_template is None:
            raise ValueError("Code mode requires code_prompt_template to be set")

        assert not isinstance(chat, str), f"For code mode, chat must be a list of messages, got string"
        original_problem = chat[0]["content"]

        if code_prompt_template == "livecodebench_v6_prompt_default":
            # Pass-through: use the problem as-is (GPT-OSS)
            if data_idx == 0:
                print(colored(f"Using livecodebench_v6_prompt_default (code mode)", "cyan"))
            modified_chat = [{"role": "user", "content": original_problem}]
        elif code_prompt_template == "livecodebench_v6_prompt_instruct":
            # Add thinking instructions (Qwen)
            if data_idx == 0:
                print(colored(f"Using livecodebench_v6_prompt_instruct (code mode)", "cyan"))
            if "### Answer: (use the provided format with backticks)\n\n" not in original_problem:
                raise ValueError("Problem does not have the answer format marker")
            problem_text = original_problem.split("### Answer: (use the provided format with backticks)\n\n")[0]
            extra_instructions = (
                "Think and reason step by step before coding the final solution for the problem above. "
                "Put your reasoning and any draft coding solutions between <thinking> ... </thinking> tags. "
                "After the reasoning (i.e. after the </thinking> tag), use the format provided in the problem above "
                "(code-block with backticks) to format your final code solution. Do not include any thinking within the code-block.\n\n"
                "### Answer:\n\n"
            )
            modified_chat = [{"role": "user", "content": problem_text + extra_instructions}]
        else:
            raise ValueError(f"Unknown code_prompt_template: {code_prompt_template}. Supported: 'livecodebench_v6_prompt_default', 'livecodebench_v6_prompt_instruct'")

    # Use preloaded responses or generate new ones
    if preloaded_responses is not None:
        responses = preloaded_responses
        print(colored(f"[Item {data_idx}] Using {len(responses)} preloaded responses (skipping generation)", "green"))
    else:
        # Apply chat template to get the input text
        inputs_text = tokenizer.apply_chat_template(
            modified_chat, tokenize=False, add_generation_prompt=True
        )
        # Remove EOS token if present at the end
        eos_token = tokenizer.eos_token
        if eos_token and inputs_text.strip().endswith(eos_token):
            inputs_text = inputs_text.strip()[:-len(eos_token)]

        # Generate multiple samples for this prompt (solver) - PARALLELIZED
        def generate_single_sample(sample_idx):
            """Generate a single sample with caching support. Returns (sample_idx, generated_text)."""
            try:
                cache_key = None
                if use_cache:
                    # Generate cache key (align with generate_api)
                    cache_key_inputs = inputs_text
                    if config.model.get("use_gptoss", False):
                        cache_key_inputs = f"Reasoning Effort: {config.rollout.reasoning_effort}\n" + cache_key_inputs
                    seed = config.rollout.get("seed", None)
                    flexible_think = config.rollout.get("flexible_think", False)
                    cache_key = generate_cache_key(
                        cache_key_inputs, "api_base", model_name,
                        config.rollout.temperature, config.rollout.response_length,
                        top_p=config.rollout.top_p, top_k=config.rollout.top_k,
                        count=sample_idx, seed=seed, n_samples=config.data.n_samples,
                        flexible_think=flexible_think)
                    cached_result = None
                    if config.rollout.get("load_cache", False):
                        cached_result = load_cache_entry(cache_key, cache_dir)
                    if cached_result is not None:
                        print(colored(f"Cache hit! Returning cached result for key: {cache_key[:16]}...", "green"))
                        return sample_idx, cached_result
                    else:
                        print(colored(f"Cache miss. Making API call for key: {cache_key[:16]}...", "cyan"))

                flexible_think = config.rollout.get("flexible_think", False)
                response = generate_with_api(config, modified_chat, API_BASE, model_name, flexible_think=flexible_think)
                generated_text = response.choices[0].message.content
                if config.model.get("use_gptoss", False):
                    reasoning_text = response.choices[0].message.reasoning_content
                    generated_text = f"<think>{reasoning_text}</think>\n{generated_text}"

                if use_cache and cache_key:
                    save_cache_entry(cache_key, generated_text, cache_dir)
                    print(colored(f"Result cached for key: {cache_key[:16]}...", "green"))
                return sample_idx, generated_text
            except Exception as e:
                print(f"Error generating sample {data_idx}, attempt {sample_idx}: {str(e)}")
                return sample_idx, ""

        # Parallelize n_samples generation using ThreadPoolExecutor
        print(colored(f"[Item {data_idx}] Starting generation of {config.data.n_samples} samples...", "blue"))
        responses = [""] * config.data.n_samples
        with ThreadPoolExecutor(max_workers=config.data.n_samples) as sample_executor:
            futures = [sample_executor.submit(generate_single_sample, idx) for idx in range(config.data.n_samples)]
            for future in as_completed(futures):
                sample_idx, generated_text = future.result()
                responses[sample_idx] = generated_text
        print(colored(f"[Item {data_idx}] Generation complete. Starting verification...", "blue"))

    # Judge using pairwise algorithm
    # Get seed_judge from config to pass to judge (defaults to seed if not provided)
    seed_judge = config.rollout.get("seed_judge", config.rollout.get("seed", None))
    _, verification_result, judge_response, verification_metadata = process_verification_sample(
        data_idx,
        {"problem": original_problem, "responses": responses},
        config,
        tokenizer,
        model_name=model_name,
        use_cache=use_cache,
        cache_dir=cache_dir,
        api_base=API_BASE,
        seed=seed_judge,
    )

    print(colored(f"[Item {data_idx}] Verification complete. Best idx: {verification_result}", "blue"))
    return data_idx, responses, verification_result, judge_response, verification_metadata


@hydra.main(config_path='../config', config_name='generation', version_base=None)
def main(config):
    from pprint import pprint
    from omegaconf import OmegaConf
    pprint(OmegaConf.to_container(config, resolve=True))  # resolve=True will eval symbol values
    OmegaConf.resolve(config)

    # Set random seed from config if provided
    seed = config.rollout.get("seed", None)
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        print(colored(f"Random seed set to {seed}", "cyan"))
    else:
        # Default seed for reproducibility if not specified
        random.seed(42)
        np.random.seed(42)
        print(colored("Using default random seed: 42", "yellow"))

    tokenizer = AutoTokenizer.from_pretrained(config.model.path)
    if config.rollout.temperature == 0.:
        assert config.data.n_samples == 1, 'When temperature=0, n_samples must be 1.'

    _, dataset = load_client_and_dataset(config)

    # Load pre-generated responses if path provided
    preloaded_all = None
    generations_path = config.data.get("generations_path", "")
    if generations_path:
        preloaded_all = load_generations(generations_path)
        if len(preloaded_all) != len(dataset):
            raise ValueError(
                f"Generations file has {len(preloaded_all)} items but dataset has {len(dataset)} items. "
                f"These must match exactly."
            )
        n_loaded = len(preloaded_all[0])
        if n_loaded != config.data.n_samples:
            print(colored(
                f"WARNING: Generations have {n_loaded} responses per item but config has n_samples={config.data.n_samples}. "
                f"Using {n_loaded} responses.", "yellow"
            ))
            config.data.n_samples = n_loaded
        print(colored(f"Will skip response generation and use preloaded responses", "green"))

    # Always use SGLang
    server_process = None
    if getattr(config.model, "use_sglang", True):
        print(colored("Starting SGLang server...", "cyan"))
        cuda_graph_max_bs = config.model.get("cuda_graph_max_bs", 1024)
        sgl_cmd = f"python3 -m sglang.launch_server --model-path {config.model.path} --host 0.0.0.0 --mem-fraction-static 0.85 --dp-size {config.model.dp_size} --tp-size {config.model.tp_size} --cuda-graph-max-bs {cuda_graph_max_bs}"
        # Pick a free port by asking the OS to assign one, leaving a buffer above
        # for sglang's internal DP/TP worker IPC ports (which sit just above main).
        import socket as _socket
        def _pick_free_port(buffer_above: int = 64) -> int:
            with _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM) as s:
                s.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
                s.bind(("", 0))
                base = s.getsockname()[1]
            for _ in range(20):
                clash = False
                for off in range(1, buffer_above + 1):
                    p = base + off
                    if p > 65535:
                        clash = True
                        break
                    with _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM) as t:
                        try:
                            t.bind(("", p))
                        except OSError:
                            clash = True
                            break
                if not clash:
                    return base
                with _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM) as s:
                    s.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
                    s.bind(("", 0))
                    base = s.getsockname()[1]
            return base
        target_port = _pick_free_port()
        print(colored(f"Using OS-assigned port: {target_port} (PID={os.getpid()})", "yellow"))
        # Add random seed if provided in config
        if seed is not None:
            sgl_cmd += f" --random-seed {int(seed)}"
        # GPT-OSS models always require bfloat16 dtype for MOE kernels
        if "gpt-oss" in config.model.path.lower() or "gptoss" in config.model.path.lower():
            sgl_cmd += " --dtype bfloat16"
        if config.model.get("use_gptoss", False):
            sgl_cmd += " --reasoning-parser gpt-oss"
        if config.model.get("max_running_requests", None) is not None:
            sgl_cmd += f" --max-running-requests {config.model.max_running_requests}"
        # Pass port to launch_server_cmd - it will append --port for us
        server_process, port = launch_server_cmd(sgl_cmd, port=target_port)
        wait_for_server(f"http://localhost:{port}")
        global API_BASE
        API_BASE = f"http://localhost:{port}/v1"
        print(colored(f"SGLang server started on {API_BASE}", "green"))
    try:
        ds_size = len(dataset)
        start_idx = config.data.get("start_idx", 0)
        model_name = config.model.get("model_name", None)
        # Handle -1 as "use all samples"
        total_samples = config.data.total_samples
        if total_samples is None or total_samples == -1:
            total_samples = ds_size
        total_samples = min(total_samples, ds_size - start_idx)    
        try:
            dataset = dataset[start_idx:start_idx+total_samples]
        except:
            dataset = dataset.slice(start_idx, total_samples)
        print(f"Using {len(dataset)} samples from {start_idx} to {start_idx+total_samples}")

        # Slice preloaded responses to match
        if preloaded_all is not None:
            preloaded_all = preloaded_all[start_idx:start_idx+total_samples]

        chat_lst = dataset[config.data.prompt_key].to_list()
        # Process data in parallel
        results = [None] * total_samples  # Track completion for progress
        verified_responses = [None] * total_samples
        chosen_indices = [None] * total_samples
        all_responses = [None] * total_samples
        all_judge_responses = [None] * total_samples
        all_verification_metadata = [None] * total_samples  # Track verification metadata
        with tqdm(total=total_samples, desc="Generating responses", unit="sample") as pbar:
            # Use ThreadPoolExecutor for SGLang API
            with ThreadPoolExecutor(max_workers=config.data.num_workers) as executor:
                futures = []
                for data_idx, chat in enumerate(chat_lst):
                    preloaded = preloaded_all[data_idx] if preloaded_all is not None else None
                    future = executor.submit(
                        process_sample, data_idx, chat, tokenizer, config,
                        model_name=model_name, preloaded_responses=preloaded)
                    futures.append(future)

                for future in as_completed(futures):
                    data_idx, responses, verification_result, judge_response, verification_metadata = future.result()
                    # Judge already ran inside process_sample
                    chosen_indices[data_idx] = verification_result
                    verified_responses[data_idx] = (
                        responses[verification_result]
                        if (verification_result is not None and 0 <= verification_result < len(responses))
                        else ""
                    )
                    all_responses[data_idx] = responses
                    all_judge_responses[data_idx] = judge_response
                    all_verification_metadata[data_idx] = verification_metadata
                    results[data_idx] = True
                    pbar.update(1)
                    pbar.set_postfix(completed=f"{sum(1 for r in results if r is not None)}/{total_samples}")

            print(f"Finished generating {sum(1 for r in results if r)} samples")

            # Save generation checkpoint (protects against failures during grading/volume commit)
            generations_checkpoint_path = os.path.join(config.data.output_path, "generations_checkpoint.parquet")
            os.makedirs(config.data.output_path, exist_ok=True)
            checkpoint_df = dataset.with_columns(pl.Series("responses", all_responses))
            checkpoint_df.write_parquet(generations_checkpoint_path)
            print(colored(f"Generation checkpoint saved to {generations_checkpoint_path}", "green"))

            # Calculate prompt and response length metrics
            print(colored("\n=== Calculating Token Length Metrics ===", "cyan"))
            all_response_lengths = []
            for responses in all_responses:
                if responses:
                    for resp in responses:
                        if resp:
                            all_response_lengths.append(len(tokenizer.encode(resp)))
                        else:
                            all_response_lengths.append(0)
            
            # Calculate prompt lengths (get prompts from dataset)
            all_prompt_lengths = []
            for i in range(len(dataset)):
                chat = dataset[config.data.prompt_key].to_list()[i]
                if isinstance(chat, list) and len(chat) > 0:
                    prompt_content = chat[0].get("content", "") if isinstance(chat[0], dict) else str(chat[0])
                else:
                    prompt_content = str(chat) if chat else ""
                all_prompt_lengths.append(len(tokenizer.encode(prompt_content)))
            
            # Calculate verification/judge token lengths (both response and prompt)
            # Use pre-calculated lengths from judge_pair to avoid truncation issues
            all_verification_lengths = []
            all_verification_prompt_lengths = []
            for judge_resp in all_judge_responses:
                if judge_resp and isinstance(judge_resp, dict) and "pairs" in judge_resp:
                    for pair in judge_resp.get("pairs", []):
                        # Get pre-calculated response length (full, not truncated)
                        response_len = pair.get("response_length", 0)
                        if response_len > 0:
                            all_verification_lengths.append(response_len)
                        # Get prompt length
                        prompt_len = pair.get("prompt_length", 0)
                        if prompt_len > 0:
                            all_verification_prompt_lengths.append(prompt_len)
                elif judge_resp and isinstance(judge_resp, str):
                    # In case judge_response is a plain string (fallback)
                    all_verification_lengths.append(len(tokenizer.encode(judge_resp)))
            
            # Compute statistics
            length_metrics = {
                # Solver response metrics
                "mean_response_length": sum(all_response_lengths) / max(1, len(all_response_lengths)),
                "total_response_length": sum(all_response_lengths),
                "median_response_length": float(np.percentile(all_response_lengths, 50)) if all_response_lengths else 0,
                "q25_response_length": float(np.percentile(all_response_lengths, 25)) if all_response_lengths else 0,
                "q75_response_length": float(np.percentile(all_response_lengths, 75)) if all_response_lengths else 0,
                # Solver prompt metrics
                "mean_prompt_length": sum(all_prompt_lengths) / max(1, len(all_prompt_lengths)),
                "total_prompt_length": sum(all_prompt_lengths),
                # Verification/judge response metrics
                "mean_verification_length": sum(all_verification_lengths) / max(1, len(all_verification_lengths)),
                "total_verification_length": sum(all_verification_lengths),
                "num_verification_calls": len(all_verification_lengths),
                # Verification/judge prompt metrics
                "mean_verification_prompt_length": sum(all_verification_prompt_lengths) / max(1, len(all_verification_prompt_lengths)),
                "total_verification_prompt_length": sum(all_verification_prompt_lengths),
            }
            print(f"Mean response length: {length_metrics['mean_response_length']:.1f} tokens")
            print(f"Total response length: {length_metrics['total_response_length']} tokens")
            print(f"Mean prompt length: {length_metrics['mean_prompt_length']:.1f} tokens")
            print(f"Total prompt length: {length_metrics['total_prompt_length']} tokens")
            print(f"Mean verification response length: {length_metrics['mean_verification_length']:.1f} tokens")
            print(f"Total verification response length: {length_metrics['total_verification_length']} tokens")
            print(f"Mean verification prompt length: {length_metrics['mean_verification_prompt_length']:.1f} tokens")
            print(f"Total verification prompt length: {length_metrics['total_verification_prompt_length']} tokens")
            print(f"Number of verification calls: {length_metrics['num_verification_calls']}")

            # Aggregate verification metadata statistics
            print(colored("\n=== Response Count Statistics (from verification metadata) ===", "cyan"))
            total_original = 0
            total_verification_calls_meta = 0
            skip_reason_counts = {"all_correct": 0, "all_incorrect": 0, "no_valid_solutions": 0, "only_one_solution": 0, "verified": 0}

            for meta in all_verification_metadata:
                if meta is None:
                    continue
                total_original += meta.get("original_response_count", 0)
                total_verification_calls_meta += meta.get("num_verification_calls", 0)

                skip_reason = meta.get("skip_reason")
                if skip_reason in skip_reason_counts:
                    skip_reason_counts[skip_reason] += 1
                else:
                    skip_reason_counts["verified"] += 1

            num_items = len([m for m in all_verification_metadata if m is not None])
            avg_original = total_original / num_items if num_items > 0 else 0

            print(f"Total items: {num_items}")
            print(f"Average original responses per item: {avg_original:.2f}")
            print(f"Total verification calls (from metadata): {total_verification_calls_meta}")
            print(colored("\n=== Skip Reason Breakdown ===", "cyan"))
            print(f"  - All correct (skipped): {skip_reason_counts['all_correct']}")
            print(f"  - All incorrect (skipped): {skip_reason_counts['all_incorrect']}")
            print(f"  - No valid solutions (skipped): {skip_reason_counts['no_valid_solutions']}")
            print(f"  - Only one solution (skipped): {skip_reason_counts['only_one_solution']}")
            print(f"  - Actually verified: {skip_reason_counts['verified']}")

            # Store metadata statistics
            metadata_stats = {
                "total_items": num_items,
                "avg_original_responses_per_item": avg_original,
                "total_verification_calls_from_metadata": total_verification_calls_meta,
                "skip_reason_counts": skip_reason_counts,
            }
            length_metrics["metadata_stats"] = metadata_stats

            # Add to the data frame
            dataset = dataset.with_columns(
                pl.Series("responses", all_responses),
                pl.Series("verification_result", chosen_indices),
                pl.Series("verified_response", verified_responses),
                pl.Series("judge_response", [json.dumps(jr) if jr is not None else None for jr in all_judge_responses]),
            )

            # Grade the generated solutions to get ground truth scores
            print(colored("\n=== Grading Generated Solutions ===", "cyan"))
            eval_results = evaluate_results_parallel(
                dataset,
                prompt_key=config.data.prompt_key,
                data_source=config.data.get("data_source", None),
                data_source_key=config.data.get("data_source_key", "data_source"),
                reward_model_key=config.data.get("reward_model_key", "reward_model"),
                num_processes=config.data.get("num_eval_workers", None),
                n_samples=config.data.n_samples,
                math_mode=config.data.get("math_mode", False),
            )
            
            # Add scores to dataset
            scores_list = eval_results['total_scores']
            dataset = dataset.with_columns(
                pl.Series("scores", scores_list)
            )
            
            # Print grading results
            print(colored(f"\n=== Grading Results ===", "green"))
            n_samples = config.data.n_samples
            print(f"Pass@{n_samples} (at least one correct): {eval_results[f'pass_at_{n_samples}']:.4f}")
            print(f"Pass@1 (average correctness): {eval_results['pass_at_1']:.4f}")
            
            # Compute verification metrics
            print(colored("\n=== Computing Verification Metrics ===", "cyan"))
            # Prepare verification results as list of lists (k=1 for each sample)
            verification_results_list = [[idx] for idx in chosen_indices]
            metrics = compute_verification_metrics_multiple_samples(verification_results_list, scores_list)

            # Compute per-problem verification scores (0 or 1 based on whether the selected solution is correct)
            verification_scores = []
            for i, chosen_idx in enumerate(chosen_indices):
                if chosen_idx is not None and 0 <= chosen_idx < len(scores_list[i]):
                    verification_scores.append(int(scores_list[i][chosen_idx]))
                else:
                    verification_scores.append(0)  # Default to 0 for invalid indices

            # Compute per-solution verification scores (same shape as total_scores)
            # For pairwise: scores are mu values (aggregated win probabilities)
            n_solutions = config.data.n_samples
            verification_total_scores = []
            for i, judge_resp in enumerate(all_judge_responses):
                # Initialize with default score (0.0) for all solutions
                per_solution_scores = [0.0] * n_solutions
                if judge_resp and isinstance(judge_resp, dict):
                    # Use mu_by_original_idx which maps original indices to mu values
                    mu_by_original = judge_resp.get("mu_by_original_idx", {})
                    for orig_idx, mu_val in mu_by_original.items():
                        if 0 <= orig_idx < n_solutions:
                            per_solution_scores[orig_idx] = mu_val
                verification_total_scores.append(per_solution_scores)

            # Print verification results
            print_verification_results(config, metrics)

            # Add metrics to output
            eval_results['verification_metrics'] = metrics
            eval_results['verification_scores'] = verification_scores
            eval_results['verification_total_scores'] = verification_total_scores
            eval_results['length_metrics'] = length_metrics

            # Save shards (follow generate_api.py)
            output_path = config.data.output_path
            os.makedirs(output_path, exist_ok=True)
            save_data_to_shards(output_path, dataset)
            print(colored(f"✓ Results saved to {output_path}", "green"))
            
            # Save metrics to JSON
            metrics_output_path = os.path.join(output_path, "metrics.json")
            
            eval_results_serializable = convert_to_serializable(eval_results)
            
            with open(metrics_output_path, 'w') as f:
                json.dump(eval_results_serializable, f, indent=2)
            print(colored(f"✓ Metrics saved to {metrics_output_path}", "green"))
            
    except Exception:
        raise
    finally:
        # Always stop SGLang server
        print(colored("Stopping SGLang server...", "cyan"))
        terminate_process(server_process)
        print(colored("SGLang server stopped", "green"))
    
if __name__ == '__main__':
    main() 
