#!/usr/bin/env python3
"""
Parallel evaluation script for generated results.
Loads results from pickle files and evaluates correctness using multiprocessing.
Each response is evaluated in its own subprocess with timeout for robustness.

Debug Mode:
Set environment variable DEBUG_MODE=1 to enable debug mode.

Example: DEBUG_MODE=1 python evaluate_results_parallel.py --pickle_path results.pkl
"""

import os
import csv
import json
import argparse
import numpy as np
from tqdm import tqdm
from tabulate import tabulate
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import polars as pl
from termcolor import colored
from eval.utils import load_data, save_data_to_shards
from eval.verify_utils import _majority_vote_math

# Default timeout per individual test case (in seconds)
DEFAULT_TIMEOUT_PER_TEST = 6


def _get_num_test_cases(ground_truth):
    """Parse ground_truth to get number of test cases for dynamic timeout calculation."""
    try:
        if isinstance(ground_truth, str):
            gt = json.loads(ground_truth)
        else:
            gt = ground_truth
        
        # Handle different ground_truth formats
        if isinstance(gt, list):
            # Format: [{"input": ..., "output": ...}, ...]
            return len(gt)
        elif isinstance(gt, dict):
            # Format: {"inputs": [...], "outputs": [...]} or {"ground_truth": "..."}
            if 'inputs' in gt:
                return len(gt['inputs'])
            elif 'ground_truth' in gt:
                # Nested format - parse inner ground_truth
                inner_gt = gt['ground_truth']
                if isinstance(inner_gt, str):
                    inner_gt = json.loads(inner_gt)
                if isinstance(inner_gt, list):
                    return len(inner_gt)
                elif isinstance(inner_gt, dict) and 'inputs' in inner_gt:
                    return len(inner_gt['inputs'])
        return 10  # fallback
    except Exception:
        return 10  # fallback


def _temp_run_grade(data_source, response, ground_truth, result_list):
    """Worker function executed in subprocess for grading."""
    try:
        from graders import grade
        if data_source == 'lighteval/MATH':
            score = grade(response, ground_truth)
        else:
            score = grade(data_source, response, ground_truth)
        result_list.append(float(score) if score else 0.0)
    except Exception as e:
        print(f"[GRADING] Subprocess exception: {e}")
        result_list.append(0.0)


def _direct_eval(data_source, response, ground_truth):
    """Direct evaluation without subprocess (fallback when forking fails)."""
    try:
        from graders import grade
        if data_source == 'lighteval/MATH':
            score = grade(response, ground_truth)
        else:
            score = grade(data_source, response, ground_truth)
        return float(score) if score else 0.0
    except Exception as e:
        print(f"[GRADING] Direct eval exception: {e}")
        return 0.0


def _is_math_data_source(data_source):
    """Check if data source is a math task (no code execution needed)."""
    if not isinstance(data_source, str):
        return False
    return any(kw in data_source.lower() for kw in ["aime", "hmmt", "math"])


def compute_score_with_timeout(data_source, response, ground_truth, timeout_per_test=DEFAULT_TIMEOUT_PER_TEST):
    """
    Compute score for a single response with timeout protection.

    Uses dynamic timeout: (timeout_per_test + 1) * num_tests + 5
    This scales the timeout based on the number of test cases.

    For math tasks, evaluates directly without subprocess since there's no code
    execution risk and subprocess forking can fail after CUDA initialization.

    Falls back to direct evaluation if subprocess fails (e.g., CUDA fork issues).
    """
    # Math tasks don't need subprocess isolation (no code execution)
    if _is_math_data_source(data_source):
        return _direct_eval(data_source, response, ground_truth)

    # Calculate dynamic global timeout
    num_tests = _get_num_test_cases(ground_truth)
    global_timeout = (timeout_per_test + 1) * num_tests + 5

    manager = mp.Manager()
    result_list = manager.list()

    p = mp.Process(
        target=_temp_run_grade,
        args=(data_source, response, ground_truth, result_list)
    )
    p.start()
    p.join(timeout=global_timeout)

    if p.is_alive():
        p.kill()

    if not result_list:
        # Fallback: direct evaluation without subprocess
        # This handles cases where forking fails (e.g., after CUDA initialization)
        return _direct_eval(data_source, response, ground_truth)
    return result_list[0]


def evaluate_single_sample_parallel(sample_data):
    """
    Evaluate a single sample with all its responses.
    Each response is evaluated in a separate subprocess with timeout.
    If one response times out, only that response gets 0, others continue.
    
    Args:
        sample_data: Tuple containing (sample_idx, response_lst, data_source, reward_data)
    
    Returns:
        Tuple containing (sample_idx, score_lst, max_score, public_correct_inds)
    """
    # Support both legacy (4-tuple) and extended (5-tuple) inputs
    if len(sample_data) == 4:
        sample_idx, response_lst, data_source, reward_data = sample_data
        reward_public_data = None
    else:
        sample_idx, response_lst, data_source, reward_data, reward_public_data = sample_data
        gt_sample = json.loads(reward_data["ground_truth"])[0]
        public_gt = json.loads(reward_public_data["ground_truth"])
        if "metadata" in gt_sample:
            for public_gt_sample in public_gt:
                if "metadata" in public_gt_sample:
                    assert public_gt_sample["metadata"] == gt_sample["metadata"], "Metadata is not consistent"
                else:
                    public_gt_sample["metadata"] = gt_sample["metadata"]
            reward_public_data['ground_truth'] = json.dumps(public_gt)
    
    # For HumanEvalPlus, reward_data is the metadata dict directly (with test and entry_point)
    # For other datasets, it might be a dict with 'ground_truth' key or a string
    if data_source == "humanevalplus" and isinstance(reward_data, dict):
        ground_truth = reward_data  # Use the dict directly
    else:
        ground_truth = reward_data['ground_truth'] if isinstance(reward_data, dict) else reward_data
    
    score_lst = []
    public_correct_inds = []
    
    for response_idx, response in enumerate(response_lst):
        # Each response evaluated in separate subprocess with timeout
        try:
            score = compute_score_with_timeout(data_source, response, ground_truth)
        except Exception:
            score = 0.0
        score_lst.append(score)

        # If public tests are provided, check if this response passes
        if reward_public_data is not None:
            try:
                public_ground_truth = reward_public_data['ground_truth']
                public_pass = compute_score_with_timeout(data_source, response, public_ground_truth)
                if public_pass:
                    public_correct_inds.append(response_idx)
            except Exception:
                pass
    
    max_score = np.max(score_lst) if score_lst else 0
    return sample_idx, score_lst, max_score, public_correct_inds


def evaluate_results_parallel(dataset, prompt_key='prompt',
                            data_source=None,
                            data_source_key='data_source', reward_model_key='reward_model',
                            num_processes=None, n_samples=None, math_mode=False):
    """
    Evaluate results in parallel using multiprocessing.Pool.

    Args:
        dataset: Loaded dataset with responses
        prompt_key: Key for prompts in the dataset
        data_source_key: Key for data sources in the dataset
        reward_model_key: Key for reward model data in the dataset
        num_processes: Number of processes to use (default: CPU count)
        n_samples: Number of samples per prompt for pass@n calculation
        math_mode: Whether to enable math-specific evaluation (majority voting)
    Returns:
        Dictionary containing evaluation results
    """

    if num_processes is None:
        num_processes = min(mp.cpu_count() // 2, len(dataset))
    print(colored(f"Evaluating samples in parallel using {num_processes} processes", 'cyan'))

    # Extract data
    responses = dataset['responses']
    data_sources = dataset[data_source_key] if data_source is None else [data_source] * len(dataset)
    reward_model_data = dataset[reward_model_key]

    # Prepare data for parallel processing
    sample_data_list = []
    for i in range(len(dataset)):
        sample_data = (
            i,
            responses[i],
            data_sources[i],
            reward_model_data[i]
        )
        sample_data_list.append(sample_data)
    
    # Process in parallel
    # Pre-allocate result arrays to maintain original order
    num_samples = len(dataset)
    results = [None] * num_samples
    total_scores = [None] * num_samples
    max_scores = [None] * num_samples
    passes = 0
    total_pass_at_1_score = 0.0
    # Majority voting for math tasks
    maj_scores = [None] * num_samples
    maj_passes = 0
    maj_total = 0
    
    # Simple parallel evaluation
    with ProcessPoolExecutor(max_workers=num_processes) as executor:
        # Submit all tasks upfront
        futures = [
            executor.submit(evaluate_single_sample_parallel, sample_data)
            for sample_data in sample_data_list
        ]
        
        # Collect results with progress bar
        for future in tqdm(as_completed(futures), total=len(futures), desc="Evaluating"):
            sample_idx, score_lst, max_score, public_correct_inds = future.result()
            
            # Store results in original order using sample_idx
            results[sample_idx] = (sample_idx, score_lst, max_score, public_correct_inds)
            total_scores[sample_idx] = score_lst
            max_scores[sample_idx] = max_score

            # Update pass counts
            if max_score == 1:
                passes += 1

            # Update pass@1 score
            sample_pass_at_1 = np.mean(score_lst) if score_lst else 0
            total_pass_at_1_score += sample_pass_at_1

            # Majority voting for math tasks
            if isinstance(n_samples, int) and math_mode:
                try:
                    is_majority_correct = _majority_vote_math(responses[sample_idx], score_lst)
                    maj_scores[sample_idx] = 1.0 if is_majority_correct else 0.0
                    maj_total += 1
                    if is_majority_correct:
                        maj_passes += 1
                except Exception:
                    pass
    
    # Validate that all results were processed
    missing_results = [i for i, result in enumerate(results) if result is None]
    assert len(missing_results) == 0, f"Missing results for sample indices: {missing_results}"
    
    # Final metrics (already computed during processing)
    total = len(dataset)
    processed_total = len([score for score in total_scores if score is not None])
    pass_at_n = passes / processed_total if processed_total > 0 else 0
    pass_at_1 = total_pass_at_1_score / processed_total if processed_total > 0 else 0
    maj_at_n = (maj_passes / maj_total) if maj_total > 0 else 0

    print(colored(f"\nFinal evaluation results:", 'green'))
    print(f"  Total samples in dataset: {colored(str(total), 'cyan')}")
    print(f"  Successfully processed samples: {colored(str(processed_total), 'cyan')}")
    print(f"  Results are stored in original sample order")
    print(f"  Final Pass@{n_samples}: {colored(f'{pass_at_n:.4f}', 'green')} ({passes}/{processed_total})")
    print(f"  Final Pass@1: {colored(f'{pass_at_1:.4f}', 'green')}")
    if maj_total > 0:
        print(f"  Final Maj@{n_samples}: {colored(f'{maj_at_n:.4f}', 'green')} ({maj_passes}/{maj_total})")

    results = {
        'total_scores': total_scores,
        'max_scores': max_scores,
        'passes': passes,
        'total': processed_total,
        'original_total': total,
        f'pass_at_{n_samples}': pass_at_n,
        'pass_at_1': pass_at_1
    }
    if maj_total > 0:
        results[f'maj_at_{n_samples}'] = maj_at_n
        results['maj_scores'] = maj_scores
    return results


def save_results(results, output_dir, dataset_name, model_name=None,
                 n_samples=None, dataset=None, data_path=None):
    """Save evaluation results to files and update original dataset with scores."""
    os.makedirs(output_dir, exist_ok=True)

    # Save detailed scores to JSON
    res_name = 'results_parallel.json'
    results_path = os.path.join(output_dir, res_name)
    # Convert boolean values to 0.0 or 1.0 for JSON serialization
    # Results are already in original dataset order due to sample_idx tracking
    json_scores = [[1.0 if val else 0.0 for val in score_list] for score_list in results['total_scores'] if score_list is not None]
    with open(results_path, 'w') as f:
        json.dump(json_scores, f)
    print(colored(f"Detailed results saved to {results_path}", 'green'))
    
    # Add minimal score list to the original dataset
    if dataset is not None and json_scores:
        scores_key = 'scores'
        try:
            dataset[scores_key] = json_scores
        except Exception as e:
            dataset = dataset.with_columns(pl.Series(scores_key, json_scores))

        # Save updated dataset back to original path
        if data_path:
            save_data_to_shards(data_path, dataset)
            print(colored(f"Updated dataset with scores saved back to {data_path}", 'green'))
    
    # Save summary metrics to CSV
    csv_name = 'pass_parallel.csv'
    csv_path = os.path.join(output_dir, csv_name)
    
    row_data = {
        'model_path': model_name or 'unknown',
        'dataset': dataset_name,
        'pass@1': results['pass_at_1']
    }
    # Add the dynamic pass@n key
    if n_samples:
        row_data[f'pass@{n_samples}'] = results[f'pass_at_{n_samples}']
        # Record Maj@n for math tasks if available
        if f'maj_at_{n_samples}' in results:
            row_data[f'maj@{n_samples}'] = results[f'maj_at_{n_samples}']
    
    # Check if file exists
    file_exists = os.path.isfile(csv_path)
    
    # Write to CSV
    with open(csv_path, mode='a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=row_data.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_data)
    
    print(colored(f"Summary metrics saved to {csv_path}", 'green'))
    
    # Print table
    table_data = [[k, v] for k, v in row_data.items()]
    print(tabulate(table_data, headers=['Metric', 'Value'], tablefmt='grid'))


def main():
    parser = argparse.ArgumentParser(description='Evaluate generated results in parallel')
    parser.add_argument('--results_path', help='Path to the pickle file containing results')
    parser.add_argument('--output_dir', help='Output directory for results (default: same as pickle file directory)')
    parser.add_argument('--prompt_key', default='prompt', help='Key for prompts in the dataset')
    parser.add_argument('--data_source', type=str, default=None, help='Data source')
    parser.add_argument('--data_source_key', default='data_source', help='Key for data sources in the dataset')
    parser.add_argument('--reward_model_key', default='reward_model', help='Key for reward model data in the dataset')
    parser.add_argument('--model_name', help='Model name for CSV output')
    parser.add_argument('--num_processes', type=int, help='Number of processes to use (default: CPU count)')
    parser.add_argument('--math_mode', action='store_true', help='Evaluate math mode')
    
    args = parser.parse_args()
    
    # Set default output directory
    if not args.output_dir:
        args.output_dir = args.results_path if os.path.isdir(args.results_path) else os.path.dirname(os.path.abspath(args.results_path))
    
    # Load results
    dataset = load_data(args.results_path)

    # Infer n_samples from the data
    n_samples = len(dataset['responses'][0]) if len(dataset['responses']) > 0 else 1
    print(colored(f"Detected {n_samples} samples per prompt", 'cyan'))

    # Evaluate results in parallel
    results = evaluate_results_parallel(
        dataset,
        prompt_key=args.prompt_key,
        data_source=args.data_source,
        data_source_key=args.data_source_key,
        reward_model_key=args.reward_model_key,
        num_processes=args.num_processes,
        n_samples=n_samples,
        math_mode=args.math_mode,
    )
    
    # Extract dataset name
    dataset_name = os.path.basename(args.results_path)
    
    # Save results
    dataset = dataset[:len(dataset)]
    save_results(
        results, args.output_dir, dataset_name, args.model_name, n_samples,
        dataset, args.results_path)


if __name__ == '__main__':
    main() 