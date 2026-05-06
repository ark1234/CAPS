import os, re, glob
import hashlib
import json
from openai import OpenAI
import polars as pl
import pickle
from termcolor import colored
from huggingface_hub import hf_hub_download
from datasets import Dataset, load_dataset, concatenate_datasets
from tqdm import tqdm
import numpy as np
import random




def extract_code_solution(res, code_only=False):
    if "</thinking>" in res:
        res = res.split("</thinking>")[-1].strip()
    elif "</think>" in res:
        res = res.split("</think>")[-1].strip()
    elif "<thinking>" in res:
        res = res.split("<thinking>")[-1].strip()
    elif "<think>" in res:
        res = res.split("<think>")[-1].strip()
    else:
        res = res.strip()

    if '```python' not in res:
        raise ValueError("No Python code block found in response")
    
    assert code_only is True, "code_only must be True"
    # Extract only the content inside the python code block using regex
    pattern = r'```python\s*(.*?)\s*```'
    match = re.search(pattern, res, re.DOTALL)
    if match:
        return '```python\n' + match.group(1).strip() + '\n```'
    else:
        # Fallback: extract everything after ```python
        print(colored(f"No match found for code extraction, returning everything after ```python", "yellow"))
        code_content = res.split('```python', 1)[1]
        return '```python\n' + code_content.strip()



def load_data(data_path, to_polars=True):
    if not os.path.exists(data_path):
        # First, try loading as a HuggingFace dataset directly (for datasets like evalplus/humanevalplus)
        if '/' in data_path and not data_path.endswith(('.parquet', '.pkl')):
            try:
                print(colored(f"Trying to load dataset directly from HuggingFace: {data_path}", "cyan"))
                dataset_dict = load_dataset(data_path)
                # Only use 'test' split
                # Try 'test' split first, then 'train' as fallback
                if 'test' in dataset_dict:
                    dataset = dataset_dict['test']
                elif 'train' in dataset_dict:
                    print(colored(f"Dataset {data_path} does not have 'test' split, using 'train' split instead", "yellow"))
                    dataset = dataset_dict['train']
                else:
                    available_splits = list(dataset_dict.keys())
                    raise ValueError(f"Dataset {data_path} does not have 'test' or 'train' split. Available splits: {available_splits}")
                if to_polars:
                    # Convert HuggingFace Dataset to Polars DataFrame via pandas
                    dataset = pl.from_pandas(dataset.to_pandas())
                return dataset
            except Exception as e:
                print(colored(f"Failed to load as HuggingFace dataset, trying file-based approach: {e}", "yellow"))
        
        # Fallback: try to download as a file from HuggingFace
        path_parts = data_path.split('/')
        repo_id = '/'.join(path_parts[:-1])
        filename = path_parts[-1]
        print(colored(f"Data file {data_path} does not exist. Downloading from HuggingFace hub.", "yellow"))
        print(colored(f"Repo ID: {repo_id}, Filename: {filename}", "cyan"))
        try:
            if '.' in os.path.basename(filename):
                data_path = hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    repo_type="dataset"
                )
                print(colored(f"Downloaded data from HuggingFace hub OR locally: {data_path}", "green"))
            else:
                if not filename:
                    dataset = load_dataset(repo_id, data_files="result-*-of-*.parquet")
                else:
                    dataset = load_dataset(repo_id, data_files=f"{filename}/result-*-of-*.parquet")
                if to_polars:
                    # Try 'test' split first, then 'train' as fallback
                    if 'test' in dataset:
                        # Convert HuggingFace Dataset to Polars DataFrame via pandas
                        dataset = pl.from_pandas(dataset['test'].to_pandas())
                        return dataset
                    elif 'train' in dataset:
                        print(colored(f"Dataset {repo_id} does not have 'test' split, using 'train' split instead", "yellow"))
                        dataset = pl.from_pandas(dataset['train'].to_pandas())
                        return dataset
                    else:
                        available_splits = list(dataset.keys())
                        raise ValueError(f"Dataset {repo_id} does not have 'test' or 'train' split. Available splits: {available_splits}")
        except Exception as e2:
            print(colored(f"Error downloading data from HuggingFace hub: {e2}", "red"))
            raise e2

    if data_path.endswith('.parquet'):
        dataset = pl.read_parquet(data_path)
    elif data_path.endswith('.pkl'):
        with open(data_path, 'rb') as f:
            dataset = pickle.load(f)
    elif os.path.isdir(data_path):
        dataset = load_dataset(data_path, data_files="result-*-of-*.parquet")
        if to_polars:
            # Convert HuggingFace Dataset to Polars DataFrame via pandas
            dataset = pl.from_pandas(dataset["train"].to_pandas())
    else:
        raise ValueError(f"Unsupported file extension: {data_path}")
    
    return dataset


def load_client_and_dataset(config):
    """
    Load client and dataset from config.
    """
    client = None
    print(colored(f"Using SGLang local API for generation", "cyan"))

    if config.rollout.temperature == 0.:
        assert config.data.n_samples == 1, 'When temperature=0, n_samples must be 1.'

    dataset = load_data(config.data.path, to_polars=True)
    return client, dataset


def save_data_to_shards(output_dir, data):
    """Save data to shards, automatically determining the optimal number of shards."""
    os.makedirs(output_dir, exist_ok=True)
    if not isinstance(data, Dataset):
        if isinstance(data, pl.DataFrame):
            data = Dataset.from_polars(data)
        else:
            raise ValueError(f"Unsupported data type: {type(data)}")
    
    # Try different numbers of shards: 1, 2, 4, 8, 16, 32
    for num_shards in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]:
        try:
            output_path_template = os.path.join(output_dir, "result-{index:05d}-of-{num_shards:05d}.parquet")
            for index in tqdm(range(num_shards)):
                shard = data.shard(index=index, num_shards=num_shards, contiguous=True)
                shard.to_parquet(output_path_template.format(index=index, num_shards=num_shards))
            print(f"Successfully saved data using {num_shards} shards")
            break
        except Exception as e:
            print(f"Failed with {num_shards} shards: {e}")
            # Remove any partially created files
            pattern = os.path.join(output_dir, f"result-*-of-{num_shards:05d}.parquet")
            for file_path in glob.glob(pattern):
                os.remove(file_path)
            print(f"Removed {num_shards} shards files")
            
            if num_shards == 2048:
                print("Failed with maximum number of shards (2048)")
                raise e
            continue


def generate_cache_key(prompt, api_base, model_name, temperature, max_tokens, top_p=0.9, top_k=50, count=0, seed=None, n_samples=8, flexible_think=False):
    """
    Generate a hash key for caching based on all relevant parameters.
    
    Args:
        prompt (str): The input prompt
        api_base (str): Base URL for the API
        model_name (str): Model name to use
        temperature (float): Sampling temperature
        max_tokens (int): Maximum number of tokens to generate
        top_p (float): Top-p sampling parameter
        top_k (int): Top-k sampling parameter
        count (int): Additional parameter for uniqueness
        seed (int, optional): Random seed for reproducibility
        n_samples (int): Number of samples
        flexible_think (bool): If True, enables flexible thinking mode
        
    Returns:
        str: SHA256 hash key for caching
    """
    # Create a dictionary with all parameters that affect the output
    cache_params = {
        'prompt': prompt,
        'api_base': api_base,
        'model_name': model_name,
        'temperature': temperature,
        'max_tokens': max_tokens,
        'top_p': top_p,
        'top_k': top_k,
        'count': count,
    }
    
    # Add seed to cache params if provided
    if seed is not None:
        cache_params['seed'] = seed
    if n_samples is not None:
        cache_params['n_samples'] = n_samples
    # Only add flexible_think to cache key if it's True (for backward compatibility)
    if flexible_think:
        cache_params['flexible_think'] = flexible_think
    # Convert to JSON string for consistent hashing
    cache_string = json.dumps(cache_params, sort_keys=True)
    
    # Generate SHA256 hash
    return hashlib.sha256(cache_string.encode()).hexdigest()


def get_cache_file_path(cache_key, cache_dir="./cache"):
    """Get the file path for a specific cache entry."""
    return os.path.join(cache_dir, f"{cache_key}.pkl")


def load_cache_entry(cache_key, cache_dir="./cache"):
    """Load a specific cache entry from disk."""
    cache_file = get_cache_file_path(cache_key, cache_dir)
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            print(colored(f"Error loading cache entry {cache_key[:16]}...: {e}", "yellow"))
            return None
    return None


def save_cache_entry(cache_key, result, cache_dir="./cache"):
    """Save a specific cache entry to disk."""
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = get_cache_file_path(cache_key, cache_dir)
    try:
        with open(cache_file, 'wb') as f:
            pickle.dump(result, f)
    except Exception as e:
        print(colored(f"Error saving cache entry {cache_key[:16]}...: {e}", "yellow"))


def generate_with_api(config, messages, api_base, model_name, flexible_think=False):
    """
    Generate text using the sglang API via litellm with caching support.
    
    Args:
        prompt (str): The input prompt
        api_base (str): Base URL for the API
        model_name (str): Model name to use
        temperature (float): Sampling temperature
        max_tokens (int): Maximum number of tokens to generate
        top_p (float): Top-p sampling parameter
        top_k (int): Top-k sampling parameter
        flexible_think (bool): If True, handle max token scenarios by extending generation
    Returns:
        str: The generated text
    """    
    try:
        client = OpenAI(
            api_key="EMPTY",
            base_url=api_base,
            timeout=6000,
        )
        # Make API call
        extra_body = {
            "top_k": config.rollout.top_k,
            "chat_template_kwargs": {"enable_thinking": config.rollout.enable_thinking},
        }
        if config.model.use_sglang:
            if config.model.use_gptoss:
                extra_body["separate_reasoning"] = True
            else:
                extra_body["separate_reasoning"] = False
        completion_kwargs = {
            "model": model_name,
            "messages": messages,
            "temperature": config.rollout.temperature,
            "top_p": config.rollout.top_p,
            "extra_body": extra_body
        }
        # Only add max_tokens if it's a valid positive integer
        if hasattr(config.rollout, 'response_length') and config.rollout.response_length:
            try:
                max_tokens = int(config.rollout.response_length)
                if max_tokens > 0:
                    completion_kwargs["max_tokens"] = max_tokens
            except (ValueError, TypeError):
                raise ValueError(f"Invalid response length: {config.rollout.response_length}")
        
        if config.model.use_gptoss:
            completion_kwargs["reasoning_effort"] = config.rollout.reasoning_effort
        response = client.chat.completions.create(**completion_kwargs)
        
        # Handle flexible_think logic
        if flexible_think and response.choices[0].finish_reason == "length":
            print(colored("⚡ Flexible think triggered: max tokens reached, extending generation...", "yellow"))
            generated_text = response.choices[0].message.content
            has_thinking_close_tag = "</thinking>" in generated_text
            
            # Prepare for continuation
            continuation_messages = messages.copy()
            appended_text = ""
            
            if not has_thinking_close_tag:
                # Append the transition text
                print(colored("  → No </thinking> tag found, appending transition text", "yellow"))
                appended_text = "Considering the limited time by the user, I have to directly give the required response based on the reasoning till now directly.\n</thinking>.\n\n"
                continuation_text = generated_text + appended_text
                continuation_messages.append({
                    "role": "assistant",
                    "content": continuation_text
                })
            else:
                # Just continue without appending
                print(colored("  → </thinking> tag found, continuing without appending", "yellow"))
                continuation_messages.append({
                    "role": "assistant",
                    "content": generated_text
                })
            
            # Make continuation call with 2k tokens
            print(colored(f"  → Making continuation call (max_tokens=2000)...", "cyan"))
            continuation_kwargs = completion_kwargs.copy()
            continuation_kwargs["messages"] = continuation_messages
            continuation_kwargs["max_tokens"] = 2000
            
            continuation_response = client.chat.completions.create(**continuation_kwargs)
            continuation_generated_text = continuation_response.choices[0].message.content
            
            # Combine the responses
            final_text = generated_text + appended_text + continuation_generated_text
            print(colored(f"  ✓ Flexible think complete: combined {len(generated_text)} + {len(appended_text)} + {len(continuation_generated_text)} = {len(final_text)} chars", "green"))
            
            # Create a modified response object with the combined text
            response.choices[0].message.content = final_text
        
        return response
        
    except Exception as e:
        raise Exception(f"API request failed: {str(e)}")


