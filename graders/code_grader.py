"""
Code grader: runs LLM-generated code against unit tests and returns a bool.

Used at inference time only — there is no RL training in this repository.
"""
import json
import multiprocessing
import re
import time
from multiprocessing import Manager
from typing import List, Dict, Union

from graders.code_utils.livecodebench import run_test as lcb_run_test
from graders.code_utils.stdio_runner import run_test as stdio_run_test


def extract_code_from_model(model_response: str):
    """
    Extracts the code from a Markdown-style code block in an LLM output.

    Parameters:
        model_response (str): The text output from the LLM.

    Returns:
        str: The extracted code, or an empty string if no code block is found.
    """
    code_blocks = re.findall(r"```(?:\w+)?\n(.*?)```", model_response, re.DOTALL)
    if not code_blocks:
        return None
    return code_blocks[-1].strip()



def check_correctness(
        tests: Union[List[Dict[str, str]], Dict[str, List[str]]], code: str, test_fn, 
        timeout_per_test: int = 12, max_tests: int = 15, disable_multiprocessing: bool = False) -> bool:
    """
    Check if generated code passes all test cases within a timeout period.

    Args:
        tests: Test cases in either list of dictionaries or dictionary of lists format
        code: Generated code to test
        test_fn: Function to run tests
        timeout_per_test: Maximum execution time per test in seconds before killing process
        max_tests: Maximum number of tests to run
        disable_multiprocessing: Whether to disable multiprocessing (for nested multiprocessing contexts)

    Returns:
        bool: True if all tests pass, False otherwise

    Raises:
        AssertionError: If test results list is empty
    """
    def evaluate_code(tests, generation, debug, test_results, test_fn):
        """Helper function to run tests in separate process."""
        try:
            result = test_fn(tests, test=generation, debug=debug, timeout=timeout_per_test)
            if test_results is not None:
                test_results.append(result)
            return result
        except Exception as e:
            print(f"Error in evaluate_code: {e}")
            if test_results is not None:
                test_results.append(None)
            return None
    
    if isinstance(tests, list):
        total_tests = len(tests)
        if total_tests > max_tests:
            # Sort indices by test input length and take the max_tests longest ones
            selected_indices = sorted(range(total_tests), key=lambda i: len(tests[i]['input']), reverse=True)[:max_tests]
            tests = [tests[i] for i in selected_indices]
        num_tests = len(tests)
    else:
        total_tests = len(tests['inputs'])
        if total_tests > max_tests:
            # Select the tests with the longest input length.
            selected_indices = sorted(range(total_tests), key=lambda i: len(tests['inputs'][i]), reverse=True)[:max_tests]
            # Create a new dict with only the selected test cases
            selected_tests = {
                'inputs': [tests['inputs'][i] for i in selected_indices],
                'outputs': [tests['outputs'][i] for i in selected_indices]
            }
            tests = selected_tests
        num_tests = len(tests['inputs'])
    
    manager = Manager()
    test_results = manager.list()
    
    # Calculate total timeout: timeout per test * number of tests + buffer
    total_timeout = timeout_per_test * num_tests + 10
    
    process = multiprocessing.Process(
        target=evaluate_code,
        args=(tests, code, False, test_results, test_fn)
    )
    process.start()
    process.join(timeout=total_timeout)

    if process.is_alive():
        process.kill()
        process.join(timeout=2)  # Give 2 seconds for cleanup after kill
        if process.is_alive():
            # Force terminate if still alive
            process.terminate()
            process.join(timeout=1)
    test_results = test_results[:]
    if len(test_results) == 0:
        return False
    #assert len(test_results) == 1, f"Expected exactly one test result, but got {test_results}"
    test_results = test_results[0]
    test_results = [r==True for r in test_results]
    return all(test_results)


def postprocess_lcb_sample(sample):
    sample_inputs = [sample['input'] for sample in sample]
    sample_outputs = [sample['output'] for sample in sample]
    
    sample_dict = {
        'inputs': sample_inputs,
        'outputs': sample_outputs,
    }
    
    if sample[0].get("testtype") == "functional":
        metadata = sample[0].get("metadata", {})
        fn_name = metadata.get("func_name", None)
        assert fn_name is not None, f"Function name is not found, check if your LCB data is preprocessed correctly: {metadata}"
        # Fill in the blank
        sample_dict['fn_name'] = fn_name
    
    sample = {
        'input_output': json.dumps(sample_dict),
    }
    return sample

def lcb_check_correctness_v2(sample, generation, timeout=6, debug=False, disable_multiprocessing=False):
    """Check correctness of code generation with a global timeout.
    The global timeout is to catch some extreme/rare cases not handled by the timeouts
    inside `run_test`
    
    Args:
        sample: Test sample data
        generation: Generated code to test
        timeout: Timeout in seconds
        debug: Whether to enable debug mode
        disable_multiprocessing: Whether to disable multiprocessing (for nested multiprocessing contexts)
    """
    assert len(sample) >= 1, "Sample must contain at least one test case"
    sample = postprocess_lcb_sample(sample)

    # Calculate the global timeout consistently across both paths
    num_inputs = len(json.loads(sample["input_output"])["inputs"])
    global_timeout = (timeout + 1) * num_inputs + 5

    # Original multiprocessing logic
    manager = multiprocessing.Manager()
    result = manager.list()
    metadata_list = manager.list()

    def _temp_run(sample, generation, debug, result, metadata_list, timeout):
        res, metadata = lcb_run_test(sample, test=generation, debug=debug, timeout=timeout)
        result.append(res)
        metadata_list.append(metadata)

    p = multiprocessing.Process(
        target=_temp_run,
        args=(sample, generation, debug, result, metadata_list, timeout),
    )
    p.start()
    p.join(timeout=global_timeout)
    
    if p.is_alive():
        p.kill()
        p.join(timeout=2)  # Give 2 seconds for cleanup after kill
        if p.is_alive():
            # Force terminate if still alive
            p.terminate()
            p.join(timeout=1)
    if not result:
        # consider that all tests failed
        result = [[-1 for i in range(num_inputs)]]
        if debug:
            print(f"global timeout")
    if not result:
        return False
    # Check if all elements in result[0] are True
    return all(x == True for x in result[0])

def grade_code(data_source: str, llm_solution: str, ground_truth: Dict,
               disable_multiprocessing: bool = False, **kwargs) -> bool:
    """
    Evaluate a code solution against the dataset's unit tests.

    Args:
        data_source:    Dataset name (e.g. "livecodebench", "code_contests").
        llm_solution:   The model's full response text (Markdown code block expected).
        ground_truth:   Dict containing the unit-test payload for this problem.

    Returns:
        True iff the extracted code passes all test cases.
    """
    if ground_truth is None:
        print("No tests found in metadata")
        return False

    model_code = extract_code_from_model(llm_solution)
    if model_code is None:
        return False

    assert not disable_multiprocessing, "disable_multiprocessing is not supported for code grading"

    if data_source == "code_contests":
        return check_correctness(ground_truth, model_code, stdio_run_test,
                                 disable_multiprocessing=disable_multiprocessing)
    if data_source in ("livecodebench", "livecodebench_v6"):
        return lcb_check_correctness_v2(ground_truth, model_code, debug=False,
                                        disable_multiprocessing=disable_multiprocessing)
    raise ValueError(f"Unsupported dataset: {data_source}")

