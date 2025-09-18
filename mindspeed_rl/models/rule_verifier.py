import re
import gc
import time
import multiprocessing as mp
from multiprocessing import Process, Queue
from concurrent.futures import ProcessPoolExecutor, TimeoutError
import threading
import logging

import torch
from mathruler.grader import extract_boxed_content, grade_answer

from mindspeed_rl.utils.loggers import Loggers
from mindspeed_rl.utils.math_eval_toolkit.grader import math_equal
from mindspeed_rl.utils.math_eval_toolkit.parser import extract_answer
from mindspeed_rl.utils.utils import mstx_timer_decorator
from mindspeed_rl.models.math_dapo import compute_score

from mindspeed_rl.models.code_utils import check_correctness_common_evaluate
import json
import ast
import asyncio
import psutil
import os
from functools import partial
from concurrent.futures import ProcessPoolExecutor

logger = Loggers("Rule verify")


class GlobalProcessPool:
    _instance = None
    _lock = threading.Lock()

    def __init__(self, max_workers=16, reset_threshold=100000):
        self.max_workers = max_workers
        self.reset_threshold = reset_threshold
        self.task_counter = 0
        self.executor = None
        self.logger = logging.getLogger(__name__)
        self._initialize_executor()

    def _initialize_executor(self):
        """Initialize a new ProcessPoolExecutor and reset task counter."""
        if self.executor is not None:
            self.executor.shutdown(wait=False)
            self.executor = None
            gc.collect()
        self.executor = ProcessPoolExecutor(max_workers=self.max_workers)
        self.task_counter = 0
        self.logger.warning(f"Initialized ProcessPoolExecutor with {self.max_workers} workers")

    @classmethod
    def get_instance(cls, max_workers=16, reset_threshold=100000) -> 'GlobalProcessPool':
        """Get or create the singleton instance of GlobalProcessPool."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls(max_workers=max_workers, reset_threshold=reset_threshold)
        return cls._instance

    def submit(self, fn, *args, **kwargs):
        """
        Submit a task to the executor with automatic recovery and periodic reset.

        Args:
            fn: Function to execute
            *args: Positional arguments for the function
            **kwargs: Keyword arguments for the function

        Returns:
            Future object representing the computation
        """
        try:
            if self.executor is None:
                with self._lock:
                    self._initialize_executor()
            return self.executor.submit(fn, *args, **kwargs)
        except Exception as e:
            self.logger.warning(f"Process pool broken, recreating: {str(e)}")
            with self._lock:
                self._initialize_executor()
            return self.executor.submit(fn, *args, **kwargs)

global_executor = GlobalProcessPool.get_instance(max_workers=16)


def batch_decode_parallel(tokenizer, input_ids, batch_size=100, max_workers=16):
    """使用concurrent.futures进行并行解码"""
    batches = [input_ids[i:i + batch_size] for i in range(0, len(input_ids), batch_size)]
    decode_func = partial(tokenizer.batch_decode, skip_special_tokens=True)
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(decode_func, batches))
    
    return [item for sublist in results for item in sublist]


@mstx_timer_decorator
def compute_verifier_score(batch, megatron_config, rl_config, tokenizer, ignore_token=-100):
    start_time = time.time()
    question = batch["prompts"]
    indexes = [i for i in range(0, question.size(0), rl_config.n_samples_per_prompt)]
    question = question[indexes]
    responses = torch.where(batch["responses"] == ignore_token, tokenizer.eos_token_id, batch["responses"])

    start_time = time.time()
    str_question = tokenizer.batch_decode(question, skip_special_tokens=True)
    str_responses = tokenizer.batch_decode(responses, skip_special_tokens=True)
    logger.info(f"Total time for decoding prompts and responses: {time.time() - start_time:.2f} seconds")

    reward_index = batch["response_length"]

    logger.info("=" * 50)
    logger.info(">>>>>>>>>> User:\n")
    logger.info(str_question[0])
    logger.info(">>>>>>>>>> Assistant:\n")
    logger.info(str_responses[0])

    extra_data = {}

    # decode dataset_additional_keys and print the demo
    if hasattr(megatron_config, "dataset_additional_keys"):
        for k in megatron_config.dataset_additional_keys:
            start_time = time.time()
            extra_data[k] = batch_decode_parallel(tokenizer, batch[k], batch_size=64, max_workers=16)
            logger.info(f"Total time for decoding additional key ({k}) by parallel: {time.time() - start_time:.2f} seconds")

            logger.info(f">>>>>>>>>> {k}")
            logger.info(extra_data[k][0])

    logger.info("=" * 50)

    scores, metrics = verifier(str_responses, extra_data, rl_config)

    if rl_config.overlong_buffer_enable:
        overlong_buffer_len = rl_config.overlong_buffer
        expected_len = rl_config.rollout_max_tokens - overlong_buffer_len
        exceed_len = [min(length.item() - expected_len, overlong_buffer_len) for length in batch["response_length"]]
        overlong_penalty_factor = rl_config.overlong_buffer_penalty_factor
        overlong_reward = [min(-length / overlong_buffer_len * overlong_penalty_factor, 0) for length in exceed_len]
        scores = [score + reward for score, reward in zip(scores, overlong_reward)]

    scores = torch.tensor(
        scores,
        dtype=torch.float32,
        device=reward_index.device
    )
    scores = scores.reshape(reward_index.shape)

    end_time = time.time()
    metrics["timing/rule_reward"] = [round(end_time, 4), round(start_time, 4)]
    metrics["start_time/rule_reward"] = [round(start_time, 4)]
    metrics["end_time/rule_reward"] = [round(end_time, 4)]


    return scores, metrics


def verifier(responses, data, config, **kwargs):
    """
    User-defined verifier scoring process.

    Parameters:
    ----------
    responses(List[`str`]):
        Actor rollout answers.
    labels(List[`str`]):
        Ground Truth.
    infos(List[`str`], *optional*):
         Additional usable information loaded from the dataset.

    Return:
        scores(List[`float`]): Final scores.
    """
    logger.info(f"compute_verifier_score: verifier start")
    rule_verifier_function = {
        "acc": accuracy_reward,
        "format": format_reward,
        "step": reasoning_steps_reward,
        "strict_format": strict_format_reward,
        "base_acc": base_model_accuracy_reward,
        "math_17k_acc": math_17k_accuracy_reward,
        "acc_for_dapo": accuracy_reward_for_dapo,
        "acc_for_ppo": ppo_accuracy_reward,
        "code_sandbox": code_sandbox_reward_parallel,
    }

    # data have already been decoded
    labels = data["labels"]
    rewards = [0.0] * len(labels)
    metrics = {}

    verifier_function = config.verifier_function
    verifier_weight = config.verifier_weight

    for idx, fun_verifier in enumerate(verifier_function):
        if fun_verifier not in rule_verifier_function:
            continue
        
        # For code_sandbox
        if fun_verifier == "code_sandbox":
            # recover the reward_model attribute value from str to dict
            reward_models = [ast.literal_eval(item) for item in data["reward_model"]]  # List[dict]
            test_cases_list = [json.loads(item["ground_truth"]) for item in reward_models]  # List[dict]
            
            # request_timeout = compile_timeout (timeout) + run_timeout (timeout) + API_TIMEOUT
            scores = rule_verifier_function[fun_verifier](
                sequences=responses,
                answers=labels,
                sandbox_fusion_url=config.sandbox_fusion_url,
                test_cases_list=test_cases_list,
                timeout=config.sandbox_timeout,
                num_processes=config.reward_computing_num_processes,
                process_timeout=config.reward_computing_process_timeout,
            )
        else:
            scores = rule_verifier_function[fun_verifier](sequences=responses, answers=labels)

        metrics[f'{fun_verifier}_rewards/mean'] = scores
        rewards = [all_score + tmp_score * verifier_weight[idx]
                  for all_score, tmp_score in zip(rewards, scores)]
    logger.info(f"compute_verifier_score: verifier end")
    return rewards, metrics


def base_acc_worker(sequence, answer, timeout=False):
    format_correct = _validate_response_structure(sequence)
    ext_answer = extract_answer(pred_str=sequence, data_name="math")
    box_match = 0.0
    if math_equal(prediction=ext_answer, reference=answer, timeout=False) and format_correct:
        box_match = 1.0
    return box_match


def base_acc_subprocess(prediction, reference, timeout_seconds=1):
    try:
        future = global_executor.submit(base_acc_worker, prediction, reference)
        result = future.result(timeout=timeout_seconds)
        return result
    except TimeoutError:
        return 0.0
    except Exception as e:
        return 0.0


def new_format_and_acc(sequence, answer):
    pattern = re.compile(r"<think>.*</think>.*<answer>.*\\boxed\{.*\}.*</answer>", re.DOTALL)
    format_match = re.fullmatch(pattern, sequence)

    extract_output = extract_boxed_content(sequence)
    if grade_answer(extract_output, answer) and format_match:
        return 1.0
    else:
        return 0.0


def base_model_accuracy_reward(sequences, answers, *args, **kwargs):
    scores = []
    for sequence, answer in zip(sequences, answers):
        box_match = new_format_and_acc(sequence, answer)
        scores.append(box_match)

    return scores


def accuracy_reward_for_dapo(sequences, answers, *args, **kwargs):
    scores = []
    for sequence, answer in zip(sequences, answers):
        box_match = compute_score(sequence, answer)
        scores.append(box_match)

    return scores


def new_acc(sequence, answer):
    extract_output = extract_boxed_content(sequence)
    if grade_answer(extract_output, answer):
        return 1.0
    else:
        return 0.0


def math_17k_accuracy_reward(sequences, answers, *args, **kwargs):
    scores = []
    for sequence, answer in zip(sequences, answers):
        box_match = new_acc(sequence, answer)
        scores.append(box_match)

    return scores


def ppo_accuracy_reward(sequences, answers, *args, **kwargs):
    scores = []
    for sequence, answer in zip(sequences, answers):
        box_match = math_acc_reward(sequence, answer)
        scores.append(box_match)

    return scores


def acc_worker(sequence, answer, timeout=False):
    model_output = re.sub(r'^.*?<\|im_start\|>assistant', '<|im_start|>assistant', sequence, flags=re.DOTALL,
                              count=1)
    stop_words = ["</s>", "<|im_end|>", "<|endoftext|>"]
    for stop_word in stop_words:
        if stop_word in model_output:
            model_output = model_output.split(stop_word)[0].strip()
    ext_answer = extract_answer(pred_str=model_output, data_name="math")

    if ext_answer:
        if math_equal(prediction=ext_answer, reference=answer, timeout=False):
            box_match = 1.0
        else:
            box_match = -0.5

        if "boxed" not in model_output:
            box_match = -1.0
    else:
        box_match = -1.0
    return box_match


def acc_subprocess(prediction, reference, timeout_seconds=1):
    try:
        future = global_executor.submit(acc_worker, prediction, reference)
        result = future.result(timeout=timeout_seconds)
        return result
    except TimeoutError:
        return 0.0
    except Exception as e:
        return 0.0


def accuracy_reward(sequences, answers, *args, **kwargs):
    scores = []

    for sequence, answer in zip(sequences, answers):
        box_match = acc_subprocess(sequence, answer)
        scores.append(box_match)

    return scores


def compute_score_code_sandbox(sandbox_fusion_url, concurrent_semaphore, completion, test_cases, continuous=False, timeout=30):
    # remove <think>.*</think> tags if they exist
    completion = re.sub(r'<think>.*?</think>', '', completion, flags=re.DOTALL).strip()
    solution = completion
    language_str = re.search(r'```(\w+)', completion)
    if language_str:
        language = language_str.group(1).strip()
    else:
        # Default to Python if no language is specified
        language = "python"
        
    try:
        if not isinstance(test_cases, dict):
            try:
                test_cases = json.loads(test_cases)
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse test_cases JSON: {e}")
                return 0.0, [{"error": "Invalid test_cases JSON format"}]

        if not test_cases or "input" not in test_cases or "output" not in test_cases:
            logger.error("Invalid test_cases structure.")
            logger.error(f"{test_cases}")
            return 0.0, [{"error": "Invalid test_cases structure (missing inputs/outputs)"}]

        # Check all test cases
        # Note: The return value of check_correctness might need adaptation here
        # Assume check_correctness returns (results_list, metadata_list)
        # results_list contains True, False, or error codes (-1, -2, -3, etc.)
        res_list, metadata_list = check_correctness_common_evaluate(sandbox_fusion_url=sandbox_fusion_url, in_outs=test_cases, generation=solution, timeout=timeout, concurrent_semaphore=concurrent_semaphore, language=language)

        # Calculate score
        if not res_list:  # If there are no results (e.g., invalid input)
            return 0.0, metadata_list

        score = metadata_list[0].get("score", 0.0)  # Default to 0.0 if score not found
        final_metadata = metadata_list

    except Exception as e:
        # logger.error(f"Error during compute_score: {e}")
        # traceback.print_exc()
        score = 0.0
        # Try to return partial metadata if available, otherwise return error info
        final_metadata = metadata_list if "metadata_list" in locals() else [{"error": f"Unhandled exception: {e}"}]

    # Ensure float and list are returned
    return float(score), final_metadata if isinstance(final_metadata, list) else [final_metadata]


def _sandbox_worker(completion, test_cases, sandbox_fusion_url, timeout):
    score, _ = compute_score_code_sandbox(
        sandbox_fusion_url=sandbox_fusion_url,
        concurrent_semaphore=None,
        completion=completion,
        test_cases=test_cases,
        continuous=False,
        timeout=timeout
    )
    return score


async def single_compute_sandbox_score(completion, test_cases, sandbox_fusion_url, timeout, process_timeout, executor):
    loop = asyncio.get_running_loop()
    try:
        # 使用 functools.partial 将所有参数绑定到工作函数上
        task_func = partial(_sandbox_worker, completion, test_cases, sandbox_fusion_url, timeout)
        
        # 将任务提交到进程池中执行
        # 为 asyncio 的超时设置一个稍长的缓冲时间，以捕获完全卡死的进程
        future = loop.run_in_executor(executor, task_func)
        return await asyncio.wait_for(future, timeout=process_timeout)
    except asyncio.TimeoutError:
        logger.error(f"[Multiprocess for Reward] [Process Timeout ({process_timeout})]: code: {completion[:80]} ...")
        return None  # 为超时的任务返回默认值
    except Exception as e:
        logger.error(f"[Multiprocess for Reward] [Process Error]: {e}, code: {completion[:80]} ...")
        return None  # 为失败的任务返回默认值


async def parallel_compute_sandbox_score_async(sequences, test_cases_list, sandbox_fusion_url, timeout, process_timeout, num_processes):
    logger.info(f"[Multiprocess for Reward] Starting parallel computation with {num_processes} processes for {len(sequences)} tasks")
    with ProcessPoolExecutor(max_workers=num_processes) as executor:
        try:
            # 为所有序列创建异步任务
            tasks_async = [
                single_compute_sandbox_score(seq, tc, sandbox_fusion_url, timeout, process_timeout, executor)
                for seq, tc in zip(sequences, test_cases_list)
            ]
            # 并发执行所有任务
            results = await asyncio.gather(*tasks_async, return_exceptions=False)
        except Exception as e:
            logger.error(f"[Exception from ProcessPoolExecutor]: {e}")
            raise
        finally:
            # 确保所有子进程都被终止，防止僵尸进程
            terminated_count = 0
            for pid, proc in executor._processes.items():
                try:
                    p = psutil.Process(pid)
                    p.terminate()
                    try:
                        p.wait(timeout=5)
                    except psutil.TimeoutExpired:
                        p.kill()
                    terminated_count += 1
                except psutil.NoSuchProcess:
                    pass # 进程已经自己退出了
                except Exception as e:
                    logger.error(f"[Multiprocess for Reward] [Shutdown] Failed to terminate process {pid}: {e}")
            logger.info(f"[Multiprocess for Reward] [Shutdown Error] {terminated_count} subprocesses have been terminated.")

    # 处理返回结果
    scores = []
    for result in results:
        if isinstance(result, (int, float)):
            scores.append(float(result))
        else:
            # 对于超时或失败的任务 (result is None)，返回一个默认分数 0.0
            scores.append(0.0)
    return scores


def code_sandbox_reward_parallel(sequences, answers, *args, **kwargs):
    sandbox_fusion_url = kwargs.get("sandbox_fusion_url", "")
    test_cases_list = kwargs.get("test_cases_list", [])
    timeout = kwargs.get("timeout", 30)
    num_processes = kwargs.get("num_processes", 8)
    process_timeout = kwargs.get("process_timeout", 300)
    
    if not sandbox_fusion_url:
        raise ValueError("sandbox_fusion_url 必须在 kwargs 中提供")

    if not sequences:
        return []
    
    # 创建并管理 asyncio 事件循环
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        scores = loop.run_until_complete(
            parallel_compute_sandbox_score_async(
                sequences=sequences,
                test_cases_list=test_cases_list,
                sandbox_fusion_url=sandbox_fusion_url,
                timeout=timeout,
                process_timeout=process_timeout,
                num_processes=num_processes
            )
        )
    finally:
        loop.close()

    return scores


def _validate_response_structure(processed_str: str) -> bool:
    """Performs comprehensive validation of response structure.

    Args:
        processed_str: Processed response string from the model

    Returns:
        Boolean indicating whether all formatting requirements are met
    """
    validation_passed = True

    tags = {
        'think_start': ('<think>', 1),
        'think_end': ('</think>', 1),
        'answer_start': ('<answer>', 1),
        'boxed_start': (r'\\boxed\{.*?\}', 1),
        'answer_end': ('</answer>', 1)
    }

    positions = {}
    for tag_name, (tag_str, expected_count) in tags.items():
        if tag_name == 'boxed_start':
            match = re.findall(tag_str, processed_str)
            count = len(match)
            pos = re.search(tag_str, processed_str)
            if pos is not None:
                positions[tag_name] = re.search(tag_str, processed_str).start()
            else:
                positions[tag_name] = -1
        else:
            count = processed_str.count(tag_str)
            positions[tag_name] = processed_str.find(tag_str)

        if count != expected_count:
            validation_passed = False

    misplace_think = positions.get('think_start') > positions.get('think_end') or positions.get('think_end') > positions.get('answer_start')
    misplace_answer = positions.get('answer_start') > positions.get('boxed_start') or positions.get('boxed_start') > positions.get('answer_end')
    missing_format = not processed_str.startswith('<think>') or not processed_str.endswith('</answer>')
    if (misplace_think
            or misplace_answer or missing_format):
        validation_passed = False
    else:
        pass

    return validation_passed


def strict_format_worker(sequence, timeout=False):
    box_match = -0.5
    format_correct = _validate_response_structure(sequence)
    if format_correct:
        box_match = 1.0
    return box_match


def strict_format_subprocess(prediction, timeout_seconds=1):
    try:
        future = global_executor.submit(strict_format_worker, prediction)
        result = future.result(timeout=timeout_seconds)
        return result
    except TimeoutError:
        return 0.0
    except Exception as e:
        return 0.0


def strict_format_reward(sequences, *args, **kwargs):
    """
    Reward function that checks if the completion has a specific format.

    Args:
        sequences: A list of sequences, where each completion is a tuple containing a list of dictionaries.
                     Each dictionary should have a "content" key with the text to be checked.

    Returns:
        A list of floats, where each float is 1.0 if the corresponding completion matches the required format,
        and 0.0 otherwise.

    Raises:
        ValueError: If the input sequences are not in the expected format.
    """

    scores = []
    for completion in sequences:
        reward = strict_format_subprocess(completion)
        scores.append(reward)

    return scores


def format_reward(sequences, *args, **kwargs):
    """
    Reward function that checks if the completion has a specific format.

    Args:
        sequences: A list of sequences, where each completion is a tuple containing a list of dictionaries.
                     Each dictionary should have a "content" key with the text to be checked.

    Returns:
        A list of floats, where each float is 1.0 if the corresponding completion matches the required format,
        and 0.0 otherwise.

    Raises:
        ValueError: If the input sequences are not in the expected format.
    """
    pattern = r"^<think>.*?</think>\s*<answer>.*?</answer>$"

    if not isinstance(sequences, list):
        raise ValueError("Input sequences must be a list.")

    scores = []
    for completion in sequences:
        if re.match(pattern, completion, re.DOTALL | re.MULTILINE):
            scores.append(1.0)
        else:
            scores.append(0.0)

    return scores


def reasoning_steps_reward(sequences, *args, **kwargs):
    r"""Reward function that checks for clear step-by-step reasoning.
    Regex pattern:
        Step \d+: - matches "Step 1:", "Step 2:", etc.
        ^\d+\. - matches numbered lists like "1.", "2.", etc. at start of line
        \n- - matches bullet points with hyphens
        \n\* - matches bullet points with asterisks
        First,|Second,|Next,|Finally, - matches transition words
    """
    pattern = r"(Step \d+:|^\d+\.|\n-|\n\*|First,|Second,|Next,|Finally,)"
    matches = [len(re.findall(pattern, content)) for content in sequences]
    scores = [min(1.0, count / 3) for count in matches]

    return scores


def math_format_reward(predict_str: str) -> float:
    """
    Reward function that checks if the completion has a specific format for math questions.
    """
    pattern = re.compile(r"<think>.*</think>.*\\boxed\{.*\}.*", re.DOTALL)
    format_match = re.fullmatch(pattern, predict_str)
    return 1.0 if format_match else 0.0


def math_acc_reward(predict_str: str, ground_truth: str) -> float:
    """
    Reward function that checks if the answer is right by `mathruler`.
    """
    answer = extract_boxed_content(predict_str)
    return 1.0 if grade_answer(answer, ground_truth) else 0.0


def math_compute_score(predict_str: str, ground_truth: str, acc_ratio=0.9, format_ratio=0.1) -> float:
    """
    Compute score for math questions by format and accuary reward.
    """
    return acc_ratio * math_acc_reward(predict_str, ground_truth) + format_ratio * math_format_reward(predict_str)


def math_format_and_acc_score(predict_str: str, ground_truth: str, acc_ratio=0.95, format_ratio=0.05) -> float:
    """
    Compute score for math questions by format and accuary reward.
    """
    box_match = extract_boxed_content(predict_str)
    if box_match:
        if grade_answer(answer, ground_truth):
            accuracy_score = 1.0
        else:
            accuracy_score = 0.05
    else:
        accuracy_score = 0.0

    pattern = re.compile(r"<think>.*</think>.*<answer>.*\\boxed\{.*\}.*</answer>", re.DOTALL)
    format_match = re.fullmatch(pattern, sequence)
    if format_match:
        format_score = 1.0
    else:
        format_score = 0.0

    return acc_ratio * accuracy_score + format_ratio * format_score