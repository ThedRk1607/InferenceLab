# vLLM V1 scheduler & block manager — source reading notes

> Read the source, answer in your own words. This is the "I understand what I'm serving"
> evidence that separates an inference engineer from a benchmark runner.

**Files to read**
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/kv_cache_manager.py`
- `vllm/v1/core/block_pool.py`
- `vllm/v1/worker/gpu_model_runner.py` (the consumer of the scheduler output)

## Questions

1. What are the two queues in the scheduler, and what moves a request between them?
2. What is a `SchedulerOutput` and what does it contain?
3. How does the block manager allocate blocks for a new request? What is a block table?
4. What happens when the KV cache is full — what is preemption, and how does it work?
5. How does chunked prefill change scheduling?
6. How does prefix caching work (block hashing)? What is a cache hit worth?
7. Where does `num_requests_waiting` come from, and what does it tell you?

## My answers

### 1. Two queues
_(write here)_

### 2. SchedulerOutput
_(write here)_

### 3. Block allocation & block table
_(write here)_

### 4. Preemption
_(write here)_

### 5. Chunked prefill
_(write here)_

### 6. Prefix caching
_(write here)_

### 7. num_requests_waiting
_(write here)_

## What surprised me
_(write here — this is the sentence you say in the interview)_
