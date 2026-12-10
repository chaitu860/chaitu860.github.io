---
number: "2.2"
summary: "How a serving engine calls FlashInfer for one batch: build a wrapper, call plan once per step, call run once per layer, and what each call does down to the kernel launch. Covers paged prefill and decode."
depth: [1, 3]
minutes: 11
revision: 4f2f8ae0
status: Draft
repo: flashinfer-ai/flashinfer
---

# Request lifecycle: from a batch to a kernel

!!! note "The short version"
    The engine owns a wrapper object. For each generation step it calls `plan()` with the batch's index arrays. Plan copies them to the GPU, picks a compiled module, and runs the C++ planner, which returns a list of integers called `plan_info`. For each layer the engine calls `run()` with the query and that layer's KV cache. Run passes `plan_info` to the module, which launches the attention kernel and, if the KV was split, a merge. The series found no vLLM or SGLang call sites for these wrappers in the repository, so the engine side below is the paper's description and the documented API.

This article follows one batch through FlashInfer.
Level 1 gives the sequence. Level 2 lists the steps with the code behind each. Level 3 covers the argument details, the decode variant and the CUDA-graph wrappers.
Read [2.1 Architecture](architecture.md) first for the terms plan, run, workspace and variant.

## Plan once, run per layer {.level .level-1}

The call pattern is the same for prefill and decode. The paper describes it in its programming interface (Sec 3.4). Create a workspace. Make one wrapper for each task configuration. At each step, call `plan` with the sequence lengths. For each layer, call `run`. The paper says plan results can be cached and reused across operators that have the same length specification, and that the same plan serves all layers (Sec 3.3.1, 3.4).

The decode wrapper's docstring shows this loop. It calls `plan(...)` once, then `decode_wrapper.run(q, kv_cache)` for each layer, with the comment "reuse auxiliary data structures for all layers" ([`decode.py:1388-1396`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/decode.py#L1388-L1396)).

<figure class="diagram" id="fig-fi8">
<div class="scroll">
--8<-- "fi-fig-08-call-path.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 8</span><b>From a serving engine's batch to the attention kernel.</b> The paged prefill path. Steps 1 to 5 happen once per step. Steps 6 to 9 happen once per layer. The decode path has the same shape with different function names.</figcaption>
</figure>

## The steps, with the code {.level .level-2}

The engine, not FlashInfer, owns the page table. Before the call it must have allocated pages and built `qo_indptr`, `paged_kv_indptr`, `paged_kv_indices` and `paged_kv_last_page_len` (see [1.1](first-principles.md)). If the step adds new tokens to the cache, the engine or the model code first calls `append_paged_kv_cache`. That function assumes the page arrays already count the new tokens ([`page.py:639`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/page.py#L639), note at [`:744-750`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/page.py#L744-L750)).

### Once per step: plan

| # | What happens | Code |
|---|---|---|
| 1 | The engine calls `plan(qo_indptr, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len, num_qo_heads, num_kv_heads, head_dim_qk, page_size, ...)`. | [`BatchPrefillWithPagedKVCacheWrapper.plan`, `prefill.py:5145`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L5145) |
| 2 | The wrapper copies the index arrays into its persistent device buffers and moves `qo_indptr` to the CPU. | [`prefill.py:5436`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L5436) for the CPU copy |
| 3 | With `backend="auto"`, it picks FA2 or FA3 on the first plan and stores the choice. | [`prefill.py:6195-6203`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L6195-L6203) |
| 4 | It gets the compiled module for the data types and head dimensions. The module is built on a miss. | `get_batch_prefill_module`, [`prefill.py:589`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L589) |
| 5 | It calls the module's `plan` and stores the result as `self._plan_info`. | [`prefill.py:6310`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L6310) |
| 6 | In C++, `BatchPrefillWithKVCachePlan` calls `PrefillPlan`, which fills a `PrefillPlanInfo`, writes the index arrays into the workspace and returns the plan as a list of integers. | [`batch_prefill.cu:47`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/csrc/batch_prefill.cu#L47), [`scheduler.cuh:951`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/scheduler.cuh#L951) |

`plan_info` is opaque to Python. The wrapper keeps it and passes it back to `run`.

### Once per layer: run

| # | What happens | Code |
|---|---|---|
| 7 | The engine calls `run(q, paged_kv_cache_for_this_layer)`. The cache is one tensor with K and V stacked, or a tuple of two. | [`prefill.py:6715`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L6715) |
| 8 | The wrapper sets `sm_scale` to `1/sqrt(head_dim)` if the caller gave none, and folds `q_scale` and `k_scale` into it. | [`prefill.py:7172-7177`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L7172-L7177) |
| 9 | It calls `paged_run` on the module with the buffers, `plan_info`, the page arrays and the output tensors. | [`prefill.py:7548`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L7548) |
| 10 | In C++, `BatchPrefillWithPagedKVCacheRun` reads the plan and chooses the kernel with `DISPATCH_CTA_TILE_Q(plan_info.cta_tile_q, ...)`. | [`batch_prefill_paged.cuh:23`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/csrc/batch_prefill_paged.cuh#L23), [`:149-175`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/csrc/batch_prefill_paged.cuh#L149-L175) |
| 11 | `BatchPrefillWithPagedKVCacheDispatched` launches `BatchPrefillWithPagedKVCacheKernel`. If a temporary buffer for partial results exists, the kernel writes partial outputs there and a merge follows. | [`prefill.cuh:5209`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/prefill.cuh#L5209), [`:4958`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/prefill.cuh#L4958), [`:5192`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/prefill.cuh#L5192) |
| 12 | The output `o`, and the LSE if requested, return to the caller. | |

`paged_run` is exported from the compiled module as a TVM-FFI function ([`batch_prefill_paged_jit_binding.cu:32`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/csrc/batch_prefill_paged_jit_binding.cu#L32)).

## Details and the decode variant {.level .level-3}

### Constructor arguments

The prefill wrapper takes the float workspace buffer, `kv_layout` (default `"NHD"`), `use_cuda_graph`, optional fixed buffers for the index arrays, `backend` (default `"auto"`), `jit_args` and `jit_kwargs` ([`prefill.py:4196`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L4196)). Inside, it allocates the 8 MiB integer workspace and a pair of pinned host buffers that it alternates between plans ([`prefill.py:4484-4495`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L4484-L4495)).

### Decode

`BatchDecodeWithPagedKVCacheWrapper` has the same shape ([`decode.py:1341`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/decode.py#L1341)). Its `plan` ([`decode.py:2238`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/decode.py#L2238)) takes `indptr`, `indices`, `last_page_len` and the head sizes. Its `run(q, paged_kv_cache)` is at [`decode.py:3399`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/decode.py#L3399).

The constructor has a flag, `use_tensor_cores`, that defaults to `False` ([`decode.py:1408-1425`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/decode.py#L1408-L1425)). With it set, the wrapper builds a prefill-style module and runs a prefill kernel for decode. Without it, it builds a decode module and calls `module.run`. The two branches are visible in `plan` ([`decode.py:3115`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/decode.py#L3115) for the tensor-core path, [`:3161`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/decode.py#L3161) for the other) and in `run` ([`:4145`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/decode.py#L4145) and [`:4198`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/decode.py#L4198)). The paper notes that a query tile of 1 runs on CUDA cores and larger tiles run on tensor cores (Sec 3.2.3). The series did not check whether the non-tensor-core decode kernel is that tile-1 case.

The C++ side for the non-tensor-core path is `BatchDecodeWithPagedKVCachePlan` and `BatchDecodeWithPagedKVCacheRun` in [`batch_decode.cu`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/csrc/batch_decode.cu#L129), with the kernel `BatchDecodeWithPagedKVCacheKernel` in [`decode.cuh:629`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/decode.cuh#L629).

### Ragged prefill

When the KV is not paged, `BatchPrefillWithRaggedKVCacheWrapper` replaces the page arrays with a `kv_indptr` ([`prefill.py:7636`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L7636)). The kernel is `BatchPrefillWithRaggedKVCacheKernel` ([`prefill.cuh:3366`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/prefill.cuh#L3366)).

### CUDA graphs

The paper's example captures the `run` calls in a CUDA graph for each batch-size configuration. For each step it calls `plan` on the CPU and then replays the graph (Sec 3.4). In the code, the prefill wrapper has a `use_cuda_graph` flag, and the decode side has a subclass, `CUDAGraphBatchDecodeWithPagedKVCacheWrapper` ([`decode.py:4255`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/decode.py#L4255)). With the flag set, the caller supplies fixed buffers for the index arrays. The batch size must stay the same for the life of the wrapper ([`prefill.py:4228-4235`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L4228-L4235)).

### Where the engines come in

The repository contains FlashInfer's own code and tests. The series found no vLLM or SGLang code in it that calls these wrappers. One survey document in the repo lists SGLang files that use FlashInfer ([`deprecation_survey_v0.7.0.md:83`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/docs/deprecation_survey_v0.7.0.md#L83)), but the series did not check those files. The series therefore states the lifecycle from FlashInfer's side only. How a given engine builds its page arrays and decides when to re-plan is in the engine's repository.
