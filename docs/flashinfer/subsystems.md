---
number: "2.3"
summary: "The parts of the repository beyond the core paged attention path: other attention wrappers, MLA, cascade, sampling, rope and norm, GEMM and MoE, and communication. For each, the entry points and where the kernels live."
depth: [1, 3]
minutes: 9
revision: 4f2f8ae0
status: Draft
repo: flashinfer-ai/flashinfer
---

# Subsystems

!!! note "The short version"
    The paper covers attention only. The repository at version 0.7.8 holds much more: other attention wrappers (POD, a holistic batch wrapper, MLA, block-sparse), the cascade merge, sampling, rope and norm kernels, GEMM, fused MoE and communication. This article lists each with its public entry points and the place its kernels live. It describes what the code and docstrings state, and does not go into kernel internals.

This article is a guided list. Level 1 gives the map. Level 2 goes through each subsystem. Level 3 notes how the pieces share infrastructure and where this article stops.
Paper section numbers refer to arXiv 2501.01005. Only the attention items below are in the paper.

## The map {.level .level-1}

| Subsystem | Python entry points | In the paper? |
|---|---|---|
| Attention: prefill and decode | `single_prefill_with_kv_cache`, the batch wrappers in `prefill.py` and `decode.py` | Yes (Sec 3) |
| Mixed batches | `PODWithPagedKVCacheWrapper`, `BatchAttention` | No |
| MLA | `BatchMLAPagedAttentionWrapper` in `flashinfer/mla/` | No |
| Cascade and merge | `merge_state`, `merge_states`, `MultiLevelCascadeAttentionWrapper` | Yes, as composable formats (Sec 3.1.2) |
| Block-sparse | `BlockSparseAttentionWrapper` | Yes, as the format (Sec 3.1.1) |
| Sampling | `top_p_sampling_from_probs`, `top_k_top_p_sampling_from_probs`, ... | No |
| Rope and norm | `apply_rope_*`, `rmsnorm`, `fused_add_rmsnorm` | Rope: a fused example only (Sec 4.3) |
| GEMM and MoE | `flashinfer/gemm/`, `flashinfer/fused_moe/` | No |
| Communication | `flashinfer/comm/` | No |

## Subsystem by subsystem {.level .level-2}

### Attention

The core path is covered in [2.1](architecture.md) and [2.2](request-lifecycle.md). The entry points are:

- Single request: `single_prefill_with_kv_cache` ([`prefill.py:1297`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L1297)) and `single_decode_with_kv_cache` ([`decode.py:1097`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/decode.py#L1097)).
- Batches: `BatchPrefillWithPagedKVCacheWrapper` ([`prefill.py:4090`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L4090)), `BatchPrefillWithRaggedKVCacheWrapper` ([`prefill.py:7636`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L7636)) and `BatchDecodeWithPagedKVCacheWrapper` ([`decode.py:1341`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/decode.py#L1341)).
- Kernels: `include/flashinfer/attention/prefill.cuh` and `decode.cuh`, with Hopper versions under `hopper/`. Bindings and templates are in `csrc/batch_prefill*.cu` and `csrc/batch_decode*.cu`.

### Mixed prefill and decode batches

Two wrappers address the mixed batch that the paper lists as a challenge (Sec 1).

- `PODWithPagedKVCacheWrapper` and a batch form implement POD-Attention, which the docstring credits to [arXiv 2410.18038](https://arxiv.org/abs/2410.18038) ([`pod.py:61`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/pod.py#L61), [`pod.py:729`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/pod.py#L729)). The kernels are in `csrc/pod.cu` and `csrc/batch_pod.cu`.
- `BatchAttention` is described as a holistic wrapper that fuses paged prefill and paged decode requests into one kernel launch. It chooses prefill-style or decode-style execution for each request from the ranges in `qo_indptr` and `kv_indptr` ([`attention/_core.py:66`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/attention/_core.py#L66)).

### MLA

`BatchMLAPagedAttentionWrapper` serves DeepSeek-style multi-head latent attention. Its docstring says it is meant for decode and incremental prefill with the matrix-absorbed form of MLA ([`mla/_batch_mla/_wrapper.py:176`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/mla/_batch_mla/_wrapper.py#L176)). It has the same plan and run structure. The C++ entry points are `BatchMLAPagedAttentionPlan` and `BatchMLAPagedAttentionRun` ([`batch_mla_plan.cu:28`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/csrc/batch_mla_plan.cu#L28), [`batch_mla_run.cu:30`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/csrc/batch_mla_run.cu#L30)). The paged-KV append helper has an MLA variant whose docstring says it supports only `ckv=512` and `kpe=64`.

### Cascade and merge

`merge_state` merges the output `V` and the log-sum-exp `S` of two KV segments ([`cascade.py:42`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/cascade.py#L42)). `merge_states` merges many ([`cascade.py:170`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/cascade.py#L170)). `MultiLevelCascadeAttentionWrapper` runs several levels over one paged table and merges them ([`cascade.py:226`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/cascade.py#L226)). Its docstring warns that more levels are not always better, because merging costs time. The kernels are in `cascade.cuh`.

### Block-sparse

`BlockSparseAttentionWrapper` takes a BSR-style `indptr` and `indices` and any block size, and `VariableBlockSparseAttentionWrapper` allows block sizes that vary ([`sparse.py:369`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/sparse.py#L369), [`sparse.py:1659`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/sparse.py#L1659)).

### Sampling

`flashinfer/sampling.py` has fused GPU kernels for the step after the logits: softmax, sampling from probabilities or logits, top-k, top-p, min-p and joint top-k and top-p, probability renormalisation, and `chain_speculative_sampling` ([`sampling.py:1660`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/sampling.py#L1660), [`:2560`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/sampling.py#L2560), [`:3048`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/sampling.py#L3048)). The docstring of the top-p function says it does rejection sampling without an explicit sort. The bindings are in `csrc/flashinfer_sampling_binding.cu`.

### Rope and norm

`apply_rope_inplace` and related functions rotate queries and keys stored as ragged tensors, and compute cos and sin inside the kernel ([`rope.py:456`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/rope.py#L456)). `apply_rope_with_cos_sin_cache` uses precomputed values and is documented as compatible with the SGLang and vLLM implementations ([`rope.py:1178`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/rope.py#L1178)). `rmsnorm` and `fused_add_rmsnorm` are in `flashinfer/norm/` ([`norm/__init__.py:1304`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/norm/__init__.py#L1304), [`:1538`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/norm/__init__.py#L1538)). The paper's only rope content is the fused RoPE-attention kernel of its StreamingLLM experiment (Sec 4.3).

### GEMM and MoE

`flashinfer/gemm/` holds `SegmentGEMMWrapper`, `bmm_fp8` and many low-precision GEMM entry points ([`gemm_base.py:4850`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/gemm/gemm_base.py#L4850), [`:12305`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/gemm/gemm_base.py#L12305)). `flashinfer/fused_moe/` holds `cutlass_fused_moe`, which the docstring describes as expert selection, expert computation and output combination in one operation using CUTLASS ([`fused_moe/core.py:1540`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/fused_moe/core.py#L1540)). The paper does not cover either.

### Communication

`flashinfer/comm/` has all-reduce fusion, all-to-all and related code, with bindings such as `csrc/trtllm_allreduce.cu`. The series did not read these modules beyond the file list.

## How they share infrastructure, and where this article stops {.level .level-3}

- **The same plan and run idea.** The attention, MLA and POD wrappers all take a workspace, plan on the CPU and run on the GPU. The MLA and holistic planners use heaps like the FA3 planner of [2.1](architecture.md).
- **The same build system.** Every subsystem that has a C++ or CUDA part is built through `flashinfer/jit/`, one module for each configuration. [C.2](hardware-and-build.md) covers the cache and the prebuilt packages.
- **Not all backends are FlashInfer's own.** Some wrappers route to cuDNN, CUTLASS, TensorRT-LLM generated kernels or CuTe DSL kernels. The backend names are in [C.2](hardware-and-build.md).
- **Not checked.** The series did not read the MoE, GEMM and communication kernels, and does not claim how they perform or when to choose one backend over another. For those, read the API pages under `docs/api/` and the design notes under `docs/design_docs/`.
