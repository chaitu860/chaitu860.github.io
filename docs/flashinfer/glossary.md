---
number: "3.1"
summary: "Every term used in the FlashInfer series, defined once and sorted A to Z."
depth: [1, 3]
minutes: 5
revision: 4f2f8ae0
status: Draft
repo: flashinfer-ai/flashinfer
---

# Glossary

!!! note "The short version"
    This page defines the terms of the series in one or two sentences, sorted A to Z. Each article is built in three passes: Overview (what it is and why), How it works (components and order of steps) and Deep dive (internals, numbers and trade-offs).

| Term | Meaning |
|---|---|
| ALiBi | A position-encoding mode that adds a bias to the attention scores. The code names it `PosEncodingMode.ALIBI`. |
| AOT | Ahead-of-time build. Kernels are compiled before use and shipped as prebuilt artifacts. |
| Attention state | The pair of an attention output O and its log-sum-exp LSE over a set of keys. Two states over disjoint sets merge into one. |
| Backend | The implementation a wrapper uses: `fa2`, `fa3`, `cudnn`, `cutlass`, `trtllm-gen` and others. `auto` lets the code choose. |
| Batch invariance | The property that a request's output does not depend on the rest of the batch. The repository has a `batch_invariant` package and flags for it. |
| BSR | Block-sparse row format. Non-zero entries come in blocks. The paper uses it to describe the KV cache. |
| Block row, B_r | The height of a block in the BSR view. It equals the query tile of the kernel. |
| Block column, B_c | The width of a block. It comes from the cache manager, so it is the page size for a paged cache. |
| Cascade | The repository's name for multi-level shared-prefix attention. Each level attends to part of the KV, and a merge joins the results. The paper calls the idea composable formats. |
| Composable formats | Splitting the KV matrix into several block-sparse matrices, such as a shared prefix and private suffixes (paper Sec 3.1.2). |
| CTA | Cooperative thread array, which is a CUDA thread block. |
| Cubin | A compiled GPU binary. The `flashinfer-cubin` package ships prebuilt ones. |
| CUDA graph | A recorded sequence of GPU launches that can be replayed with little CPU cost. FlashInfer's run step can be captured, and plan cannot. |
| CuTe DSL | A Python DSL for CUTLASS-style kernels. Part of the repository's newer kernels lives in `flashinfer/cute_dsl/`. |
| CUTLASS | NVIDIA's C++ template library for matrix kernels. The paper's templates use CUDA and CUTLASS (Sec 3.2). |
| Decode | The phase that produces one output token at a time. The query length is 1. |
| FA2, FA3 | Kernel families in the style of FlashAttention-2 and FlashAttention-3. FA3 targets Hopper (SM 9.0) and uses WGMMA and TMA. |
| Float workspace | The user-supplied scratch tensor that holds partial outputs and LSE of split KV. |
| GQA | Grouped-query attention. Several query heads share one KV head. g = H_qo / H_kv is the group size. |
| HND | Layout with dimensions (heads, tokens, head dim). |
| indptr | An offset array of length (number of requests + 1) that starts at 0. Request `i` spans `indptr[i]` to `indptr[i+1]`. |
| Integer workspace | The device buffer that holds the plan's index arrays. |
| JIT | Just-in-time compile. FlashInfer builds a kernel module with nvcc the first time it needs it. |
| l_qo, l_kv | The query length and KV length of a request. |
| LSE | Log-sum-exp of the attention scores of a set of keys. |
| Merge | The operator that combines two attention states into the state of the union. Also the kernel that applies it. |
| MLA | Multi-head latent attention, as used in DeepSeek models. |
| MQA | Multi-query attention. All query heads share one KV head. |
| NHD | Layout with dimensions (tokens, heads, head dim). The default. |
| Operational intensity | Arithmetic operations per byte moved. The paper gives it as O(1/(1/l_qo + 1/l_kv)) for attention (Sec 2.1). |
| Page | A fixed-size block of KV tokens in the paged cache. |
| Page table | The three arrays `paged_kv_indices`, `paged_kv_indptr` and `paged_kv_last_page_len` that list a request's pages. |
| Persistent kernel | A kernel whose thread blocks loop over work items on a fixed grid. |
| Plan | The CPU step that decides how to cut and assign the work for a batch. Run once per step. |
| `plan_info` | The list of integers that plan returns. The wrapper stores it and passes it to run. |
| POD | Prefill and decode fused in one attention call (POD-Attention). |
| Prefill | The phase that processes the prompt in parallel. |
| Query tile | The number of query rows one thread block handles. The code calls it `cta_tile_q`. |
| Ragged | Variable-length data packed back to back with an `indptr`, no padding. |
| RoPE | Rotary position embedding. |
| Run | The GPU step that launches the kernel with the plan. Run once per layer. |
| SM 90a | The Hopper architecture target with the `a` suffix. FA3 needs it. |
| Sliding window | A mask that lets a query see only the most recent keys. |
| Soft cap | A bound on the attention logits, applied with tanh. |
| Split-KV | Cutting a long KV sequence into chunks processed by different thread blocks, then merging. |
| Stream-K | A GEMM work-splitting method that the paper cites as the inspiration for its scheduler. |
| TMA | Tensor Memory Accelerator. A Hopper bulk-copy unit. The paper uses it only for contiguous KV (Sec 3.2.1). |
| TVM-FFI | The foreign-function interface through which Python loads the compiled modules. |
| `uri` | The name of a JIT module. It encodes data types, head dimensions and flags and is the cache key on disk. |
| Variant | A struct of hooks that defines one attention flavour, such as a mask or a soft cap. |
| Vector-sparse | A block-sparse format with blocks of width 1 or height 1, such as 16 x 1. |
| WGMMA | Hopper's warpgroup matrix-multiply instruction. |
| Workspace buffer | A scratch buffer the user passes in. The plan and the partial results live in it. |
