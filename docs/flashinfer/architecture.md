---
number: "2.1"
summary: "The three designs of FlashInfer mapped to the source: the block-sparse and composable KV format, the JIT-compiled kernel template with attention variants, and the plan/run scheduler. Then the tile sizes, the scheduler details and where the paper and the code differ."
depth: [1, 3]
minutes: 12
revision: 4f2f8ae0
status: Draft
repo: flashinfer-ai/flashinfer
---

# Architecture

!!! note "The short version"
    FlashInfer has three parts. The KV cache is described as block-sparse matrices, so one kernel handles pages, prefixes and ragged batches. The kernel is a C++ template with hooks for the attention variant, and Python compiles a copy for each variant with nvcc on first use. A scheduler runs on the CPU in a plan step, splits long KV and balances the pieces over thread blocks, and leaves its result in a workspace buffer that the GPU run step reads. Each level below stands on its own.

This article shows the parts of FlashInfer and how they connect.
Level 1 gives the picture. Level 2 opens each of the three parts and points at the code. Level 3 gives the tile sizes, the scheduler steps and the places where the code is not the same as the paper.
Paper section numbers refer to arXiv 2501.01005. Code links point at commit `4f2f8ae0`, version 0.7.8.

## Three parts, two languages {.level .level-1}

FlashInfer is a Python package over a header-only CUDA library. The kernels are C++ templates under `include/flashinfer/`. Thin C++ files under `csrc/` wrap them as functions that Python can call. The Python package `flashinfer/` holds the public API, and a `jit/` subpackage that builds the C++ into shared libraries when you first need them.

The three designs of the paper sit on top of this:

1. **A KV format.** The cache is a block-sparse matrix, or a sum of several (paper Sec 3.1). The code calls the paged form `paged_kv_t` and exposes block-sparse and multi-level wrappers.
2. **A kernel template.** One attention kernel is written with hooks. A variant fills in the hooks (paper Sec 3.2). Python renders the variant into source files and builds them.
3. **A scheduler.** A CPU planner decides which thread block does which piece (paper Sec 3.3). The GPU kernel only reads the decision.

A user normally does not touch the C++. A user constructs a wrapper object in Python, calls `plan()` once per step and `run()` once per layer. [2.2 Request lifecycle](request-lifecycle.md) follows one such call.

## The three parts in detail {.level .level-2}

### Part 1: block-sparse and composable KV formats

The paper maps the page table of paged attention and the tree of RadixAttention onto the block-sparse row format. Queries and outputs are ragged tensors without padding. The block height B_r equals the query tile of the kernel. The block width B_c comes from the cache manager, so it is the page size for a paged cache. Any (B_r, B_c) is allowed (paper Sec 3.1.1). Fig. 2 in [1.1](first-principles.md) shows a page table as such a matrix.

**Composable formats.** If many requests share a prefix, one block-sparse matrix is wasteful: every query block loads the prefix again. The paper splits the KV matrix into two. The shared prefix goes in a matrix with a tall block row, so the queries that share it use one load of K and V. The private suffixes go in a matrix with block row 1. Each query gets two attention states, and the merge operator of [1.1](first-principles.md) joins them. The paper stresses that this needs no data movement in the KV cache, only different index arrays (Sec 3.1.2).

<figure class="diagram" id="fig-fi5">
<div class="scroll">
--8<-- "fi-fig-05-composable-formats.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 5</span><b>Shared prefix and unique suffixes.</b> Format A holds the prefix once with a tall block row. Format B holds each suffix with block row 1. A merge joins the two states. The picture follows paper Sec 3.1.2. The request count is an example.</figcaption>
</figure>

In the code:

- `paged_kv_t` is the device-side view of a paged cache ([`page.cuh:38`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/page.cuh#L38)).
- `BlockSparseAttentionWrapper` takes a BSR-style `indptr` and `indices` and any block size (R, C) ([`sparse.py:369`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/sparse.py#L369)).
- `MultiLevelCascadeAttentionWrapper` is the composable form: each level has its own `qo_indptr` and page arrays over one shared paged table ([`cascade.py:226`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/cascade.py#L226), [`kv_layout.rst:180-206`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/docs/tutorials/kv_layout.rst#L180-L206)). The word "cascade" is the repository's name. The paper says "composable formats".
- The merge kernels live in `cascade.cuh`, for example `VariableLengthMergeStates` ([`cascade.cuh:697`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/cascade.cuh#L697)).

### Part 2: a kernel template and JIT-compiled variants

The kernels are templates over a **variant**: a struct that carries the hooks of one attention flavour. The base struct is `AttentionVariantBase` ([`variant_helper.cuh:75`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/variant_helper.cuh#L75)). A variant can override these hooks:

| Hook | What it does | Called in the FA2 prefill kernel |
|---|---|---|
| `LogitsTransform` | Changes a score before softmax. A soft cap or ALiBi bias goes here. | [`prefill.cuh:1956`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/prefill.cuh#L1956) |
| `LogitsMask` | Says whether a (query, key) pair may attend. Causal, window and custom masks go here. | [`prefill.cuh:2009`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/prefill.cuh#L2009) |
| `update_m_d` | Hook on the running softmax statistics. | [`prefill.cuh:2343`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/prefill.cuh#L2343) |
| `OutputTransform` | Scales the final output. | [`prefill.cuh:2356`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/prefill.cuh#L2356) |

A flag, `use_softmax`, turns the softmax off, which the paper uses for the FlashSigmoid example (Sec 3.2.3).

The built-in variant is `DefaultAttention`, a template with four booleans: custom mask, sliding window, logits soft cap and ALiBi ([`variants.cuh:32`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/variants.cuh#L32)). Each combination of booleans, data types and head dimensions is a different compiled module.

**Where the paper and the code differ.** The paper lists six functors: QueryTransform, KeyTransform, ValueTransform, OutputTransform, LogitsTransform and LogitsMask (Sec 3.2.3). In the code, QueryTransform and KeyTransform exist only as macro definitions ([`variant_helper.cuh:29-39`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/variant_helper.cuh#L29-L39)) and a search of `include/`, `csrc/` and `flashinfer/` finds no call to them. No ValueTransform exists. The paper's fused-RoPE example (Sec 4.3) therefore does not map to a query hook in the current code. See [3.2](open-questions.md).

**The JIT flow.** A module is built when a wrapper first needs it, or when the user supplies a variant. Fig. 7 shows the steps.

<figure class="diagram" id="fig-fi7">
<div class="scroll">
--8<-- "fi-fig-07-jit-flow.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 7</span><b>How a JIT module is built and loaded.</b> A Python generator renders Jinja templates into sources, writes a ninja file, builds a shared library with nvcc and loads it through TVM-FFI. The <uri> is the module name. Paths are relative to the workspace directory.</figcaption>
</figure>

The code for each step:

1. A generator such as `gen_customize_single_prefill_module` takes a module name (`uri`), data types, the names of extra tensors and scalars, a variant name and the C++ text of the variant ([`modules.py:1825`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/attention/modules.py#L1825)). The batch form is `gen_customize_batch_prefill_module` ([`modules.py:2081`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/attention/modules.py#L2081)).
2. It renders Jinja templates from `csrc/`, such as `single_prefill_customize_config.jinja`, and copies the binding file. The variant text goes into the config. The files land in the `generated` directory under the workspace ([`env.py:454`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/env.py#L454)).
3. `gen_jit_spec` makes a build spec ([`core.py:760`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/core.py#L760)). `build_and_load()` returns a cached library if one exists, builds with ninja and nvcc if not, and loads the result through TVM-FFI ([`core.py:373`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/core.py#L373)). The ninja file and the library go in `cached_ops/<uri>/` ([`env.py:453`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/env.py#L453)).
4. The loaded module exposes `plan` and `run` functions to Python.

The repository has a worked example of a user variant. The test `test_flash_sigmoid` defines a `FlashSigmoid` struct with `use_softmax = false` and a logits transform, then builds it through this path ([`test_jit_example.py:138`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/tests/utils/test_jit_example.py#L138)). Wrappers accept `jit_args` to use such a module ([`prefill.py:4196`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L4196)).

If `FLASHINFER_DISABLE_JIT` is set, a cache miss raises an error and nothing is built ([`core.py:378`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/core.py#L378)). See [C.2](hardware-and-build.md).

### Part 3: the plan/run scheduler

Plan and run have different jobs.

- **plan** runs on the CPU, once per generation step. It reads the request lengths, decides how to cut the work, and writes the result into a workspace buffer. Several layers reuse the same plan (paper Sec 3.3, 3.4).
- **run** launches the GPU kernel. The kernel reads the plan from the workspace and does the attention. The paper reports that run is compatible with CUDA graphs and plan is not captured, since it runs on the CPU (Sec 3.4).

<figure class="diagram" id="fig-fi6">
<div class="scroll">
--8<-- "fi-fig-06-plan-run-split.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 6</span><b>Plan once per step, run once per layer.</b> The CPU plans, and an asynchronous copy moves the metadata to the GPU workspace. Each layer then runs with the same plan. Run can be captured in a CUDA graph.</figcaption>
</figure>

What the plan decides (paper Sec 3.3.1): the work is cut into tiles of queries and chunks of KV. Long KV is split into chunks, and the kernels reduce partial results with the merge operator. The paper assigns chunks to thread blocks with a cost model, cost = alpha x query length + beta x KV length, and a priority queue. It calls the idea Stream-K-like, with the difference that it uses no atomics, so the result is deterministic. Attention and the merge step run as persistent kernels with a fixed grid, which keeps CUDA graphs valid.

The code splits the work in the same way, but it does not use one algorithm everywhere. Level 3 says where.

## Tile sizes, planner and workspace {.level .level-3}

### Two kernel families

- **FA2** (the FlashAttention-2 style, the general path): `prefill.cuh` holds `SinglePrefillWithKVCacheKernel`, `BatchPrefillWithRaggedKVCacheKernel` ([`:3366`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/prefill.cuh#L3366)) and `BatchPrefillWithPagedKVCacheKernel` ([`:4958`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/prefill.cuh#L4958)). Decode has its own kernel in `decode.cuh` ([`:629`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/decode.cuh#L629)).
- **FA3** (the Hopper kernels with WGMMA and TMA): under `include/flashinfer/attention/hopper/`. The paper says FA2 templates cover Turing through Ada (sm75 to sm89) and FA3 templates target Hopper (Sec 3.2). In the code, FA2 is also the fallback on every GPU that does not qualify for FA3.

Python picks between them in `determine_attention_backend`. It returns `"fa3"` only if the device passes `is_sm90a_supported`, the request needs no custom mask, no position encoding in the kernel and no fp16 QK reduction, and the head dimensions are on a list. Otherwise it returns `"fa2"` ([`utils.py:691`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/utils.py#L691)). The wrappers also accept other backend names. [C.2](hardware-and-build.md) lists them.

### Query tile sizes

The paper lists FA2 query tiles of 1, 16, 32, 64 and 128, with KV tiles of 32, 64 and 128. Its rule is to take the smallest query tile at or above the average query length, with GQA heads fused into that length, then maximise occupancy under register and shared-memory limits (Sec 3.2.2).

The code has a function for the query tile of FA2: `FA2DetermineCtaTileQ`. In outline, for ordinary head dimensions, it returns 128 if the average packed query length is above 64 and the head dimension is below 256. On Ampere or newer it returns 64 if the average is above 16, and otherwise 16 after a shared-memory check. Very large head dimensions (512 and up) take other branches ([`utils.cuh:411`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/utils.cuh#L411)). The dispatch macro accepts 16, 32, 64 and 128 ([`utils.cuh:113`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/utils.cuh#L113)). The tile 1 of the paper is not in that macro. The decode kernel is a separate path.

FA3 uses fixed tables. `getCTATileSize` returns (192, 128) for head dimension 64, (128, 128) for 128 with a causal mask and (128, 192) without it, and (128, 64) otherwise ([`prefill_sm90.cuh:507`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/hopper/prefill_sm90.cuh#L507)).

### The FA2 planner

`PrefillPlan` ([`scheduler.cuh:951`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/scheduler.cuh#L951)) calls `PrefillSplitQOKVIndptr` ([`:556`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/scheduler.cuh#L556)). In outline:

1. Pack the query length of each request with the GQA group size (line 574).
2. Choose the query tile from the average (or, under a CUDA graph, from an upper bound).
3. Choose the KV chunk size. Unless the caller disables splitting or fixes the size, the code calls `PrefillBinarySearchKVChunkSize` ([`:101`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/scheduler.cuh#L101)). It binary-searches the chunk size so that the total number of (query tile, chunk) pairs fits a grid budget ([`:648-664`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/scheduler.cuh#L648-L664)).
4. Emit the index arrays that tell each thread block its request, query tile and KV tile, and the `merge_indptr` for the reduction.

The budget comes from `PrefillPlanImpl`: two thread blocks per SM, minus any that another kernel uses, divided by the number of KV heads ([`:808-811`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/scheduler.cuh#L808-L811)). It then copies the host-side metadata to the device workspace with `cudaMemcpyAsync` ([`:941`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/scheduler.cuh#L941)).

So the FA2 planner does not run the paper's priority-queue assignment. The paper's cost model exists in the code as `cost_function`, which returns `2 * qo_len + kv_len` ([`:993`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/scheduler.cuh#L993)), and the FA3 planner `PrefillSM90Plan` uses it with a min-heap over the SMs, taking requests in descending KV length ([`:1064`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/scheduler.cuh#L1064), [`:1096-1132`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/scheduler.cuh#L1096-L1132)). The later "holistic" and MLA planners use heaps too.

### Workspace and CUDA graphs

The user passes a float workspace buffer. The wrapper allocates an 8 MiB integer workspace on the device, and two pinned host buffers that it alternates, with a code comment that cites a race (issue 6533) ([`prefill.py:4484-4495`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L4484-L4495)). The float workspace holds the partial outputs and LSE of split chunks. The integer workspace holds the request, tile and merge indices ([`scheduler.cuh:829-838`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/scheduler.cuh#L829-L838)).

With `use_cuda_graph=True`, the number of launched blocks is fixed up front: `padded_batch_size` becomes at least the split budget ([`scheduler.cuh:692`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/scheduler.cuh#L692)), and a `block_valid_mask` tells the padding blocks to do nothing ([`:921-936`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/scheduler.cuh#L921-L936)). The wrapper docs add two conditions. The batch size cannot change during the life of a graph wrapper. With `backend="auto"`, the first successful FA2 or FA3 plan fixes the backend, so a different backend needs a new wrapper ([`prefill.py:4228-4235`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L4228-L4235)).

??? deeper "Go deeper: why the paper says the grid is fixed at compile time"
    The paper says the attention and merge kernels are persistent with a fixed grid, so a captured graph stays valid (Sec 3.3.1). In the code the grid is not a compile-time constant. It is a number that the plan computes and that stays the same for a given graph wrapper (`padded_batch_size`). The series could not tell whether "compiled" in the paper means this plan-time constant. See [3.2](open-questions.md).

### Trade-offs

- **Plan costs CPU time every step.** The plan runs on the host, reads lengths from the CPU and copies metadata. Reuse over all layers amortises it. The series did not measure its cost.
- **One module per combination.** Every variant, data type and head dimension is a separate module. This keeps kernels fast and makes the first call slow, unless the module is prebuilt. See [C.2](hardware-and-build.md).
- **Splitting needs workspace.** Partial outputs go to the float workspace, and a merge pass follows. For short requests, the planner can leave KV whole.
