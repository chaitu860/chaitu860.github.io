---
number: "3.2"
summary: "What the series could not verify, where the paper and the code disagree, where the documents and code disagree, and questions only the maintainers can answer."
depth: [1, 3]
minutes: 6
revision: 4f2f8ae0
status: Draft
repo: flashinfer-ai/flashinfer
---

# Open questions and unverified items

!!! note "The short version"
    This article lists three things: claims the series could not check, places where the paper and the code disagree, and questions for maintainers. Use it to see which statements are firm.

## How firm is this series? {.level .level-1}

Code facts in this series come from reading the source at commit `4f2f8ae0` (version 0.7.8). Nothing was run: no kernel was built, no benchmark was executed, and no GPU was used. A function that a page describes was read, not tested.

Paper facts come from the HTML version of arXiv 2501.01005 v2, read through a text conversion. Formulas and numbers were copied from that conversion. A separate fact-check pass compared the pages with the code and the paper. The items below stayed open or were removed from the main text.

The items fall into three groups:

- **The paper and the code differ.** The paper describes FlashInfer v0.2. The repository is at 0.7.8.
- **Documents and code disagree.**
- **Questions for maintainers.** The code does not answer them.

## Where the paper and the code differ {.level .level-2}

1. **Variant hooks.** The paper lists QueryTransform, KeyTransform, ValueTransform, OutputTransform, LogitsTransform and LogitsMask (Sec 3.2.3). The code defines QueryTransform and KeyTransform as macros that no kernel calls, and has no ValueTransform ([`variant_helper.cuh:29-39`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/variant_helper.cuh#L29-L39)). It has two hooks the paper does not list, `update_m_d` and the `use_softmax` flag. Only a search of `include/`, `csrc/` and `flashinfer/` was done.
2. **Scheduler algorithm.** The paper assigns chunks to thread blocks with a cost model and a priority queue (Sec 3.3.1). The FA2 planner binary-searches a KV chunk size ([`scheduler.cuh:101`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/scheduler.cuh#L101)). The heap with `cost_function` is in the FA3, holistic and MLA planners ([`:993`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/scheduler.cuh#L993), [`:1064`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/scheduler.cuh#L1064)).
3. **Tile sizes.** The paper lists query tiles 1, 16, 32, 64 and 128 for FA2. The dispatch macro in the code has 16, 32, 64 and 128 ([`utils.cuh:113`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/utils.cuh#L113)). How decode covers tile 1 was not traced.
4. **A fixed grid.** The paper says the grid is fixed (Sec 3.3.1). In the code the launched block count is a plan-time number, `padded_batch_size`, under CUDA graph ([`scheduler.cuh:692`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/scheduler.cuh#L692)).
5. **Backend choice.** The paper pairs FA2 with SM 7.5 to 8.9 and FA3 with Hopper (Sec 3.2). The code has more backends and more architectures, and `auto` on Blackwell ragged prefill follows a separate path ([`prefill.py:3858`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L3858)).
6. **Baseline name.** The abstract says "compiler backends". Section 4.1 names the Triton backend of SGLang.
7. **Future work.** The paper plans to explore compiling higher-level DSLs (Sec 7). The repository now has a `cute_dsl` package. Whether this is the work the paper meant is not stated.
8. **Forward only.** The paper says only the forward pass is supported (Sec 6). A search of `prefill.py` and `decode.py` found no backward API. The whole repository was not searched.

## Where documents and code disagree {.level .level-2}

In each case the series trusts the code.

1. **A stale backend docstring.** One prefill docstring says the backend "could be auto/fa2 or fa3" ([`prefill.py:1445`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L1445)). The code accepts several more names.
2. **Determinism and CUDA graphs.** The `fixed_split_size` docstring promises batch-size-invariant outputs and, in the same paragraph, says compatibility with CUDA graph is not guaranteed ([`prefill.py:5342-5348`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L5342-L5348)). `disable_split_kv` is documented for determinism under CUDA graph. How the two combine in practice was not tested.
3. **A cache directory variable.** `FLASHINFER_CACHE_DIR` is read only on Windows ([`env.py:104-120`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/env.py#L104-L120)). The documented base variable is `FLASHINFER_WORKSPACE_BASE`.

## Questions for maintainers {.level .level-2}

**Open at the code level.**

1. **Is the `uri` a safe cache key for custom variants?** A custom module is named by the `uri` the user passes. The series did not find whether the variant text is hashed into the name. If it is not, two variants that share a `uri` could share a stale build. The series did not check this.
2. **Does the occupancy fix still hold?** A comment in the work estimation for the SM80 MLA decode kernel says the occupancy query returns 0 at times, and the code sets one block per SM ([`scheduler.cuh:316-318`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/scheduler.cuh#L316-L318)). Is that still the intended fix?
3. **Variable length on the TensorRT-LLM generated backend.** A TODO says it supports variable length but is not integrated, and the ragged path raises `NotImplementedError` ([`prefill.py:447-451`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L447-L451)).

**Not found in the repository.**

1. **How do vLLM and SGLang build the page arrays and decide when to re-plan?** The call sites are in those repositories. The series did not read them.
2. **What is the per-step cost of plan on a large batch?** The paper says plans are reusable across layers. The series has no measurement of the CPU time.
3. **Which GPU supports which feature?** The README says there is no uniform support and publishes no matrix. Individual functions list compute capabilities in a decorator, and the series did not collect them.

**Left out on purpose.** The series does not describe the `cake_*` kernel families, MoE and GEMM internals, communication kernels, the autotuner, or the CuTe DSL and cuTile paths. They are in the repository and outside the paper.
