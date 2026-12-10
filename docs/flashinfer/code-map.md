---
number: "C.1"
summary: "For contributors: where each concept lives in the FlashInfer source tree, and the order to read it in."
depth: [3, 3]
minutes: 5
revision: 4f2f8ae0
status: Draft
repo: flashinfer-ai/flashinfer
---

# Code map

!!! note "The short version"
    This contributor note maps each FlashInfer concept to the place in the source tree where it lives. The repository is large: about 6,000 files under `csrc/` alone. The core attention path is small and sits in a few files. Use this note to find where to start reading.

All paths are relative to the FlashInfer repository root, at commit `4f2f8ae0` (version 0.7.8).
The layers, from the user down to the kernel, are shown in Fig. 9.

<figure class="diagram" id="fig-fi9">
<div class="scroll">
--8<-- "fi-fig-09-code-map.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 9</span><b>The layers of the source tree.</b> The Python package calls into flashinfer/jit, which builds the C++ in csrc and include. Packages of prebuilt kernels, tests, benchmarks and docs sit beside the main stack.</figcaption>
</figure>

## Directory to concept

| Path | Concept | Key names |
|---|---|---|
| `flashinfer/prefill.py` | Prefill wrappers | `BatchPrefillWithPagedKVCacheWrapper` ([`:4090`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L4090)), `BatchPrefillWithRaggedKVCacheWrapper` ([`:7636`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L7636)), `get_batch_prefill_module` ([`:589`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L589)) |
| `flashinfer/decode.py` | Decode wrappers | `BatchDecodeWithPagedKVCacheWrapper` ([`:1341`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/decode.py#L1341)), `CUDAGraphBatchDecodeWithPagedKVCacheWrapper` ([`:4255`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/decode.py#L4255)) |
| `flashinfer/cascade.py` | Merge and multi-level cascade | `merge_state` ([`:42`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/cascade.py#L42)), `MultiLevelCascadeAttentionWrapper` ([`:226`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/cascade.py#L226)) |
| `flashinfer/page.py` | Paged KV helpers | `append_paged_kv_cache` ([`:639`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/page.py#L639)) |
| `flashinfer/sparse.py` | Block-sparse attention | `BlockSparseAttentionWrapper` ([`:369`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/sparse.py#L369)) |
| `flashinfer/pod.py` | Mixed prefill and decode | `PODWithPagedKVCacheWrapper` ([`:61`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/pod.py#L61)) |
| `flashinfer/mla/` | MLA | `BatchMLAPagedAttentionWrapper` ([`_batch_mla/_wrapper.py:176`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/mla/_batch_mla/_wrapper.py#L176)) |
| `flashinfer/attention/` | Newer attention code | `BatchAttention` ([`_core.py:66`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/attention/_core.py#L66)) |
| `flashinfer/sampling.py`, `rope.py`, `norm/` | Sampling, rope, norm | See [2.3](subsystems.md) |
| `flashinfer/fused_moe/`, `gemm/`, `comm/` | MoE, GEMM, communication | See [2.3](subsystems.md) |
| `flashinfer/utils.py` | Shared helpers | `TensorLayout` ([`:56`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/utils.py#L56)), `determine_attention_backend` ([`:691`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/utils.py#L691)) |
| `flashinfer/jit/` | Module generation, build and load | `core.py` (`build_and_load` [`:373`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/core.py#L373), `gen_jit_spec` [`:760`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/core.py#L760)), `env.py` (paths), `attention/modules.py` (generators) |
| `flashinfer/aot.py` | Ahead-of-time build | `generate_jit_specs` |
| `flashinfer/autotuner/` | Backend autotuning | `AutoTuner` |
| `csrc/` | C++ entry points, bindings and Jinja templates | `batch_prefill.cu` ([plan `:47`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/csrc/batch_prefill.cu#L47)), `batch_prefill_paged.cuh` ([`:23`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/csrc/batch_prefill_paged.cuh#L23)), `batch_decode.cu` ([run `:129`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/csrc/batch_decode.cu#L129)), `*_customize_config.jinja`, `*_jit_binding.cu` |
| `include/flashinfer/attention/` | Attention kernels and the scheduler | `scheduler.cuh`, `prefill.cuh`, `decode.cuh`, `cascade.cuh`, `variant_helper.cuh`, `variants.cuh`, `hopper/`, `blackwell/`, `sm120/` |
| `include/flashinfer/page.cuh` | Paged KV device types | `paged_kv_t` ([`:38`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/page.cuh#L38)) |
| `include/flashinfer/` (others) | Sampling, rope, norm, shared helpers | `sampling.cuh`, `pos_enc.cuh`, `norm.cuh`, `utils.cuh` |
| `flashinfer-cubin/` | Prebuilt cubin package | `build_backend.py` |
| `flashinfer-jit-cache/`, `flashinfer-jit-cache-provider/` | Prebuilt JIT artifacts: a shim package and one provider per architecture | `package_config.py` |
| `3rdparty/` | Submodules: cutlass, spdlog, cccl, nixl | `.gitmodules` |
| `tests/` | Tests, by subsystem | `attention/`, `gemm/`, `moe/`, `comm/`, `jit/`, `cpu/` |
| `benchmarks/` | Benchmarks | `bench_batch_decode.py`, `bench_batch_attention.py`, `bench_block_sparse_attention.py` |
| `docs/` | Sphinx docs and design notes | `tutorials/kv_layout.rst`, `tutorials/recursive_attention.rst`, `development/`, `design_docs/` |

### A note on `cake_*`

Many files in `csrc/`, `flashinfer/` and `flashinfer/jit/` start with `cake_`. In `csrc/`, 93 of the 366 top-level entries do. They hold newer kernel families, each with its own binding and module generator. They are not part of the paper's design and the series does not describe them.

### Counts, for scale

These counts come from `find` and `ls` on the pinned commit. `csrc/` has about 6,080 files. `include/flashinfer/` has 441. `flashinfer/jit/` has 194. The top level of `flashinfer/` has 101 Python files. `tests/` has 2,279 files and `benchmarks/` has 362. In the shallow clone used for this series, the four `3rdparty/` submodule directories are empty.

## Suggested first reads

1. [`docs/tutorials/kv_layout.rst`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/docs/tutorials/kv_layout.rst). It defines ragged and paged layouts and the cascade layout.
2. [`docs/tutorials/recursive_attention.rst`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/docs/tutorials/recursive_attention.rst). It gives the math of merging attention states.
3. `BatchDecodeWithPagedKVCacheWrapper` in [`flashinfer/decode.py`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/decode.py#L1341): the class docstring has a complete plan and run example.
4. [`flashinfer/jit/core.py`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/core.py): `build_and_load` and `gen_jit_spec`.
5. [`include/flashinfer/attention/scheduler.cuh`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/scheduler.cuh): `PrefillSplitQOKVIndptr`, then `PrefillPlanImpl`.
6. [`include/flashinfer/attention/variants.cuh`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/variants.cuh) and [`variant_helper.cuh`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/variant_helper.cuh): the variant hooks.
7. [`docs/development/jit_and_build.md`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/docs/development/jit_and_build.md) for the build and cache rules, and [`AGENTS.md`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/AGENTS.md) for the repository's working rules.
