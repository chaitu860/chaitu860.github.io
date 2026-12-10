---
number: "C.2"
summary: "For contributors and users: which GPUs and CUDA versions FlashInfer supports, how JIT and prebuilt kernels differ, the packages, the environment variables that matter, and where the build cache lives."
depth: [2, 3]
minutes: 7
revision: 4f2f8ae0
status: Draft
repo: flashinfer-ai/flashinfer
---

# Hardware needs and build

!!! note "The short version"
    FlashInfer supports NVIDIA GPUs from Turing (SM 7.5) to Blackwell, on Linux, with CUDA 12.9 or newer. By default it compiles each kernel module with nvcc the first time you need it and caches the result under `~/.cache/flashinfer`. Prebuilt packages (`flashinfer-cubin` and `flashinfer-jit-cache`) remove most of that wait. Not every feature works on every GPU.

This note answers: what hardware and toolchain does FlashInfer need, and how do JIT and prebuilt kernels differ?
Sources are [`README.md`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/README.md), [`docs/installation.rst`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/docs/installation.rst), [`docs/development/jit_and_build.md`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/docs/development/jit_and_build.md), [`docs/development/environment_variables.md`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/docs/development/environment_variables.md) and the code cited below.

## Hardware and software

| Item | Value | Source |
|---|---|---|
| OS | Linux only | [`installation.rst:14`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/docs/installation.rst#L14) |
| Python | 3.11 to 3.14 | [`installation.rst:16`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/docs/installation.rst#L16), [`pyproject.toml`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/pyproject.toml) requires 3.11 or newer |
| CUDA | 12.9, 13.0, 13.4 and 13.5 (the last two with PyTorch nightly). Runtime CI covers 12.9 and 13.0. | [`README.md:237-242`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/README.md#L237-L242) |
| GPUs | SM 7.5 (Turing), 8.0 and 8.6 (Ampere), 8.9 (Ada), 9.0 (Hopper), 10.0 and 10.3 (Blackwell), 11.0 (Jetson Thor), 12.0 and 12.1 (RTX 50 series, DGX Spark) | [`README.md:63-73`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/README.md#L63-L73) |
| Floor | The code raises an error if all detected GPUs are below SM 7.5 | [`core.py:156`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/core.py#L156) |
| Compiler | nvcc, for JIT. `FLASHINFER_NVCC` overrides it, otherwise `$CUDA_HOME/bin/nvcc` | [`core.py:717`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/core.py#L717) |

The README says "Not all features are supported across all compute capabilities" and publishes no matrix ([`README.md:75`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/README.md#L75)). Individual functions state their GPU list with the `supported_compute_capability` decorator in `flashinfer/utils.py`.

The paper describes templates for SM 7.5 to SM 9.0a only (Sec 3.2). Support for newer GPUs came after it.

## Backends

The wrappers take a `backend` argument. The code uses these names: `"auto"`, `"fa2"`, `"fa3"`, `"cudnn"`, `"cutlass"`, `"trtllm-gen"`, and for some functions `"specialized"` ([`prefill.py:496`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L496), [`:591`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L591), [`:2496`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L2496)). A decode helper defaults to `"cake"` ([`decode.py:309`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/decode.py#L309)).

For `"auto"` on the plain batch prefill path, `determine_attention_backend` chooses FA3 only when all of these hold ([`utils.py:691`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/utils.py#L691)):

- the GPU is SM 9.x and CUDA is at least 12.3 ([`utils.py:782`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/utils.py#L782));
- FA3 supports the request: no custom mask, no position encoding in the kernel, no fp16 QK reduction, and a data-type combination it handles ([`utils.py:573`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/utils.py#L573));
- the head dimensions are ones the FA3 kernels instantiate ([`utils.py:621`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/utils.py#L621)).

Otherwise it returns `"fa2"`. On Blackwell, the ragged prefill path has its own automatic choice that prefers `cudnn` and `cutlass` ([`prefill.py:3858`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L3858)). The series did not trace it fully.

## JIT and prebuilt kernels

**JIT.** The default. When a module is needed and not found, `JitSpec.build_and_load()` takes a file lock, builds with ninja and nvcc, and loads the library ([`core.py:373`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/core.py#L373)). See [2.1](architecture.md) for the flow.

**Prebuilt.** Three kinds of artifact exist:

- `flashinfer-cubin`: prebuilt kernel binaries. Its build backend downloads them at build time ([`flashinfer-cubin/build_backend.py`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer-cubin/build_backend.py)).
- `flashinfer-jit-cache`: a CUDA-specific shim that installs architecture-specific provider wheels ([`README.md:98-100`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/README.md#L98-L100)).
- `flashinfer-jit-cache-provider`: one wheel per GPU architecture. Its package config reads `FLASHINFER_JIT_CACHE_PROVIDER_ARCH`.

`flashinfer download-kernels` installs the cubin and jit-cache wheels that match your `flashinfer-python` and CUDA versions. Options are `--mode minimal` (providers for visible GPUs only) and `--sm` to choose architectures ([`README.md:109`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/README.md#L109) and the lines after it). The kernel wheels must match `flashinfer-python` exactly. After an upgrade, run the command again. Until then, FlashInfer warns at import and ignores the old wheels (README, "Upgrading" note).

To build ahead of time yourself, `generate_jit_specs` in [`aot.py:1525`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/aot.py#L1525) needs `FLASHINFER_CUDA_ARCH_LIST` set, or it raises an error ([`aot.py:1552`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/aot.py#L1552)).

## Environment variables

Each variable below appears in code at the place given. The reference table is `docs/development/environment_variables.md`.

| Variable | Effect | Read in |
|---|---|---|
| `FLASHINFER_CUDA_ARCH_LIST` | Space-separated targets, such as `8.0 9.0a`. If unset, the code detects visible GPUs. | [`compilation_context.py:209`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/compilation_context.py#L209) |
| `FLASHINFER_DISABLE_JIT` | Any non-empty value turns a cache miss into an error. | [`core.py:378`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/core.py#L378) |
| `FLASHINFER_JIT_VERBOSE` | `1` prints build output. If `FLASHINFER_JIT_DEBUG` is unset, it also turns on nvcc debug builds. | [`core.py:630`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/core.py#L630) |
| `FLASHINFER_JIT_DEBUG` | `1` builds with debug symbols and `-O0`. | [`core.py:784`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/core.py#L784) |
| `FLASHINFER_JIT_LINEINFO` | `1` adds `-lineinfo`. | [`core.py:841`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/core.py#L841) |
| `FLASHINFER_JIT_BUILD_LOG` | Path of a JSONL log, one record per build. | [`core.py:120`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/core.py#L120) |
| `FLASHINFER_NVCC` | The nvcc to use. | [`core.py:717`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/core.py#L717) |
| `MAX_JOBS` | Parallel ninja jobs. | [`cpp_ext.py:752`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/cpp_ext.py#L752) |
| `FLASHINFER_WORKSPACE_BASE` | Base directory for the cache. Default is the home directory. | [`env.py:72`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/env.py#L72) |
| `FLASHINFER_CUBIN_DIR` | Directory of cubins. | [`env.py:151`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/env.py#L151) |
| `FLASHINFER_NO_DOWNLOAD` | Stops cubin downloads. | [`cubin_loader.py:275`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/cubin_loader.py#L275) |
| `FLASHINFER_DISABLE_VERSION_CHECK` | Skips the version match of kernel wheels. | [`env.py:133`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/env.py#L133) |

`FLASHINFER_NVCC_THREADS` sets the number of threads per nvcc process and defaults to 1 ([`cpp_ext.py:272-276`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/cpp_ext.py#L272-L276)). Compilation memory grows with both it and `MAX_JOBS` (reference table note).

## Where the cache lives

The workspace directory is `~/.cache/flashinfer/<version>/<arch list>`. The arch list is the sorted architectures joined with underscores ([`env.py:439-449`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/env.py#L439-L449)). Generated sources go in `generated/` and built libraries in `cached_ops/<uri>/` ([`env.py:453-454`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/env.py#L453-L454)). To clear the cache, remove the directory (`jit_and_build.md`).

The module name, called `uri`, encodes the choices that make a module distinct. For batch prefill it holds the three data types, the index type, the two head dimensions, the position-encoding mode, and three booleans: sliding window, logits soft cap and fp16 QK reduction, plus `_sm90` for FA3 (`get_batch_prefill_uri` in [`modules.py:447`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/attention/modules.py#L447)).

## Two things that surprise people

- **`FLASHINFER_CACHE_DIR` works only on Windows.** The code reads it only when `os.name == "nt"`. On Linux the path is fixed to `$FLASHINFER_WORKSPACE_BASE/.cache/flashinfer` ([`env.py:105-120`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/jit/env.py#L105-L120)). Use the workspace variable.
- **Ninja checks timestamps, not content hashes.** The build reference warns about stale objects if timestamps go backwards (`jit_and_build.md`, "Module caching"). An installed `flashinfer-jit-cache` is also loaded before changed source is considered ([`AGENTS.md`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/AGENTS.md)). Uninstall it when you test a kernel edit.
