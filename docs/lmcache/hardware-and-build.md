---
number: "C.2"
summary: "For contributors: which parts need an NVIDIA GPU, build flags, and what runs on CPU only."
depth: [2, 3]
minutes: 4
revision: d1c2e698
status: Draft
---

# Hardware needs and build flags

!!! note "The short version"
    Some LMCache parts need a GPU build and some run on a CPU only. This article lists the build flags, the native extensions, and what works without an NVIDIA GPU. Read it before you build or test LMCache on a machine without a GPU.

This file answers: what needs an NVIDIA GPU, and what runs on CPU only.
Sources are in [`setup.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/setup.py), `setup_extensions/`, [`AGENTS.md`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/AGENTS.md), [`pytest.ini`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/pytest.ini) and [`.github/workflows/test.yml`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/.github/workflows/test.yml).

## Build flags

| Flag | Effect | Source |
|---|---|---|
| none | Auto-detect the platform. Build common C++ and the GPU extension. | [`setup_extensions/policy.py:179-191`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/setup_extensions/policy.py#L179-L191) |
| `NO_NATIVE_EXT=1` | Build no native extension. (`NO_CUDA_EXT=1` is an old name.) | [`setup_extensions/build_profiles/__init__.py:56-84`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/setup_extensions/build_profiles/__init__.py#L56-L84) |
| `NO_GPU_EXT=1` | Skip the GPU extension. Build the common C++ extensions only. | `build_profiles/__init__.py:86-99`, `policy.py:149-154` |
| `BUILD_WITH_CUDA`, `_HIP`, `_MUSA`, `_MACA`, `_SYCL`, `_ASCEND`, `_RBLN` | Choose one platform. Only one is allowed. | `policy.py:159-174`; each file in `build_profiles/` |
| `LMCACHE_CUDA_MAJOR` | 12 or 13. Default 13. | [`build_profiles/cuda.py:199-206`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/setup_extensions/build_profiles/cuda.py#L199-L206) |
| `BUILD_WITH_MOONCAKE`, `_NIXL`, `_HF3FS`, `_AEROSPIKE` | Build one native L2 connector. | `storage_backend_profiles/` |
| `LMCACHE_CLIENT_BUILD=1` | Build only `lmcache.lmcache_native` (for the `lmcache-client` wheel, [`pyproject_client.toml:21`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/pyproject_client.toml#L21)). The `lmcache-cli` package uses `NO_NATIVE_EXT=1` instead. | `setup.py:98-101`, `policy.py:235-240` |

## Native extensions

- Common, all platforms: `lmcache.lmcache_native` (bitmap, TTL lock, fold, cache flush), `lmcache.lmcache_redis`, `lmcache.lmcache_fs` ([`setup_extensions/common_cpp.py:32-101`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/setup_extensions/common_cpp.py#L32-L101)).
- CUDA: `cuda_ops`, from `csrc/cuda/`. The detection test is `nvcc` on the path (`build_profiles/cuda.py:101-112`).
- ROCm: hipifies `csrc/cuda` and builds with `hipcc` ([`build_profiles/rocm.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/setup_extensions/build_profiles/rocm.py)).
- Others: MACA (`cuda_ops` through cu-bridge), MUSA (`musa_ops`), SYCL (`xpu_ops`), Ascend (`npu_ops` by CMake). RBLN builds no GPU extension ([`build_profiles/rbln.py:42-45`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/setup_extensions/build_profiles/rbln.py#L42-L45)).

## What runs without an NVIDIA GPU

- `import lmcache` does not need a GPU. Device detection falls back to a CPU stub ([`lmcache/v1/platform/_device_detect.py:359-363`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/platform/_device_detect.py#L359-L363), [`lmcache/__init__.py:23-34`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/__init__.py#L23-L34)). The worker did not audit every module for import-time CUDA use.
- The stub CPU device never reports itself as available ([`lmcache/v1/platform/devices/cpu/stub_cpu_device.py:214-220`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/platform/devices/cpu/stub_cpu_device.py#L214-L220)).
- Code that needs only the common C++ extension (built with `NO_GPU_EXT=1`): the storage manager, L1 base, bitmap ops, S3 adapter, P2P controller.
- The CPU CI job installs with `NO_GPU_EXT=1` and runs `pytest -m "not (cuda or musa or xpu or npu or neuron or rbln)"` on Ubuntu (`.github/workflows/test.yml:189-197`).
- Tests marked `cuda`, `xpu`, `musa`, `npu`, `neuron` or `rbln` need that hardware (`pytest.ini:6-11`). Many multiprocess tests need CUDA (for example [`tests/v1/multiprocess/test_cache_server.py:35`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/tests/v1/multiprocess/test_cache_server.py#L35)).
- Tests in `tests/v1/multiprocess/` and `tests/v1/distributed/` skip when `lmcache.lmcache_native` is missing ([`tests/v1/multiprocess/__init__.py:6-20`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/tests/v1/multiprocess/__init__.py#L6-L20)).

## CPU-only test recipe (adapted from `AGENTS.md:54-134`)

The steps are a merge of several `AGENTS.md` passages. `AGENTS.md:60` has no `NO_GPU_EXT`. The CPU-only line is at `AGENTS.md:86`, and the `build_ext` form is at `AGENTS.md:125-127`.
The CI filter does not exclude the `supa` marker (`pytest.ini:12`).

1. `uv venv --python 3.12` and activate it.
2. `uv pip install torch` and `uv pip install -r requirements/build.txt`.
3. `NO_GPU_EXT=1 uv pip install -e . --no-build-isolation`.
4. `uv pip install -r requirements/test.txt`.
5. `uv pip install -r requirements/proto.txt`, then `python lmcache/v1/transport/grpc/_proto_gen/_generate.py`.
6. Run `python -m pytest -q tests/v1/gpu_connector/ tests/v1/common/ tests/v1/inprocess_contract/`.

If version detection fails, set `SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LMCACHE=0.0.0` for local work only (`AGENTS.md`).

## macOS

- The package classifier lists Linux only ([`pyproject.toml:31`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/pyproject.toml#L31)).
- The install page lists Linux ([`docs/source/getting_started/installation.rst:6`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/docs/source/getting_started/installation.rst#L6)).
- The CPU device CI workflow runs on `ubuntu-22.04` and `macos-latest` but runs vLLM CPU end-to-end steps, not the unit tests ([`.github/workflows/cpu_device.yml`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/.github/workflows/cpu_device.yml)).
- Some code is Linux-only: [`lmcache/v1/platform/fd_channel.py:334`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/platform/fd_channel.py#L334), [`lmcache/v1/multiprocess/server.py:413`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/multiprocess/server.py#L413), the pinned-memory C++ in [`csrc/cuda/mem_alloc.cpp`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/csrc/cuda/mem_alloc.cpp).
- Result: a Mac can read the code and may run pure-Python tests. A full run needs Linux. This was not tested here.

## Versions

- Python 3.10 to 3.14 (`pyproject.toml:45`). `AGENTS.md` examples use 3.12.
- Build-time torch pin `torch==2.14.0` in `pyproject.toml:17`. Runtime torch is not pinned.
- CUDA 13 by default, CUDA 12 by `LMCACHE_CUDA_MAJOR=12` ([`requirements/cuda13_core.txt`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/requirements/cuda13_core.txt), [`cuda12_core.txt`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/requirements/cuda12_core.txt)).
