---
number: "C.1"
summary: "For contributors: where each concept lives in the source tree, and the order to read it in."
depth: [3, 3]
minutes: 4
revision: d1c2e698
status: Draft
---

# Code map

!!! note "The short version"
    This contributor note maps each LMCache concept to the place in the source tree where it lives. Use it to find where to start reading the code.

Read these places first, in this order: connector, lookup module, storage manager, L1 base, one L2 adapter.
All paths are relative to the LMCache repository root.

## Directory to concept

| Path | Concept | Key classes and functions |
|---|---|---|
| `lmcache/integration/vllm/` | vLLM connector | `LMCacheMPConnector` ([`lmcache_mp_connector.py:592`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/integration/vllm/lmcache_mp_connector.py#L592)), `LMCacheMPSchedulerAdapter` ([`vllm_multi_process_adapter.py:598`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/integration/vllm/vllm_multi_process_adapter.py#L598)), `LMCacheMPWorkerAdapter` (`:1334`) |
| `lmcache/integration/sglang/` | SGLang connector | `UnifiedLMCacheMPConnector` ([`unified_lmcache_mp_connector.py:67`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/integration/sglang/unified_lmcache_mp_connector.py#L67)) |
| `lmcache/integration/tensorrt_llm/` | TensorRT-LLM connector | `LMCacheMPKvConnectorScheduler`, `LMCacheMPKvConnectorWorker` |
| `lmcache/integration/atom/` | ATOM adapter | `AtomMPSchedulerAdapter`, `AtomMPWorkerAdapter` |
| `lmcache/v1/client/` | Client side of the protocol | `RequestClientFactory` ([`transport/factory.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/client/transport/factory.py)), `HeartbeatThread`, `LMCacheDrivenTransferContext` ([`worker_transfer.py:545`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/client/worker_transfer.py#L545)), `EngineDrivenTransferContext` (`:869`), `lmcache_chunk_hashes` ([`chunk_hashes.py:26`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/client/chunk_hashes.py#L26)) |
| `lmcache/v1/transport/` | RPC contract and gRPC | `RequestClient` protocol ([`request_client.py:34`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/transport/request_client.py#L34)), `rpc_method`, `protos/*.proto` under `grpc/` |
| `lmcache/v1/multiprocess/` | The LMCache server | `run_cache_server` (`server.py:299`), `MPServerConfig` (`config.py:40`), `request_handler` ([`request_handler.py:44`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/multiprocess/request_handler.py#L44)), `AffinityThreadPool`, `Session`, `SessionManager` |
| `lmcache/v1/multiprocess/modules/` | Server request logic | `LookupModule`, `LMCacheDrivenTransferModule`, `EngineDrivenTransferModule`, `ManagementModule`, `P2PController`, `blend/` |
| [`lmcache/v1/multiprocess/engine_context.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/multiprocess/engine_context.py) | Shared server state | `MPCacheServerContext` (`:435`), `LayoutDescRegistry` (`:146`), `resolve_obj_keys` (`:595`) |
| `lmcache/v1/distributed/` | Storage hierarchy | `StorageManager` ([`storage_manager.py:130`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/distributed/storage_manager.py#L130)), `ObjectKey` (`api.py:258`), `QuotaManager` |
| `lmcache/v1/distributed/l1_manager/` | L1 | `BaseL1Manager` (`base.py:149`), `DramL1Manager`, `DevDaxL1Manager`, `GdsL1Manager`, `ShadowL1Manager` |
| `lmcache/v1/distributed/storage_controllers/` | Background data movement | `StoreController`, `PrefetchController`, `L1EvictionController`, `L2EvictionController`, policies |
| `lmcache/v1/distributed/eviction_policy/` | Eviction | `LRUEvictionPolicy`, `ARCEvictionPolicy`, `IsolatedLRUEvictionPolicy`, `NoOpEvictionPolicy` |
| `lmcache/v1/distributed/l2_adapters/` | L2 backends | `L2AdapterInterface` (`base.py:85`), factory (`factory.py`), one file per backend |
| `lmcache/v1/distributed/serde/` | Compression, encryption | `Fp8QuantizationSerializer`, `turboquant`, `aesgcm` |
| `lmcache/v1/distributed/transfer_channel/` | P2P data movement | `TransferChannelClient`, NIXL and Mooncake implementations |
| `lmcache/v1/distributed/bitmap_ops/` | Hit bitmaps | `fold_unfold_grouped` ([`fold.py:309`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/distributed/bitmap_ops/fold.py#L309)) |
| `lmcache/v1/common/` | Shared types | `TokenHasher` ([`token_hasher.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/common/token_hasher.py)), `ObjectKeyIdentity` (`identity.py:49`), `IPCCacheServerKey` (`custom_types.py:51`), `AttnWindowDesc`, `KVLayerGroupsManager` ([`kv_layer_groups.py:312`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/common/kv_layer_groups.py#L312)), `kv_format/` |
| [`lmcache/v1/memory_management.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/memory_management.py) | Host memory objects | `MemoryObj` ([`lmcache/v1/common/memory_management.py:151`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/common/memory_management.py#L151)), `TensorMemoryObj` (`:297`), `AddressManager` |
| `lmcache/v1/platform/` | Device abstraction | `DeviceSpec`, `DeviceOps` (both in `base/`), `devices/<name>/`, [`_device_detect.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/platform/_device_detect.py), [`stream.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/platform/stream.py), [`event_notifier.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/platform/event_notifier.py), [`posix_shm.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/platform/posix_shm.py), [`devices/cuda/ipc_wrapper.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/platform/devices/cuda/ipc_wrapper.py) |
| `lmcache/v1/gpu_connector/` | GPU copy helpers and GDS | [`gpu_ops.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/gpu_connector/gpu_ops.py), [`gds_context.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/gpu_connector/gds_context.py), `gds_backends/` |
| `lmcache/v1/mp_coordinator/` | Coordinator | `create_app` (`app.py:90`), `InstanceRegistry`, `KeyDirectory`, `BlendIndex` |
| `lmcache/v1/memory_orchestrator/` | Shared-region authority | `RegionState`, `MemoryOrchestratorClient` |
| `lmcache/v1/mp_observability/` | Events, metrics, traces | `EventBus`, `EventType` |
| `lmcache/cli/` | CLI | [`main.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/cli/main.py), `commands/` |
| `lmcache/usage_telemetry/` | Telemetry | `identity.py`, [`transport.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/usage_telemetry/transport.py), [`flush.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/usage_telemetry/flush.py) |
| `lmcache/lmcache_frontend/` | Web dashboard | FastAPI app |
| `csrc/cuda/` | CUDA kernels | [`mem_kernels.cu`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/csrc/cuda/mem_kernels.cu), [`mp_mem_kernels.cu`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/csrc/cuda/mp_mem_kernels.cu), [`pos_kernels.cu`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/csrc/cuda/pos_kernels.cu), [`blend_kernels.cu`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/csrc/cuda/blend_kernels.cu), [`ac_enc.cu`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/csrc/cuda/ac_enc.cu), [`ac_dec.cu`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/csrc/cuda/ac_dec.cu), `mem_alloc.cpp` |
| `csrc/lmcache_native/` | Common C++ (no GPU) | `Bitmap`, `TTLLock`, fold, cache flush, event notifier |
| `csrc/storage_backends/` | Native L2 connectors | `fs`, `redis`, `nixl`, `mooncake`, `hf3fs`, `aerospike` |
| `csrc/ascend/`, `csrc/musa/`, `csrc/sycl/` | Other accelerators | See `setup_extensions/build_profiles/` |
| `setup_extensions/` | Build policy | `BuildPolicy` ([`policy.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/setup_extensions/policy.py)), `build_profiles/` |
| `operator/` | Deprecated Go operator | CRDs `LMCacheEngine`, `LMCacheCoordinator`, `CacheBlendEngine` |
| `docs/source/mp/` | Main user docs | `index.rst`, [`configuration.rst`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/docs/source/mp/configuration.rst), `l2_storage/` |
| `tests/v1/` | Tests | `multiprocess/`, `distributed/`, `platform/`, `inprocess_contract/` |

## Suggested first reads

1. [`docs/source/mp/index.rst`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/docs/source/mp/index.rst). It is the best overview.
2. [`lmcache/integration/vllm/lmcache_mp_connector.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/integration/vllm/lmcache_mp_connector.py): `get_num_new_matched_tokens`, `build_connector_meta`, `start_load_kv`, `wait_for_save`.
3. [`lmcache/v1/multiprocess/modules/lookup.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/multiprocess/modules/lookup.py): `lookup`, `_consume_prefetch_result`.
4. [`lmcache/v1/common/token_hasher.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/common/token_hasher.py). It has about 500 lines. It defines the chunk hash chain.
5. [`lmcache/v1/distributed/storage_manager.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/distributed/storage_manager.py), then [`l1_manager/base.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/distributed/l1_manager/base.py). The L1 state machine docstring is in `base.py` (module docstring at line 2, class docstring at line 151).
6. [`lmcache/v1/distributed/l2_adapters/base.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/distributed/l2_adapters/base.py), then [`fs_l2_adapter.py`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/lmcache/v1/distributed/l2_adapters/fs_l2_adapter.py).
7. [`AGENTS.md`](https://github.com/LMCache/LMCache/blob/d1c2e698fe5d96fb8bc7567b5164e48d32618292/AGENTS.md) for the contribution rules (branch `dev`, DCO sign-off, draft pull requests for agent work).
