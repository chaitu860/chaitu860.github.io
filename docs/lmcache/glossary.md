---
number: "3.1"
summary: "Every term used in the series, defined once and sorted A to Z."
depth: [1, 3]
minutes: 5
revision: d1c2e698
status: Draft
---

# Glossary

!!! note "The short version"
    This page defines every term of the series in one or two sentences, sorted A to Z. Each article is built in three passes: Overview (what it is and why), How it works (components and order of steps) and Deep dive (internals, numbers and trade-offs).

| Term | Meaning |
|---|---|
| Attention | The step in which a token reads information from earlier tokens. |
| Block | One unit of the paged KV cache in the engine. |
| Cache salt | A string in the object key that separates tenants. |
| CacheBlend | A method that reuses the KV cache of non-prefix text and recomputes some tokens to repair quality. |
| CacheGen | A KV cache compression method. It is not implemented for MP mode. |
| Chunk | A fixed number of tokens (default 256) that LMCache stores as one unit. |
| Chunk hash | A hash of a chunk and of all earlier chunks. |
| Connector | Code inside the engine that talks to the LMCache server. |
| Coordinator | An optional service that tracks LMCache servers. It never sees KV data. |
| CUDA VMM | The CUDA virtual memory management API. The engine can allocate KV cache with it, and LMCache can map that memory. |
| DCO | Developer Certificate of Origin. Each commit needs a sign-off line. |
| DCP | Decode context parallelism. A mode that the configuration documents mention. |
| Decode | The phase that makes one output token at a time. |
| Deep dive | The third level of each article: internals, numbers and trade-offs. |
| Device-DAX | A way to use byte-addressable memory, such as CXL, as L1. |
| Engine | The inference engine: vLLM, SGLang, TensorRT-LLM or ATOM. |
| Engine-driven transfer | The engine side copies data between GPU blocks and shared memory. The server handles CPU memory only. |
| Event bus | An internal publish and subscribe queue for metrics, logs and traces. |
| Eviction | Removal of objects when a tier is nearly full. |
| GDS | GPUDirect Storage. It moves data between storage and GPU without a CPU copy. |
| GQA | Grouped-query attention. Many query heads share few KV heads, which makes the KV cache smaller. |
| gRPC | The RPC protocol between connector and server. |
| How it works | The second level of each article: components, data flow and order of steps. |
| In-process mode | The older design in which LMCache ran inside the engine process. It lives in a separate repository. |
| IPC handle | A handle that lets one process map the GPU memory of another. |
| KV cache | The stored K and V vectors of processed tokens for all layers. |
| KV rank | The index of a shard in the object key. It covers tensor-parallel and decode-context-parallel shards. |
| L1 | The CPU memory tier in the LMCache server. The text always writes "L1" for this tier. |
| L2 | A persistent or remote tier behind an adapter. |
| L2 adapter | The module that connects the storage manager to one L2 backend. |
| LMCache server | The separate LMCache process, started with `lmcache server`. After first use, the text often shortens it to "the server". |
| LMCache-driven transfer | The server copies KV data to and from the engine GPU memory. |
| Memory object | A buffer that holds one chunk of KV data, with a reference count and a pin count. |
| Memory orchestrator | A service that allocates objects in one shared memory region. |
| MP mode | Multiprocess mode. The engine and LMCache run in separate processes. It is the only mode in this commit. |
| NIXL | A transfer library that LMCache and vLLM use for RDMA and storage I/O. |
| Object group | A set of layers that LMCache stores and looks up together. For hybrid models, layers with the same attention window share a group. |
| Object key | The identity of a stored object: chunk hash, KV rank, model name, object group, cache salt and tags. |
| Overview | The first level of each article: what the topic is and why it exists. |
| P2P | Peer-to-peer sharing between LMCache servers. |
| Paged KV cache | An engine layout in which the KV cache is split into fixed-size blocks. |
| Pinned memory | CPU memory that the GPU can copy from and to at full speed. |
| Prefetch controller | A background worker that finds hits and loads L2 objects into L1. |
| Prefill | The phase that processes the whole prompt in parallel. |
| Prefill/decode disaggregation (PD) | Prefill and decode run on different engine instances. |
| Prefix | The first N tokens of a prompt. A KV cache is reusable only for an identical prefix. |
| Query, Key, Value (Q, K, V) | The three vectors that attention computes for each token. |
| RDMA | Remote direct memory access. |
| SERDE | Serialization and deserialization. In LMCache, an optional transform of stored data. |
| Session | Per-request state in the server: tokens, hashes and locks. |
| Store controller | A background worker that copies new L1 objects to L2. |
| Time-out lock | A lock that frees itself after a set time, so a dead client cannot hold it forever. |
| TPOT | Time per output token. |
| TTFT | Time to first token. |
| Unfull chunk | A last chunk with fewer tokens than the chunk size. |
| Watermark | The usage fraction at which eviction starts. |
| Write-behind | A write that completes later, in the background. |
