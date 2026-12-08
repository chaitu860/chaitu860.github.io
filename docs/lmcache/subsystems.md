---
number: "2.3"
summary: "Each subsystem in three passes: a map of all of them, the mechanism of each, then internals, numbers and failure modes."
depth: [1, 3]
minutes: 14
revision: d1c2e698
status: Draft
---

# Subsystems

!!! note "The short version"
    LMCache has nine subsystems: the engine connector, chunking and hashing, the server, GPU transfer, the tiers, serialization, CacheBlend, peer sharing and observability. The first pass is a map. The second pass explains how each one works. The third pass gives the internals, the numbers and the failure modes. The chunk hash chain and the tier data flow are drawn as figures, each with a zoom.

Only statements that the code or the project documents support are made. Where the authors give no reason for a choice, the text says so.

## The map of subsystems {.level .level-1}

LMCache sits between an inference engine and a set of storage tiers. Each subsystem does one job on that path. A reader who needs only the overview can stop after this table.

| Subsystem | Job | Why it exists |
|---|---|---|
| Engine connector | Runs inside the engine. Asks LMCache what it holds and tells it what to store. | The engine owns scheduling and GPU blocks. LMCache needs the hit length before the engine allocates blocks. |
| Chunking and hashing | Cuts a prompt into fixed-size chunks and gives each chunk a hash that covers all earlier tokens. | A KV cache is valid only for an identical prefix. The chained hash makes that true by construction. |
| Server | One LMCache process per node. It takes requests from engines over gRPC. | It isolates LMCache from the engine, and several engines can share one cache. |
| GPU transfer | Copies KV data between paged GPU memory and CPU buffers. | Engines keep KV data in many layouts. The copy must be fast. |
| Storage manager and tiers | Holds KV data in L1 (CPU memory) and L2 (disk, remote store, peer). | GPU memory is small. Cheaper tiers hold much more data. |
| Serialization | Optionally transforms data on its way to L2: lossy compression or encryption. | It saves bytes or protects data at rest. |
| CacheBlend | Reuses the KV cache of text that is not at the start of the prompt. | Prefix reuse does not help when shared text sits in the middle. |
| Peer sharing and coordinator | Lets LMCache servers read from each other. | One server can reuse what another server already computed. |
| Observability | Emits metrics, logs and traces. | Operators need to see hit rates and delays. |

Three ideas run through all of them:

- **Prefix identity.** Equal hash means equal prefix. Every lookup depends on this.
- **Two tiers.** L1 is fast and small. L2 is slow and large. Data enters and leaves the GPU only through L1.
- **Asynchronous slow work.** Writes to L2 run in the background, so the request path never waits for a slow disk or network.

The engine connector, the server and the GPU transfer layer form the request path. The storage tiers sit behind them. The other subsystems are optional. For the request path in order, see [request-lifecycle](request-lifecycle.md). For the system map, see [architecture](architecture.md).

## Engine connector {.level .level-2}

The engine connector is code that runs inside the engine. For vLLM it implements the vLLM KV connector interface. The engine calls it at fixed points in each scheduling step. SGLang, TensorRT-LLM and ATOM have their own adapters (see [request-lifecycle](request-lifecycle.md), section 5).

| Engine hook | Side | What LMCache does |
|---|---|---|
| Lookup of new matched tokens | scheduler | Submits a lookup. Returns the number of tokens the cache can supply. |
| Update after block allocation | scheduler | Marks the request as ready to load. Frees unused locks. |
| Build connector metadata | scheduler | Builds the retrieve and store instructions for the worker. |
| Start load | worker | Submits retrieve requests before the forward pass. |
| Wait for layer load | worker | Does nothing. Loads are not per layer in this connector. |
| Save layer | worker | Does nothing, unless an experimental dispatcher is set. |
| Wait for save | worker | Submits store requests after the forward pass. |
| Get finished | worker | Reports finished sends and receives. |

The engine owns scheduling and GPU blocks. LMCache needs the hit length before the engine allocates blocks, and the hook order gives it. The cost is that the connector must follow the engine API.

## Chunking, hashing and cache identity {.level .level-2}

LMCache splits a token list into chunks of equal size. It gives each chunk a hash that includes all earlier chunks.

<figure class="diagram" id="fig-10">
<div class="scroll">
--8<-- "fig-10-chunk-hash-chain.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 10</span><b>Chunk hash chain and longest-prefix lookup.</b> Each chunk hash covers all earlier tokens, so equal hashes mean equal prefixes. A lookup keeps the longest matching prefix. Example values are illustrative. Zoom: 10a.</figcaption>
</figure>

The rules are:

1. The default chunk size is 256 tokens.
2. Only complete chunks get a hash. The tail is not hashed.
3. The chunk hasher packs tokens as 4-byte big-endian integers.
4. The default algorithm is blake3. The hash of chunk i is blake3 of the hash of chunk i-1 and the packed tokens of chunk i.
5. The first chunk uses an empty start hash. For blake3, LMCache computes it from a fixed small input. It is not a stored constant.

A KV cache is valid only for an identical prefix (see [first-principles](first-principles.md), section 2). The chained hash makes this true by construction. Change one early token and every later hash changes.

A lookup compares the hashes of a new request with the stored hashes. The longest run of equal hashes from the start is the hit. LMCache loads the matched chunks. The engine runs prefill only for the rest.

## The multiprocess server {.level .level-2}

The server is one process per node. It starts with `lmcache server` and has an HTTP front end. Engines talk to it over gRPC.

The project documents give four reasons for a separate process: process isolation, no GIL contention, a cache shared across pods, and independent scaling of CPU memory. They also state "no fate-sharing with engines". The code has no ZMQ in the server, and the authors do not say why they chose gRPC.

The server is built from modules. Each module handles a group of requests:

| Request group | Module job |
|---|---|
| Register KV cache, store, retrieve | LMCache-driven transfer |
| Lookup, query prefetch status, free lookup locks, end session | Lookup |
| Prepare and commit, for store and retrieve | Engine-driven transfer |
| Clear, ping, get chunk size | Management |
| CacheBlend requests | Blend |

### Two transfer modes

- **LMCache-driven.** The server maps the engine GPU memory and copies data itself.
- **Engine-driven.** The engine side copies between GPU blocks and shared memory. The server only handles CPU memory.

The `auto` setting asks the device class for its default. CUDA and NPU return LMCache-driven. The CPU device stays engine-driven. Other devices were not checked.

Key server flags are `--port` (5555), `--chunk-size` (256), `--engine-type`, `--max-workers`, `--l1-size-gb`, `--eviction-policy` and `--l2-adapter`.

## GPU transfer {.level .level-2}

The GPU transfer layer copies KV data between paged GPU tensors and contiguous host buffers. Custom GPU kernels gather or scatter the data between engine blocks and chunk buffers. A direct-copy path uses batched copy-engine calls and no kernel.

Engines store KV data in different shapes. LMCache detects the shape from the tensors and picks a matching format description. One Python device layer covers many devices: CUDA, ROCm, NPU, XPU, MUSA, MLU, GCU, HPU, RBLN, Neuron, SUPA and a CPU stub.

Custom kernels give speed. They need a build for each platform. See [hardware-and-build](hardware-and-build.md).

## Storage manager, L1 and L2 {.level .level-2}

The storage manager is the entry to all tiers.

<figure class="diagram" id="fig-11">
<div class="scroll">
--8<-- "fig-11-tier-data-flow.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 11</span><b>Data flow between GPU, L1 and L2.</b> Store and retrieve paths, write-behind to L2, prefetch from L2, and eviction from L1. Zoom: 11a.</figcaption>
</figure>

The four flows in Fig. 11 are:

1. **Store.** The server copies chunks into L1. This is the only copy the request waits for.
2. **Write-behind.** A store controller copies new L1 objects to every L2 adapter in the background. L1 keeps its copy.
3. **Prefetch.** On a lookup, L2 hits load into L1 first, then copy to the GPU.
4. **Retrieve.** The copy to the GPU always reads from L1.

**L1** is CPU memory in the LMCache server. The default type is DRAM. Other types are Device-DAX, GDS and SHADOW, which keeps an index only. **L2** is a persistent or remote tier. It holds a list of adapters, one for each backend. Backends include file systems, S3, Redis-compatible stores, Valkey, Aerospike, Bigtable, Hugging Face buckets, 3FS, Mooncake store, NIXL storage, SageMaker HyperPod, raw block devices and peers.

An eviction controller runs every second. When L1 is 80% full, it discards 20% of the data, chosen by the eviction policy. It skips locked objects. Evicted L1 data is lost unless its write to L2 finished first.

### Policies

| Policy | Choices | Default |
|---|---|---|
| Write (which L1) | Use the first L1 manager | default |
| Store (L1 to L2) | Send all keys to all adapters and keep them in L1. Or delete from L1 after the store. | Send to all, keep in L1 |
| Prefetch (L2 to L1) | Check L1 first, then L2 in adapter order. A retention variant also exists. | L1 first |
| Eviction | LRU, ARC, isolated LRU, no-op | Set with `--eviction-policy` |

## Serialization and CacheGen {.level .level-2}

Serialization is an optional transform. It is set for each L2 adapter. It applies on store and reverses on load.

| Type | Effect | Trade-off |
|---|---|---|
| FP8 | Casts KV data to 8-bit float. About half the bytes of bf16. | Lossy. |
| TurboQuant | Quantizes keys and values, with named presets. | Lossy. |
| AES-GCM | Encrypts each object. The key comes from HKDF for each cache salt. | CPU cost. No size saving. One master key can derive all tenant keys. |

??? deeper "Go deeper: CacheGen status"
    The documentation says CacheGen compression for MP mode is "not implemented yet". The CUDA kernels for its arithmetic coding exist, with a numba fallback. The LMCache server has no CacheGen reference. Support for MUSA devices mentions a CacheGen codec. See [open-questions](open-questions.md) for the question to ask maintainers.

## CacheBlend {.level .level-2}

CacheBlend reuses the KV cache of a text chunk that is not at the start of the prompt. It selectively recomputes some tokens to repair quality. The CacheBlend documentation page names chunk boundaries.

To enable it, run `lmcache server --engine-type blend`. It needs the LMCache-driven or `auto` transfer mode. Its chunk size must equal the server chunk size.

To find matches, a blend index uses a strided rolling hash as a probe. It then checks the tokens exactly. A GPU plan executor applies the retrieve plan.

## Peer sharing and the coordinator {.level .level-2}

In P2P mode, an LMCache server reads KV data from another LMCache server. See Figure 7 in [architecture](architecture.md).

A P2P controller polls the coordinator. It then adds or removes P2P adapters as peers come and go. The P2P adapter does a two-step lookup and loads the data over a transfer channel. The channels are NIXL and Mooncake TE. Write placement to a peer is optional and uses `--enable-p2p-write`.

The coordinator is a FastAPI process, started with `lmcache coordinator` on port 9300. It keeps:

- the instance registry
- a key directory built from cache events
- quotas and pins
- a blend index

It also forwards prefetch requests. It does not see KV bytes. Registration is best-effort. If the coordinator is down, servers still work.

??? deeper "Go deeper: memory orchestrator and operator"
    The memory orchestrator is a separate gRPC service. It allocates and publishes objects in one shared memory region. It carries metadata only. Its pooling code assigns memory to private DAX hotplug backends. Eviction there is listed as a follow-up in the interface comments. Start it with `lmcache memory`.

    A Go Kubernetes operator exists. The FAQ says it is deprecated and expected to be removed in 2027Q1. Use the plain manifests in the MP deployment guide.

## Observability {.level .level-2}

An event bus decouples producers from subscribers. The producers are the L1 manager, the storage manager and the server. The subscribers make Prometheus metrics (prefix `lmcache_mp_`), logs and OpenTelemetry spans.

Metrics and logs are on by default. Tracing is off. It needs both `--enable-tracing` and `--otlp-endpoint`. A trace recorder writes trace files that `lmcache trace replay` can replay.

!!! warning "Usage telemetry is on by default"
    LMCache sends anonymous usage data by default, to `http://stats.lmcache.ai:8080`. To turn it off, set `LMCACHE_TRACK_USAGE=false`, or set `DO_NOT_TRACK=1` (`true` and `yes` also work). Read this before you run LMCache on a work machine.

??? deeper "Go deeper: telemetry details and the CLI"
    `LMCACHE_USAGE_TRACK_URL` overrides the telemetry endpoint. The server also sends interval counters every 600 s by default.

    The CLI is one command with sub-commands: `lmcache server | coordinator | memory | mock | describe | ping | query | bench | kvcache | quota | trace | tool`.

## Object identity and chunk trade-offs {.level .level-3}

<figure class="diagram" id="fig-10a">
<div class="scroll">
--8<-- "fig-10a-object-identity.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 10A</span><b>Zoom of Fig. 10: object identity and size.</b> The fields that identify a stored chunk, how tokens are packed for hashing, and the size of one chunk object (derived from Fig. 3).</figcaption>
</figure>

A stored object key has six fields: chunk hash, KV rank, model name, object group, cache salt and tags. The stored name joins model name, rank, group and hash with separators. It then adds the optional salt and tags.

- **KV rank** is the index of a shard. It covers tensor-parallel and decode-context-parallel shards.
- **Cache salt** separates tenants. It is part of the key. Quotas also use it.
- **Object group** is a set of layers that LMCache stores and looks up together.

### Trade-offs of chunk size

- Larger chunks give fewer keys and larger transfers. They also give a coarser hit. A tail shorter than one chunk is lost, except for the optional "unfull chunk" path.
- The chunk size must match the engine block structure. LMCache therefore negotiates it between server and engine.
- Dtype and tensor shape are not in the key. The layout registry is keyed by model name and world size. The series did not trace where dtype is stored. The documentation says entries must not be shared across different attention backends or block sizes.

??? deeper "Go deeper: hybrid models"
    Models with sliding-window layers or Mamba layers need different amounts of history for a hit. LMCache puts layers with the same window in one object group. Each group records how many trailing chunks it needs. A lookup hit is the longest prefix present in all groups.

??? deeper "Go deeper: size of one chunk object"
    For a Llama-3-8B-class model at 16 bits, one token needs 128 KiB of KV data: 2 x 32 layers x 8 KV heads x 128 head size x 2 bytes. One chunk of 256 tokens is then 32 MiB. A 32K-token request is 128 such chunks, or 4 GiB. Fig. 10a shows the derivation. Fig. 3 in [first-principles](first-principles.md) shows the size growth.

## Server internals and trade-offs {.level .level-3}

### Request handlers and threads

Each request handler has one of three types: serialized, blocking or non-blocking. No handler is non-blocking in this version. The lookup and prefetch-status handlers are blocking.

GPU-bound calls from one client run on one thread. An affinity thread pool maps a client key to a worker thread. This keeps GPU work from one client in order.

### Sessions

A session holds per-request state: tokens, chunk hashes and locks. The session manager removes sessions older than 600 s.

The server finds modules and starts them in dependency order.

### Transfer-mode defaults

With `auto`, the CPU device stays engine-driven. CUDA and NPU use LMCache-driven. Other devices were not checked. Whether LMCache-driven or engine-driven is the production recommendation on CUDA is an open question.

### Trade-offs

- A separate process needs a way to share GPU memory. This needs device handles and special container permissions. The FAQ says deployment needs special permissions for cross-GPU sharing.
- A gRPC hop adds latency for each request. The vLLM connector hides it for lookups. It returns "pending" to the scheduler and polls later.
- No single version pair of LMCache and vLLM works for every model, connector and device. Before vLLM 0.20.0, the connector name resolves to a connector built into vLLM. Later versions can load the connector that ships with LMCache, if the vLLM KV transfer config gives its module path.

??? deeper "Go deeper: GPU memory sharing between processes"
    An IPC handle lets one process map the GPU memory of another. CUDA virtual memory management (VMM) is another way: the engine can allocate its KV cache with it, and LMCache can map that memory.

## GPU transfer internals {.level .level-3}

**Kernels.**

- Layer-gather and layer-scatter kernels move data between engine paged blocks and chunk buffers.
- An object-group transfer kernel handles hybrid models. A direct-copy variant uses the copy engine.
- Rotary-embedding kernels rotate K positions.
- A blend kernel executes the CacheBlend plan.
- Three kernels do arithmetic coding for CacheGen.

**Host memory.** Pinned memory comes from CUDA host allocation. For large sizes, it uses memory mapping plus chunked host registration. Options are huge pages, NUMA binding and shared memory.

**Completion.** A host function on the CUDA stream pushes a completion record. Python drains the records. An event notifier gives a pollable file descriptor.

**GPUDirect Storage (GDS).** An optional L1 type moves bytes between a file-backed slab and GPU buffers. Several backends exist. The series did not read their code.

## Storage internals, quotas and failure modes {.level .level-3}

### L1 locks and objects

Each L1 object has a write lock and a read lock. The lock has a time-out, so a dead client cannot hold it forever. The defaults are 300 s for read and 600 s for write.

A new write stays hidden in a staging state until it finishes. An object has a reference count and a pin count. A locked object cannot be evicted.

### The L2 adapter contract

<figure class="diagram" id="fig-11a">
<div class="scroll">
--8<-- "fig-11a-l2-contract.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 11A</span><b>Zoom of Fig. 11: the L2 adapter contract.</b> Every L2 backend is asynchronous: submit a task, get an id, wait for a completion signal.</figcaption>
</figure>

Every L2 backend implements one adapter interface. A call submits a task and returns a task id. A file descriptor signals completion. The adapter does not own the buffers. The six operations are store, lookup-and-lock, load, unlock, delete and usage.

### Why write-behind

The store path must not wait for slow disks or networks. The store controller works from a queue and a budget. It stops new submits when in-flight bytes reach total size x high-water mark x (1 - eviction share). With the defaults, that is total x 0.8 x 0.8. No design document for this choice was found. The reason comes from the code structure.

### Eviction

The eviction controller runs each second. At usage of 0.8 or more, it evicts 0.2 of the data by the policy. Every policy action is a discard. The eviction design has an "evict to L2" destination, but no code produces it. Evicted L1 data is lost unless a store to L2 finished first.

### Quotas

The quota manager stores soft limits for each cache salt. The L2 eviction controller uses them. A salt at or above the high-water mark times its limit loses the eviction share of its objects on the next cycle. A salt with no registered quota loses all its objects (share 1.0). Nothing is rejected.

### Failure modes

| Failure | Result |
|---|---|
| A client dies while it holds a lock | The lock time-out frees the lock (300 s read, 600 s write). |
| A session lives too long | The session manager removes it after 600 s. |
| The coordinator is down | Servers keep working. Registration is best-effort. |
| A P2P peer fails | The adapter skips the peer until a probe works. |
| An L2 load fails | The engine recomputes the tokens. The documents state this for P2P loads. |
| L1 fills before the L2 write finishes | The evicted data is lost. |

??? deeper "Go deeper: the L2 adapter list and the alternatives not chosen"
    The code registers many adapters. A mock adapter and a fault-injecting adapter exist for tests. Two plugin adapters let you load your own backend.

    The code and the documents do not state which alternatives the authors rejected for any subsystem. This series does not guess.
