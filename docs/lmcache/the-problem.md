---
number: "1.2"
summary: "Why recomputing a long prompt wastes GPU time, when loading a stored KV cache is cheaper, the estimated numbers, and when loading loses."
depth: [1, 3]
minutes: 8
revision: d1c2e698
status: Draft
---

# The problem LMCache solves

!!! note "The short version"
    Repeated prefixes make the GPU compute the same K and V again. Loading stored K and V can be faster than recomputing them: about 0.1 to 0.6 s over CPU memory, NVMe or a fast network, against 1.5 to 2 s of recompute for a 32K-token prompt. A slow link can lose that race. LMCache targets prefill and TTFT, not decode, and it does not route requests.

This article explains why recomputing KV cache is costly, and why loading it from a slower tier is often cheaper.
Read [first-principles](first-principles.md) first. Each level stands on its own.

## Repeated prefill wastes GPU time {.level .level-1}

The project documentation describes LMCache as "a KV cache management layer for LLM inference". It "reduces TTFT ... and improves throughput".
It names these target workloads: long-context agents, multi-turn conversation, and RAG.

In each of these workloads, the engine computes KV cache for tokens that some engine already computed before.
The table shows where this repeated work comes from.

| Workload | What repeats | Why the engine GPU cache is not enough |
|---|---|---|
| Multi-turn chat | The full conversation history at each turn | A user pauses. Other users push the history out of GPU memory. |
| RAG | The retrieved documents, and the system prompt | Documents reappear in many requests, often at different positions. |
| Long documents | The same document, with many questions | One document can use many GiB of KV cache. |
| Agents | Tool descriptions, long scratchpads | Each step repeats the previous steps. |
| Many engine instances | Any of the above | A router can send the next turn to another instance. That instance has no copy. |

LMCache keeps the KV cache outside the GPU, so a later request can load it instead of computing it again.
The documentation lists these features:

- LMCache runs as a standalone process. The KV cache survives a crash of the inference engine.
- LMCache stores KV cache in tiers: CPU memory, local storage, and remote storage.
- Many engine instances can reuse the same stored KV cache.
- LMCache can reuse non-prefix text with CacheBlend.
- LMCache supports prefill/decode disaggregation.

## Recompute or load {.level .level-2}

### The decision

LMCache pays off when loading stored KV cache is faster than computing it again.
Take one 32,768-token prompt on a Llama-3-8B-class model:

- Recompute on an H100 GPU takes about 1.5 to 2 seconds.
- The KV cache of this prompt is 4 GiB (about 4.3 GB).
- Loading it from CPU memory, a fast network or a fast NVMe disk takes about 0.1 to 0.6 seconds.
- Loading it over a slow 10 Gb/s network takes about 3.4 seconds. This loses to recompute.

These values are the author's estimates, not measurements.

<figure class="diagram" id="fig-4">
<div class="scroll">
--8<-- "fig-04-recompute-vs-load.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 4</span><b>Recompute versus load for one 32K-token prompt.</b> Estimated time to get the 4 GiB KV cache by recomputing it on an H100 or by loading it over each link. Author estimates, not measurements. A slow link (10 Gb/s) loses to recompute.</figcaption>
</figure>

### What follows from the numbers

1. CPU memory is much faster than recompute for long prompts. The gap grows with prompt length, because compute grows faster than size.
2. A fast NVMe disk or a fast network also beats recompute at long length.
3. A slow network (10 Gb/s) can lose to recompute. Compression or a faster link is then needed.
4. Loading also uses less GPU compute. The GPU can serve other requests during that time.
5. Short prompts gain little. Fixed costs (lookup, copy launch) can dominate.

### Capacity and eviction

GPU memory is small (see [first-principles](first-principles.md)). CPU memory on a server is usually much larger than GPU memory.
For example, a server can have hundreds of GB to several TB of CPU memory. One GPU has 80 GB. These are typical figures, not a rule.
A tier below the GPU lets the system keep far more KV cache. The system must then decide what to remove when each tier is full.
LMCache has eviction policies for this (see [subsystems](subsystems.md)).

### Many engine instances

Without LMCache, each engine instance has its own private cache.
With LMCache, instances on one node can share one stored copy through one LMCache server per node.
Instances on different nodes can share through peer-to-peer transfer or a remote storage tier.

## The numbers, and when loading loses {.level .level-3}

The values below are the author's estimates, not measurements. They use public hardware figures and the Llama-3-8B example from [first-principles](first-principles.md).
"Raw" means the theoretical link rate. "Usable" means an assumed practical rate.

### Compute cost (recompute)

- Dense matrix work is about 2 x parameters FLOPs per token. For 8 billion parameters this is about 16 GFLOP per token.
- A 32,768-token prompt needs about 0.5 PFLOP for the dense layers.
- Attention adds about 0.3 PFLOP at this length (causal, 32 layers, hidden size 4096).
- An H100 SXM GPU has a theoretical peak of about 1 PFLOP/s for bf16 dense math (989 TFLOP/s in the NVIDIA datasheet). Assume a practical rate of about half of the peak.
- Result: about 1.5 to 2 seconds of prefill for one 32K-token prompt. Cost grows faster than linearly with length.

### Load cost (reuse)

The KV cache of this prompt is 4 GiB (about 4.3 GB). The table shows transfer time at link speed.

| Source | Bandwidth (theoretical raw, assumed usable) | Time for 4.3 GB at the usable rate |
|---|---|---|
| CPU memory over PCIe Gen5 x16 | about 50 GB/s usable (64 GB/s raw per direction) | about 0.09 s |
| CPU memory over PCIe Gen4 x16 | about 25 GB/s usable (32 GB/s raw) | about 0.17 s |
| Local NVMe SSD, PCIe Gen4 | about 7 GB/s vendor-rated sequential read (theoretical peak; real mixed reads are lower) | about 0.6 s |
| Network, 100 Gb/s | 12.5 GB/s raw | about 0.35 s |
| Network, 400 Gb/s RDMA | 50 GB/s raw | about 0.09 s |
| Network, 10 Gb/s | 1.25 GB/s raw | about 3.4 s |

### When loading loses

Loading beats recompute only when the link is fast enough for the prompt length.
The 10 Gb/s row takes about 3.4 s, which is longer than the 1.5 to 2 s of recompute. Compression or a faster link is then needed.
Short prompts also lose the gain. Fixed costs, such as the lookup and the launch of the copy, can dominate the small transfer.

### Hiding part of the load time

LMCache can hide part of the load time. The server submits the copy asynchronously and reports completion with an event (see [request-lifecycle](request-lifecycle.md)).
This series did not measure how much overlap results.

### Correctness caveats

- LMCache does not intend to change model outputs for exact prefix reuse, except where you choose lossy options (compression, CacheBlend).
- One exception: the documentation warns that output for hybrid models (GDN backends) is not bit-exact against a fresh run, even without lossy options.

### What LMCache does not do

- It does not make decode faster. It targets prefill and TTFT.
- It does not decide where to route a request. A router or the engine must send related requests to places where the KV cache is reachable.
