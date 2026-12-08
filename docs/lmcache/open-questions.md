---
number: "3.2"
summary: "What the series could not verify from the code, where documents and code disagree, and what to ask a maintainer."
depth: [1, 3]
minutes: 5
revision: d1c2e698
status: Draft
---

# Open questions and unverified items

!!! note "The short version"
    This article lists three things: claims the series could not check, places where the documents and the code disagree, and questions for maintainers. Use it to see which statements are firm.

## How firm is this series? {.level .level-1}

Nothing on this page is verified from the code at commit `d1c2e698`. The series was built in three steps. Earlier readers of the code gave facts. A fact-check pass compared every cited claim with the code. An editor then re-read the priority claims: the MP-only statement, the hash chain, the eviction defaults, telemetry, the operator date and the build flags.

The items below stayed open after those steps. They fall into three groups:

- **Unverified claims.** The series states them, but nobody checked them, or it took them from a document only.
- **Documents and code disagree.** The series trusts the code in each case.
- **Questions for maintainers.** The code does not answer them. Only the authors can.

## Where documents and code disagree {.level .level-2}

In each case the series trusts the code.

1. **A storage adapter without code.** The storage documents list a WQS adapter. A search for it in the source found no code at this commit. The series does not list it.
2. **A documentation pointer to a directory.** One internal rule for observability points to a documentation path that is a directory, not a file.
3. **A missing requirements file.** The SYCL build profile names a requirements file that does not exist. The build then installs no requirements.
4. **Install prerequisites.** The install page says the prerequisites are Linux, an NVIDIA GPU and CUDA 12.1 or newer. The code supports other devices and a CPU-only build.
5. **An eviction destination with no producer.** The eviction design has an "evict to L2" destination. No code that produces it was found. A search of the whole source was not done.
6. **Commands without a page.** The `mock` and `memory` CLI commands exist but have no documentation page.
7. **Management operations.** The documents say that move, pin and compress in MP mode are "coming soon". The coordinator has a pin endpoint. How the two relate is not clear.

## Questions for maintainers {.level .level-2}

**Open at the code level.**

1. Is LMCache-driven or engine-driven transfer the production recommendation on CUDA?
2. When will CacheGen return to MP mode?
3. Is CacheBlend production-ready in MP mode?
4. What is the plan for demotion from L1 to L2 on eviction?

**No rationale found.** The code and the documents give no reason for these choices.

1. Why does LMCache use gRPC and not shared-memory queues or ZMQ? The server code contains no ZMQ.
2. Why is the default chunk size 256 tokens?
3. Why is write-behind the only L2 store mode? The code shows no write-through option, but the series did not search a design document.
4. Which alternatives did the authors reject for each subsystem? The series states none.

## Claims the series did not verify {.level .level-3}

### Code that nobody read

??? deeper "Go deeper: code areas not read or not read in depth"
    - **Exact start-hash value.** The code computes the start hash for the first chunk from a fixed small input. The series does not state the byte value.
    - **gRPC method mapping.** Request names, such as lookup and retrieve, map to service methods by name only. Nobody traced each call.
    - **GDS code.** The GDS context and its backends were not read. The GDS role in this series comes from code comments.
    - **Kernels.** The CUDA kernels for MP transfer, and the Ascend, MUSA and SYCL kernels, were not read.
    - **L1 backends.** The DRAM, Device-DAX, GDS and SHADOW backends were not read.
    - **Prefetch planning.** The planning logic of the prefetch policy was not read in depth.
    - **Server-side blend modules.** They were not read. The files read do not say whether CacheBlend is stable or experimental.
    - **SDK.** Only its top level was seen.

### Claims taken from documents only

??? deeper "Go deeper: documentation claims not checked against code"
    1. P2P refuses to start when an advertise URL is set and no coordinator URL is set.
    2. P2P is incompatible with the GDS L1 path and the Device-DAX L1 path.
    3. The P2P read is "one-sided" and does not interrupt the peer. The code path is a read on a transfer channel, but the one-sided property depends on NIXL.
    4. The documents give the P2P lookup time-out default as 30 s. The adapter default is 10.0 s. The controller passes its own value. The effective default is not confirmed.
    5. L2 adapters do not read the load-failure policy. Load failures fall back to recompute.
    6. A vLLM fix (vllm-project/vllm#46865) is needed for multi-connector offload in the disaggregated setup. It was not checked.
    7. SGLang needs SGLang PR #38652 and LMCache PR #4828. TensorRT-LLM needs PR #12626. None was checked.

### Gaps found during the fact-check

??? deeper "Go deeper: other items the series did not trace"
    1. **Where dtype is stored.** The layout registry is keyed by model name and world size. The series did not trace where dtype lives.
    2. **CacheBlend output.** No document in the files read says that output differs from a fresh run. The series states it as an inference.
    3. **Coordinator internals.** Pins, forwarded prefetch and "no KV bytes" were not traced in code.
    4. **Overlap of loads with compute.** The server submits copies asynchronously. The series did not measure the overlap.
    5. **Transfer defaults on other devices.** Only CUDA, NPU and CPU were checked. XPU, MUSA, Neuron and RBLN were not.
    6. **Pinned memory on macOS.** The host-memory allocator was not checked for operating-system guards.
    7. **Event bus coverage.** Some code, such as the garbage-collection monitor, logs directly and not through the bus.
    8. **"Object group" definition.** The glossary entry is the author's reading of the window description and the key definition. No document defines it in these words.
