---
number: "2.2"
summary: "One request followed in three levels: the two paths in brief, the numbered steps of retrieve and store, then the lookup, L1 object life, locks, background work and engine differences."
depth: [1, 3]
minutes: 10
revision: d1c2e698
status: Draft
---

# Request lifecycle

!!! note "The short version"
    A request first asks the cache how long a prefix it can supply. Then it reserves GPU blocks, copies KV data from L1 to the GPU, and prefills only the remainder. On the store path, the request waits only for the copy into L1. The write to L2 runs in the background. Both paths are drawn as numbered steps, with a zoom into the lookup and into one L1 object.

This article follows one request through LMCache with vLLM.
Level 1 describes the two paths in words. Level 2 lists their steps. Level 3 opens the lookup, the life of an object in L1, locks, background work and engine differences.

## Two paths: reuse and save {.level .level-1}

LMCache does two things for a request. It **retrieves** KV data that exists, and it **stores** KV data that is new.

**Retrieve (reuse).** Before the engine computes a prompt, it asks the LMCache server how many leading tokens the cache holds.
The server answers with a hit length. The engine reserves GPU blocks for those tokens.
The server then copies the stored KV data into those blocks.
The engine runs prefill only for the tokens after the hit.

**Store (save).** After the engine computes new KV data, it tells the server to save it.
The server copies the KV data from the GPU blocks into L1, which is pinned CPU memory. Then it makes the data visible to readers.
The request waits only for this copy.
The server copies the data from L1 to L2 (disk or remote storage) later, in the background.

In both paths, the GPU exchanges data with L1 only. L2 is never on the request path for the GPU copy.

## The steps of each path {.level .level-2}

Terms: the **scheduler** is the engine part that plans each step. The **worker** is the engine part that runs the model. A **chunk** is a fixed number of tokens. LMCache hashes, locks and moves KV data one chunk at a time.

### Before the first request: setup

1. Start the LMCache server: `lmcache server --host localhost --port 5555 --l1-size-gb 20 --eviction-policy LRU --chunk-size 16`. The quickstart uses chunk size 16 only as a demo value. The default is 256.
2. Start vLLM with the LMCache multi-process connector. Give it the host and port of the server.
3. The vLLM worker sends the GPU KV cache tensors to the server in a register request.
4. The server learns the layout of the tensors. It builds the layout and hash registry, keyed by model name and world size.
5. In the default transfer mode on CUDA, the server maps the engine GPU memory with device handles. Then the server can copy to and from the GPU itself.

??? deeper "Go deeper: chunk-size agreement"
    The server and the engine must agree on the chunk size.
    Each connector starts with the server minimum. If a client minimum is set, the connector takes the larger value.
    It then rounds up to the model alignment.

### Retrieve path

Figure 8 shows the retrieve path. The steps are in four phases: ask, reserve, copy and compute.

<figure class="diagram" id="fig-8">
<div class="scroll">
--8<-- "fig-08-retrieve.svg"
--8<-- "fig-08-retrieve-narrow.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 8</span><b>Retrieve path.</b> Numbered steps of one retrieve, grouped in four phases. The lookup runs first so the scheduler can allocate GPU blocks. Zoom: 8a (lookup).</figcaption>
</figure>

1. The scheduler sends a lookup with the token ids.
2. The server hashes the tokens into chunk hashes.
3. The server locks the L1 hits. It loads the L2 hits into L1.
4. The scheduler asks again until the prefetch is done.
5. The server returns the hit length in tokens.
6. The scheduler allocates GPU blocks for the hit tokens.
7. The scheduler passes metadata to the worker: retrieve these chunks.
8. The worker sends a retrieve request with the block ids and a GPU event.
9. The server scatters the chunks from L1 into the GPU blocks.
10. The server returns a GPU event. The event signals when the copy ends.
11. The engine prefills only the remaining tokens.

Why this order:

- The lookup comes before block allocation. The scheduler needs the hit length to know how many GPU blocks to allocate.
- The lookup does not block the scheduler. The connector returns "pending" until the server answers.
- The copy to the GPU always reads from L1. The prefetch controller loads L2 hits into L1 first.
- The worker submits the retrieve before the forward pass. A recorded GPU event orders the copy after earlier engine work.

### Store path

Figure 9 shows the store path. Steps 1 to 6 are on the request path. Steps 7 to 9 run in the background.

<figure class="diagram" id="fig-9">
<div class="scroll">
--8<-- "fig-09-store.svg"
--8<-- "fig-09-store-narrow.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 9</span><b>Store path.</b> Numbered steps of one store. Steps 1 to 6 are on the request path. The write to L2 (steps 7 to 9) happens in the background. Zoom: 9a (L1 object).</figcaption>
</figure>

1. The scheduler plans a store of the full chunks.
2. The forward pass writes the KV data into GPU blocks.
3. The worker sends a store request with the block ids and a GPU event.
4. The server reserves L1 buffers and takes a write lock.
5. The server gathers the chunks from the GPU blocks into L1.
6. The server finishes the write. The keys become visible to readers.
7. The server announces the new L1 keys to the store controller.
8. The store controller submits a store task to each L2 adapter.
9. The L2 adapter signals that the write is done.

Why this order:

- The scheduler builds the store plan for complete prompt chunks. It adds decode chunks only if you turn on the decode-cache save option.
- The worker sends the store after the forward pass. The model has then written the KV cache.
- A key is not visible to readers until the write finishes.
- The write to L2 is write-behind. The store controller reacts to the L1 write-finished event and does not delay the request.
- The connector asks the engine to delay the release of its blocks. It later reports that the store has finished.
- The store controller holds a read lock on the object while the L2 adapter reads it. This keeps L1 from evicting it.

## Inside the paths {.level .level-3}

### Inside the lookup

Figure 8a zooms into the lookup. It shows how the server turns token ids into a hit length.

<figure class="diagram" id="fig-8a">
<div class="scroll">
--8<-- "fig-08a-lookup-detail.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 8A</span><b>Zoom of Fig. 8: inside the lookup.</b> How the server turns token ids into a hit length. The example is illustrative.</figcaption>
</figure>

1. Check the key. Find the layout, chunk size and hasher in the registry.
2. Compute the chunk hash chain (see [subsystems](subsystems.md)). Use client-computed hashes when the client sends them.
3. Expand each chunk hash into object keys: one per KV rank and per object group.
4. Ask the storage manager to prefetch. This locks the L1 hits and loads the L2 hits into L1.
5. Find the longest prefix that is present in all object groups.
6. Return the hit length in tokens. It is a multiple of the chunk size, plus an optional partial tail.

The server returns only a contiguous prefix of hit chunks.
A chunk after a gap is useless, because K and V depend on every earlier token.

??? deeper "Go deeper: the Figure 8a example"
    The example has six chunks and two object groups.
    Group 0 holds chunks 1 to 4. Group 1 holds chunks 1 to 3 and chunk 6.
    Chunks 1 to 3 are in both groups, so the hit is 3 chunks.
    Chunk 4 is only in group 0 and chunk 6 only in group 1, so neither counts.
    With a chunk size of 256 tokens, 3 chunks are 768 tokens.

### Life of one object in L1

Figure 9a shows the states of one chunk object in L1.

<figure class="diagram" id="fig-9a">
<div class="scroll">
--8<-- "fig-09a-l1-object-lifecycle.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 9A</span><b>Zoom of Fig. 9: life of one object in L1.</b> Writes stay hidden until finished. Locked objects cannot be evicted. Locks expire, so a dead client cannot block eviction forever.</figcaption>
</figure>

1. An object is absent from L1. A reserve-write step moves it to staging, under a write lock. Readers cannot see it.
2. A finish-write step makes it ready. A ready object is visible and can be evicted.
3. A reader takes a read lock. A read-locked object cannot be evicted.
4. After unlock, eviction can remove a ready object. Eviction removes only objects that have no lock.

### Locks and time-outs

Two readers take read locks. The lookup locks each hit until the copy is done, and the connector frees unused locks.
The store controller holds a read lock while the L2 adapter reads the object.
Locks expire, so a dead client cannot hold an object for ever.
The read lock times out after 300 s. The write lock times out after 600 s.

### Background paths

- **Eviction.** The L1 eviction controller checks L1 every second. If usage is at or above the trigger watermark (default 0.8), it asks the policy for keys. The keys cover a share of L1 (default 0.2). Then it deletes them from L1. Locked keys are skipped.
- **Session cleanup.** A session ends when the connector sends an end-session request. A background thread removes sessions older than 600 seconds.
- **Liveness.** Each connector sends ping heartbeats. The server removes a worker that sent no ping for 120 s (the default reap time-out).

### Where the path differs by engine

| Engine | Difference |
|---|---|
| vLLM | Scheduler and worker connector roles, as above. |
| SGLang | A unified LMCache connector. It uses multi-process mode only. |
| TensorRT-LLM | The pool is shared with raw CUDA IPC, because the pool is outside the PyTorch allocator. |
| ATOM | The adapter handles transport only. The ATOM connector holds the geometry. |
