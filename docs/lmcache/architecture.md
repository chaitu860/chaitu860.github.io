---
number: "2.1"
summary: "The map in three levels: one server beside the engine, the parts inside a node (server, tiers, P/D disaggregation, peer sharing), and the design trade-offs."
depth: [1, 3]
minutes: 9
revision: d1c2e698
status: Draft
---

# Architecture

!!! note "The short version"
    LMCache is a separate server process per node, beside the inference engine. The engine keeps its GPU KV cache. The server keeps L1 in pinned CPU memory and copies it in the background to L2 (disk or remote). Servers can share KV data peer to peer, and an optional coordinator lists them. Each level below stands on its own.

This article shows the parts of LMCache and how they connect.
Level 1 gives the node-level picture. Level 2 opens the server, the tiers and the two multi-engine layouts. Level 3 explains the design choices.

## One server beside the engine {.level .level-1}

On each node, the inference engine (vLLM or SGLang) keeps its own KV cache in GPU memory.
LMCache adds a second process on the same node: the LMCache server.
The engine talks to the server over gRPC.
The server owns a larger cache in pinned CPU memory, called L1.
The server copies KV data between this cache and GPU memory.

L1 is the first stop for all data. In the background, the server copies L1 to L2.
L2 can be a local disk or a remote store, such as S3 or Redis.
Servers on different nodes can also exchange KV data directly (peer to peer, or P2P).
An optional coordinator only keeps a list of the servers.

Figure 5 shows these parts and how they connect.

<figure class="diagram" id="fig-5">
<div class="scroll">
--8<-- "fig-05-system-context.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 5</span><b>System context.</b> The engine owns the GPU KV cache. The LMCache server is a separate process that owns L1 and talks to L2, to peer servers and, optionally, to a coordinator. Zoom: 5a (server), 5b (tiers).</figcaption>
</figure>

### Why a separate process

1. **Fault isolation.** A fault in the cache does not crash the engine.
2. **No lock contention.** The server does not hold the Python global interpreter lock (GIL) of the engine. The cache work does not slow engine threads.
3. **Sharing.** One server per node can serve many engine instances. They share one L1.
4. **Independent sizing.** You set the L1 size with `--l1-size-gb`. L1 lives in CPU memory by default, so it does not shrink the GPU KV cache of the engine.

The coordinator is optional. It only tracks which servers exist.

## Inside one node {.level .level-2}

This level opens each box of Figure 5.
Terms: a **connector** is the LMCache code that runs inside the engine. The **scheduler** is the engine part that plans each step. The **worker** is the engine part that runs the model on the GPU.

### The server and its components

The engine scheduler decides how many tokens the cache can supply. The engine worker moves the data.
One connector inside the engine has two role branches: scheduler and worker.
Both branches talk to the server.

Figure 5a shows the components in the server.

<figure class="diagram" id="fig-5a">
<div class="scroll">
--8<-- "fig-05a-server-internals.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 5A</span><b>Zoom of Fig. 5: inside the LMCache server.</b> A thin request layer routes to functional modules. Modules share session state, a layout and hash registry, and one storage manager, which is the only door to the tiers. Background controllers move and evict data.</figcaption>
</figure>

1. The gRPC layer only routes. Server modules hold the logic.
2. The session manager keeps per-request state, such as the hashes of the prompt.
3. The storage manager is the only entry to the tiers. Modules do not touch L1 or L2 directly.
4. Controllers run in background threads. They move data between tiers and remove old data.
5. The event bus lets metrics, logs and traces subscribe without a change to the data path.

### The memory tiers

Figure 5b shows the tiers. They stack from small and fast to large and slow.

<figure class="diagram" id="fig-5b">
<div class="scroll">
--8<-- "fig-05b-storage-tiers.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 5B</span><b>Zoom of Fig. 5: memory tiers.</b> GPU, L1 and L2 stack from small and fast to large and slow. Data moves GPU to L1 to L2 and back, never GPU to L2 directly.</figcaption>
</figure>

1. The GPU is the fastest tier and the smallest. L1 is slower and larger (see [the-problem](the-problem.md)).
2. Data enters LMCache only through L1. The store controller copies data from L1 to L2 later, in the background.
3. A load from L2 goes into L1 first. Then it goes to the GPU. The prefetch controller does the L2 to L1 step.
4. L2 is a list of adapters, not one tier. Each adapter has the same interface.

### Prefill/decode disaggregation

In a disaggregated layout, prefill and decode run on separate engines.
The prefill instance computes the prompt KV cache. The decode instance only generates tokens.
Figure 6 shows the layout.

<figure class="diagram" id="fig-6">
<div class="scroll">
--8<-- "fig-06-pd-disaggregation.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 6</span><b>Prefill/decode disaggregation.</b> Prefill and decode run on separate engines. NIXL moves the prompt KV cache between them. Each engine has its own LMCache server for offload and reuse.</figcaption>
</figure>

1. The vLLM NIXL connector does the handoff between the two engines. The LMCache connector does the offload and the reuse. A vLLM wrapper connector holds both.
2. The LMCache server does not do the handoff in this setup. The documented setup uses vLLM NIXL for it.
3. The documentation says you can add P2P sharing on top of this setup.

### Peer-to-peer sharing

Two LMCache servers can share KV data without a shared store.
Each server keeps its own L1 and its own index. Figure 7 shows the flow.

<figure class="diagram" id="fig-7">
<div class="scroll">
--8<-- "fig-07-p2p.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 7</span><b>Peer-to-peer sharing through a coordinator.</b> The coordinator only lists servers. KV data moves directly from the owner to the requester.</figcaption>
</figure>

1. Each server registers with the coordinator and sends heartbeats.
2. The requesting server polls the coordinator for the list of peers.
3. The requester asks the owner whether it holds the chunks. The lookup also locks them on the owner.
4. The owner sends the KV data to the requester with a one-sided NIXL read.

The coordinator never sees KV data.

## Design rationale and trade-offs {.level .level-3}

This level explains why the parts have this shape. It also names the costs.

### Why the server maps GPU memory directly

The engine worker sends its GPU KV cache tensors to the server at start-up.
In the default transfer mode on CUDA, the server maps that engine GPU memory with device handles.
Then the server can copy to and from the GPU itself. The server, not the engine, runs the copy.

The server also learns the layout of the tensors at registration. It stores the layout, keyed by model name and world size.
Later requests name the engine instance and send only block ids. The server looks up the stored layout.

### Why L1 is the single entry point

Three rules produce one path for all data:

- Data enters LMCache only through L1.
- L2 exchanges data with L1 only.
- The GPU exchanges data with L1 only.

L1 holds a read lock and a write lock for each object. So every path meets the same locks.
The request waits only for the copy into L1. The slow write to disk or network runs later, in the background.
A read from L2 costs one extra hop: L2 to L1, then L1 to GPU.

??? deeper "Go deeper: the storage manager as the only door"
    Modules never touch L1 or L2 directly. They call the storage manager.
    This keeps lock handling and tier movement in one component.
    L2 is a list of adapters with one interface. The adapters cover a local file system, a raw block device, S3, Redis or Valkey, Mooncake, 3FS, a NIXL store, and a peer server.
    To the storage manager, a peer server looks like one more L2 adapter, of the P2P type. So the existing store and prefetch paths work with no change.

### Failure isolation and its costs

The separate process gives fault isolation and removes GIL contention.
The costs are a process boundary and a transport. A lookup cannot block the engine scheduler, so the connector answers "pending" until the server is ready ([request-lifecycle](request-lifecycle.md)).
Liveness is explicit. Each connector sends heartbeats, and the server removes a worker that stays silent. Locks also expire, so a dead client cannot hold an object for ever.

??? deeper "Go deeper: how the server avoids blocking"
    Request types are serialized, blocking or non-blocking.
    GPU calls from one client run on one thread, in order.
    Server modules are found and started in dependency order.
    The event bus lets metrics, logs and traces observe the server without a change to the data path.

### Peer sharing keeps the coordinator light

The coordinator holds only a list of servers. It never sees KV data.
Each server owns its own L1 and its own index.
The lookup locks the keys on the owner. The owner cannot evict them during the read.
The transfer engine is NIXL by default. The Mooncake transfer engine is the other option.

### Disaggregation and the server stay separate

In the documented disaggregated setup, vLLM NIXL moves the KV cache between engines.
The LMCache server does not. So each engine keeps its own server for offload and reuse.
This is the documented layout. The LMCache docs do not state the reason.
