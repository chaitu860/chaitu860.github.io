---
number: "1.1"
summary: "Why LLM serving has a memory problem: attention needs K and V for every earlier token. Covers prefill and decode, KV cache size, the GPU memory budget, and the limits of engine prefix caching."
depth: [1, 3]
minutes: 8
revision: d1c2e698
status: Draft
---

# First principles: attention, KV cache, prefill and decode

!!! note "The short version"
    Attention gives every token a K and a V vector in every layer, and the KV cache stores them. Prefill computes them for the whole prompt in parallel (it sets TTFT). Decode reads them back at every step (it sets TPOT). The cache grows by 128 KiB per token for a Llama-3-8B-class model, so one 32K-token request needs 4 GiB. GPU memory is therefore the limit that LMCache works around.

This article gives the background you need before you read about LMCache.
It has no LMCache internals in it. Every number here is standard background, and the basis is given.
Each level stands on its own. Stop at the end of any level and you have a correct picture.

## Why LLM serving has a memory problem {.level .level-1}

An LLM reads a list of tokens. Each transformer layer has an attention step.
Attention lets each token read information from the tokens before it.

To do this, each token gives the layer three vectors:

- **Query (Q)**: what this token looks for.
- **Key (K)**: what this token offers, so later tokens can find it.
- **Value (V)**: the information this token gives when a later token finds it.

The model is causal: a token only looks at tokens before it.
So the K and V of an earlier token do not change when later tokens arrive.
The engine can therefore store them. The stored K and V vectors of all processed tokens, in every layer, are the **KV cache**.

Without the KV cache, the model must compute K and V of the whole history again for each new token.
With it, the model computes K and V only for the new token and reads the rest from memory.

That saving has a price. The cache holds two vectors for every token in every layer, so it grows with every token.
Long prompts and many users make it large. GPU memory is small and costly, so it becomes the limit of the system.

<figure class="diagram" id="fig-1">
<div class="scroll">
--8<-- "fig-01-kv-vectors.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 1</span><b>What the KV cache holds.</b> Every token has one K and one V vector in every layer. Together they are the KV cache. Below: the four attention steps for each new token.</figcaption>
</figure>

## How a request uses the KV cache {.level .level-2}

### The four attention steps

For one new token, the attention step works like this:

1. Compute Q, K and V for the new token.
2. Compare Q of the new token with K of every earlier token. This gives one score per earlier token.
3. Turn the scores into weights with softmax.
4. Add up the V vectors of the earlier tokens, each multiplied by its weight.

### Prefill and decode

A request has two phases.

| Phase | What happens | Limit | Metric |
|---|---|---|---|
| Prefill | The model reads the whole prompt in parallel. It computes and stores K and V for every prompt token. | Compute (FLOPs) | TTFT |
| Decode | The model makes one output token at a time. Each step reads the whole KV cache and the model weights. | Memory bandwidth | TPOT |

- **TTFT** (time to first token) is the time from request arrival to the first output token. Prefill dominates it for long prompts.
- **TPOT** (time per output token) is the time between output tokens after the first.

LMCache targets TTFT. It makes prefill shorter by skipping work for tokens whose KV cache already exists.
The project states this goal: reduce TTFT and increase throughput.

<figure class="diagram" id="fig-2">
<div class="scroll">
--8<-- "fig-02-prefill-decode.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 2</span><b>Prefill and decode on a timeline.</b> TTFT (time to first token) is dominated by prefill for long prompts. TPOT (time per output token) is the step time of decode. A cached prefix replaces most of prefill with a load. Not to scale.</figcaption>
</figure>

### How big is the KV cache?

For one token, the KV cache size is:

```
bytes per token = 2 x layers x KV heads x head dimension x bytes per value
```

The factor 2 counts K and V.
For a Llama-3-8B-class model with 16-bit values, the result is 128 KiB per token.
A 32K-token context (32,768 tokens) then needs 4 GiB. That is the KV cache of one request.

<figure class="diagram" id="fig-3">
<div class="scroll">
--8<-- "fig-03-kv-size.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 3</span><b>KV cache size per token and per request.</b> The size formula applied to a Llama-3-8B-class model: 128 KiB per token, 4 GiB for one 32,768-token request.</figcaption>
</figure>

??? deeper "Go deeper: the worked example, value by value"
    The numbers come from the public model configuration. Llama 3.1 8B has the same shape.

    - Layers: 32.
    - KV heads: 8. The model uses grouped-query attention, so 8 KV heads serve 32 query heads.
    - Head dimension: 128.
    - Bytes per element: 2 (fp16 or bf16).

    ```
    2 x 32 x 8 x 128 x 2 = 131,072 bytes = 128 KiB per token
    32,768 x 128 KiB = 4,194,304 KiB = 4 GiB
    ```

    The original Llama-3-8B has an 8K context. A 32K context needs an extended-context variant such as Llama 3.1.

<figure class="diagram" id="fig-1a">
<div class="scroll">
--8<-- "fig-01a-one-token-one-layer.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 1A</span><b>Zoom of Fig. 1: one token in one layer.</b> Llama-3-8B-class model, 16-bit values. K is 8 heads x 128 = 1,024 values = 2 KiB, and V is the same. K plus V is 4 KiB per layer, and 32 layers give 128 KiB per token.</figcaption>
</figure>

## The GPU memory budget and the limits of prefix caching {.level .level-3}

### Why GPU memory is the limit

- GPU memory is small and costly compared with CPU memory, disk and network storage.
- The model weights use a fixed part of it.
- The KV cache grows with the number of tokens in flight. Long context and many users both increase it.
- When the GPU runs out of space, the engine must refuse new requests, preempt running requests, or evict cached prefixes.

The model weights are about 16 GB at 16 bits (8.03 billion parameters x 2 bytes).
On an 80 GB GPU, assume about 60 GB remains for the KV cache after weights and activations. This 60 GB is an estimate.
That space holds about 14 requests of 32K tokens, or about 460,000 tokens in total.

<figure class="diagram" id="fig-3a">
<div class="scroll">
--8<-- "fig-03a-gpu-budget.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 3A</span><b>Zoom of Fig. 3: the GPU memory budget.</b> On an 80 GB GPU about 60 GB is left for KV cache after weights and activations, enough for about 14 requests of 32K tokens. These are estimates.</figcaption>
</figure>

??? deeper "Go deeper: the budget arithmetic"
    - 60 GB is about 56 GiB.
    - 56 GiB divided by 4 GiB per request gives 14 requests.
    - 14 requests x 32,768 tokens gives about 460,000 tokens.

    These are rough numbers. The real number depends on the engine and its memory settings.

??? deeper "Go deeper: why only an identical prefix is reusable"
    A stored KV cache depends on the token values and on their positions.
    It also depends on every token before them. If you change one early token, all later K and V values change.
    So a stored KV cache is only reusable for an identical token **prefix**.

### What prefix caching inside one engine solves

Engines such as vLLM have automatic prefix caching.
The engine splits the KV cache into fixed-size blocks. It gives each block a hash that depends on its tokens and on the previous block.
If a new request starts with the same tokens as an earlier request, the engine reuses those blocks and skips their prefill.

This solves one case well: repeated prefixes, on one engine, while the blocks are still in GPU memory.

### What it does not solve

1. **Capacity.** The cache lives in GPU memory. Old blocks are evicted when space is short. The evicted work is lost.
2. **Restart.** The cache disappears when the engine process restarts.
3. **Many engine instances.** Instance A cannot use the blocks that instance B computed.
4. **Tiers.** The engine cannot keep cold blocks in CPU memory, disk or remote storage.
5. **Non-prefix reuse.** A reused text chunk in the middle of a prompt has different earlier tokens. Its K and V differ, so a prefix cache cannot reuse it.

LMCache addresses points 1 to 4 directly. It addresses point 5 with an optional method named CacheBlend.
Read [the-problem](the-problem.md) next.
