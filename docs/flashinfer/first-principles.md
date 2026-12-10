---
number: "1.1"
summary: "Attention in serving, from Q, K and V to the KV cache. Covers ragged and paged layouts, the page table as a block-sparse matrix, and the attention state that makes split-and-merge possible."
depth: [1, 3]
minutes: 9
revision: 4f2f8ae0
status: Draft
repo: flashinfer-ai/flashinfer
---

# First principles: attention, KV layouts and attention states

!!! note "The short version"
    Attention reads the KV cache of every earlier token. In serving, the query side is short (one token in decode) and the KV side is long, so the cost is mostly reading memory. Requests in a batch have different lengths, and engines store their KV in pages. FlashInfer treats a page table as a block-sparse matrix, and it splits long KV into pieces whose partial results merge exactly. This article builds up those three ideas.

This article gives the background you need before you read about FlashInfer. It has no FlashInfer internals in it, except the data layouts that FlashInfer documents. Paper section numbers refer to the [FlashInfer paper](https://arxiv.org/abs/2501.01005) (arXiv 2501.01005).
Each level stands on its own. Stop at the end of any level and you have a correct picture.

If you do not know what the KV cache is, read [LMCache 1.1](../lmcache/first-principles.md) first. It explains Q, K, V, prefill and decode from scratch. This article starts from there.

## Attention reads a long cache for a short query {.level .level-1}

Each transformer layer has an attention step. For each new token, the step takes the token's query (Q) and compares it with the key (K) of every earlier token. It then adds up the value (V) vectors of those tokens, weighted by the comparison. The K and V of earlier tokens are the KV cache.

The paper puts it this way in its introduction: attention reads the KV cache, which is the historical context, and computes the output for the current query (Sec 1).

Two lengths matter:

- **l_qo**: the number of query tokens in a request. In decode this is 1. In prefill it is the length of the prompt (or the part of the prompt that is new).
- **l_kv**: the number of tokens in the KV cache of the request.

The paper gives the operational intensity of attention, which is the amount of arithmetic per byte moved (Sec 2.1):

```
intensity = O( 1 / (1/l_qo + 1/l_kv) )
```

In serving, l_qo is at most l_kv. The formula then reduces to O(l_qo). The paper adds that batching does not change it. Grouped-query attention (GQA) shares each KV head among g = H_qo / H_kv query heads, and the intensity becomes O(g x l_qo).

What follows from the formula is simple. A decode step has l_qo = 1, so it does very little arithmetic for each byte of cache it reads. Its speed depends on how fast the GPU reads memory. A prefill step has a long l_qo, so it does much more arithmetic per byte. This reading of the formula is the author's inference. The paper states the formula, not this wording.

The practical problem is not only speed. A serving engine does not run one request. It runs a batch in which every request has its own l_qo and l_kv, and the batch changes at every step. The rest of this article is about how the KV side is stored and split so that a kernel can handle such a batch.

## How the KV cache is laid out {.level .level-2}

### Ragged: pack without padding

The simplest layout stores the tokens of all requests back to back. An `indptr` array marks where each request starts. FlashInfer documents it this way: `indptr` has `num_requests + 1` elements, the first is always zero, and the data of request `i` is `data[indptr[i]:indptr[i+1]]` ([`kv_layout.rst:35-43`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/docs/tutorials/kv_layout.rst#L35-L43)). The same page says `indptr` arrays should be `int32`, because `int64` can cause indexing errors.

The paper stores queries and outputs this way too. It calls them ragged tensors, stored without padding (Sec 3.1.1).

### Paged: a pool of pages and a page table

A growing request cannot reserve one contiguous block, because its final length is unknown. Engines therefore cut the KV cache into fixed-size pages and give each request a list of pages. FlashInfer documents the page table with three arrays ([`kv_layout.rst:96-123`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/docs/tutorials/kv_layout.rst#L96-L123)):

| Array (in the wrappers) | Meaning |
|---|---|
| `paged_kv_indices` | The page ids of all requests, one request after another. |
| `paged_kv_indptr` | Where the pages of each request start in `paged_kv_indices`. |
| `paged_kv_last_page_len` | How many tokens the last page of each request holds. |

The KV length of request `i` is `page_size * (len(page_indices[i]) - 1) + last_page_len[i]` ([`kv_layout.rst:113`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/docs/tutorials/kv_layout.rst#L113)). The last page length must be at least 1 and at most `page_size`.

<figure class="diagram" id="fig-fi1">
<div class="scroll">
--8<-- "fi-fig-01-ragged-and-paged.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 1</span><b>Ragged and paged layouts for three requests.</b> Top: the tokens of three requests packed back to back, with an indptr array. Bottom: the same requests stored in a pool of pages of 4 tokens, with the three page-table arrays. The numbers are an example made for this article, not taken from a real engine.</figcaption>
</figure>

The page size is a parameter, not a constant. The docstring example of the paged prefill wrapper uses `page_size = 16` ([`prefill.py:4090`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L4090)).

### NHD and HND

Inside a page (or a ragged tensor), the dimensions can be ordered two ways. NHD means (tokens, heads, head dim). HND means (heads, tokens, head dim). The docs say NHD is more natural and HND can suit low-precision kernels, and that on fp16 the two differ little ([`kv_layout.rst:6-19`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/docs/tutorials/kv_layout.rst#L6-L19)). The code names them in an enum, `TensorLayout`, with `NHD = 0` and `HND = 1` ([`utils.py:56`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/utils.py#L56)). The wrappers default to `"NHD"`.

### The page table as a block-sparse matrix

The FlashInfer documentation makes one observation that the rest of the design depends on. Each used page can be seen as a non-zero block in a block-sparse matrix, and the CSR format indexes those pages ([`kv_layout.rst:102-103`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/docs/tutorials/kv_layout.rst#L102-L103)). The paper calls this the block-sparse row (BSR) format and uses it for both paged attention and radix-tree prefix sharing (Sec 3.1.1).

<figure class="diagram" id="fig-fi2">
<div class="scroll">
--8<-- "fi-fig-02-page-table-as-bsr.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 2</span><b>A page table seen as a block-sparse matrix.</b> Rows are requests, columns are pages in the pool. A filled block is a page the request reads. The CSR arrays indptr and indices are the same data as the paged_kv_indptr and paged_kv_indices of Fig. 1.</figcaption>
</figure>

Why bother with the matrix view? One kernel design then covers many cache managers. A page table, a radix tree and a single contiguous cache are all block-sparse matrices with different block sizes. The paper notes that tensor cores need tiles of at least 16, and that many sparse libraries limit blocks to 128 x 128. It also says FlashInfer extends BSR to blocks with arbitrary column size B_c (Sec 2.3). With page size 1, the matrix is vector-sparse.

## Attention states and exact merging {.level .level-3}

### The attention state

Take a query q and a set I of key positions. The paper defines two things for this set (Sec 2.2):

```
LSE(I) = log( sum over i in I of exp(q . k_i) )
O(I)   = sum over i in I of  exp(q . k_i) / exp(LSE(I)) * v_i
```

The pair (O(I), LSE(I)) is an **attention state**. It is the output of attention over I, plus the scalar that tells how much weight I carries.

Two states over disjoint sets I and J combine into the state for the union (Sec 2.2):

```
LSE(I u J) = log( exp(LSE(I)) + exp(LSE(J)) )
O(I u J)   = ( exp(LSE(I)) * O(I) + exp(LSE(J)) * O(J) ) / ( exp(LSE(I)) + exp(LSE(J)) )
```

The paper states that this operator is associative and commutative, and that FlashInfer uses it as the reduction operator of attention, in the way addition serves GEMM.

<figure class="diagram" id="fig-fi3">
<div class="scroll">
--8<-- "fi-fig-03-attention-state-merge.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 3</span><b>Split the KV, then merge the states.</b> Two parts of the KV give two attention states. The merge operator gives the state of the whole, in any order. Formulas from paper Sec 2.2.</figcaption>
</figure>

### What the merge makes possible

Because any split of the KV merges back to the exact result, a kernel may cut a long KV sequence into chunks and give each chunk to a different thread block. The same operator joins the output of a shared prefix with the output of a private suffix. Both uses appear in [2.1 Architecture](architecture.md).

### Two things to watch in the code

- Some FlashInfer functions return the LSE. The paged prefill `run()` takes `lse_base: str = "log2"` ([`prefill.py:6676`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/flashinfer/prefill.py#L6676)), so the returned value can be in base 2 and not the natural logarithm of the formula above. Check the base before you merge states yourself.
- The paper says the gather from a paged pool costs a little. Its appendix B puts the gap at about 10 percent for prefill kernels and within 1 percent for decode kernels. Bigger column blocks reduce this cost and reduce flexibility. The series did not measure this.

??? deeper "Go deeper: grouped-query attention and the query tile"
    A GQA model has fewer KV heads than query heads. The paper's intensity formula grows by the group size g for that reason: g query heads read the same K and V.
    The paper's kernels use this. They fuse the query heads of one group into the query-length dimension, so a decode step with l_qo = 1 and g = 8 behaves like a query block of 8 rows (Sec 3.2.2). The code does the same: the planner computes `packed_qo_len = qo_len * gqa_group_size` ([`scheduler.cuh:574`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/include/flashinfer/attention/scheduler.cuh#L574)).
