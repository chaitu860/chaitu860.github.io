---
number: "1.2"
summary: "Why one generic attention kernel does not fit LLM serving: batches of uneven lengths, many cache layouts, many attention variants and many GPU generations. Then the three answers in the paper, and what the paper measured."
depth: [1, 3]
minutes: 8
revision: 4f2f8ae0
status: Draft
repo: flashinfer-ai/flashinfer
---

# The problem FlashInfer solves

!!! note "The short version"
    A serving engine gives the attention kernel a batch that is uneven, changes at every step, and uses a cache layout the engine chose. A kernel written for one layout, one variant and one GPU does not fit. FlashInfer answers with three designs: a block-sparse view of the KV cache, a template that is compiled just in time for each attention variant, and a scheduler that splits the work evenly over the GPU. In the paper, this cut inter-token latency by 29 to 69 percent against a compiler-based backend. The numbers are in level 3.

This article explains why attention in serving is hard to write once, and what FlashInfer does about it.
Read [first-principles](first-principles.md) first. Each level stands on its own.

## Serving gives the kernel an awkward job {.level .level-1}

The FlashInfer paper (arXiv 2501.01005) names two challenges in its introduction (Sec 1).

**Challenge 1: diverse workloads and changing input.**

- A serving step can mix prefill (long query) with batched decode (one-token queries).
- Requests share prefixes, and speculative decoding uses tree-shaped candidates. Both create attention patterns that a plain causal kernel does not cover.
- Query lengths and KV lengths differ inside one batch and change over time. This produces uneven work. The kernel must adapt as the batch changes.

**Challenge 2: hardware and model variety.**

- Cache managers store KV in different formats: pages, radix trees and others.
- Each GPU generation needs its own kernel pipeline.
- Models use GQA, MQA, masks and custom score computations, so the kernel must be flexible.

FlashInfer is an attention engine built for this. It is a library of GPU kernels with a Python API. The serving engine stays in charge of scheduling requests and allocating pages. It builds the page table and calls FlashInfer with it. The README lists the engines that use FlashInfer: SGLang, vLLM, TensorRT-LLM, TGI, MLC-LLM, LightLLM, lorax and ScaleLLM ([`README.md:246-256`](https://github.com/flashinfer-ai/flashinfer/blob/4f2f8ae0694f06252bbdc230e7d08d0f4609e723/README.md#L246-L256)). The paper itself names vLLM, MLC-Engine and SGLang (Sec 1).

LMCache, the subject of the [other series on this site](../lmcache/index.md), works at another layer. It moves KV cache between memory tiers. FlashInfer computes attention over KV that is already in GPU memory.

## Three designs, one for each part of the problem {.level .level-2}

| Problem | Design in the paper | Where it is explained |
|---|---|---|
| Many cache layouts | Treat the KV cache as a block-sparse matrix. Compose several such matrices for shared prefixes. (Sec 3.1) | [2.1 Architecture](architecture.md) |
| Many variants and GPUs | A kernel template with hooks for the attention variant, compiled just in time. (Sec 3.2) | [2.1 Architecture](architecture.md) |
| Uneven, changing batches | A scheduler that splits and balances the work, with planning separated from running. (Sec 3.3) | [2.1 Architecture](architecture.md) |

### Why uneven batches hurt

Take a decode batch of four requests whose KV lengths are 8192, 1024, 512 and 256 tokens. If one thread block handles one request, the first block does 32 times the work of the last. The GPU waits for that block while the others sit idle.

The fix is to cut the long request into chunks and spread the chunks over the blocks. Fig. 4 shows this on a toy batch. Cutting is safe because partial results merge exactly (see Fig. 3 in [1.1](first-principles.md)).

<figure class="diagram" id="fig-fi4">
<div class="scroll">
--8<-- "fi-fig-04-load-imbalance.svg"
</div>
<p class="hint">Scroll sideways inside the figure to see all of it.</p>
<figcaption><span class="fig">FIG. 4</span><b>One block per request versus split KV.</b> Toy example with four requests. The numbers are chosen so the work divides evenly. The real planner is more careful, see 2.1.</figcaption>
</figure>

### Why the plan is separate from the run

A good split depends on the lengths of the requests, and the lengths change at every step. Computing the split inside the GPU kernel would slow it down. The paper therefore computes the schedule on the CPU in a **plan** step, once per generation step, and reuses it for every layer. The GPU then **runs** the kernel with that plan (Sec 3.3, 3.4).
This also matters for CUDA graphs. A graph records a fixed sequence of launches. The paper says the run step is compatible with CUDA graphs and the plan step, which runs on the CPU, is not captured (Sec 3.4).

### Why compile just in time

Attention has many small variants: a mask, a sliding window, a soft cap on the logits, a position encoding fused into the kernel, a different normalisation. Writing and shipping one kernel for each combination, for each data type, for each GPU, is too many kernels. The paper instead gives users a template with hooks. FlashInfer fills in the hooks and compiles the kernel on first use (Sec 3.2.3). The paper says its approach is inspired by FlexAttention.

## What the paper measured, and what it did not {.level .level-3}

All numbers below come from the paper. The series did not run these benchmarks.

**Setup (Sec 4).** FlashInfer v0.2 on A100 40GB SXM and H100 80GB SXM, CUDA 12.4, PyTorch 2.4.0, FP16 storage and compute.

| Experiment | Baseline | Result |
|---|---|---|
| End-to-end serving inside SGLang v0.3.4 (Sec 4.1), Llama 3.1 8B on one H100 and 70B on four H100 | SGLang with the Triton backend | Inter-token latency down 29 to 69 percent (abstract and Sec 1). Figure 7 of the paper shows the per-case values. |
| Long context, StreamingLLM with a fused RoPE kernel, Vicuna-13B (Sec 4.3) | Unfused RoPE plus FlashAttention | Inter-token latency down 28 to 30 percent. The fused kernel reaches 1.6 to 3.7 times the memory bandwidth utilisation. The paper says the fused kernel took about 20 lines of code. |
| Parallel generation in MLC-Engine with prefix caching, request rate 16 (Sec 4.4) | The engine without FlashInfer attention | For parallel samples n = 4 to 32 the speedups peak at n = 4: on 8B, ITL down 13.73 percent and TTFT down 16.41 percent. On 70B, ITL down 17.42 percent and TTFT down 22.86 percent. The gain flattens at large n. |

The abstract calls the end-to-end baseline "compiler backends". Section 4.1 names Triton. This site uses the specific name.

**Limits stated in the paper.**

- Only the forward pass of attention is supported. Backward kernels are future work (Sec 6).
- The paper's scheduler and kernels target the attention layers. It says nothing about the MoE, GEMM, sampling and communication code that the repository holds today. See [2.3 Subsystems](subsystems.md).

**The paper and the code differ.** The paper describes FlashInfer v0.2. The repository this series reads is at version 0.7.8 (`version.txt`) and is much larger. [3.2 Open questions](open-questions.md) lists the places where the paper and the code do not agree.

**What FlashInfer does not do.**

- It does not allocate pages or schedule requests. The engine does.
- It does not store KV outside the GPU or move it between nodes. That is a job for a system like LMCache.
