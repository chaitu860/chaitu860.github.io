---
template: series.html
---

# FlashInfer

FlashInfer is a library of GPU kernels for the attention step of LLM serving. This series explains why a serving engine needs such a library, how FlashInfer represents the KV cache, builds its kernels and schedules the work, and where the code goes beyond its paper. It assumes you know what an LLM is and how a transformer generates text, and nothing about FlashInfer.

<!--index-->

## Before you start

You should know:

- What a prompt, a token and a batch are. Article 1.1 builds up attention and the KV cache from there.
- That is all. You do not need to read code. The articles link to source lines so you can check each claim. The two contributor notes, the code map and the hardware and build guide, are the guides to the source tree.

If you want the memory side of the same problem, how a KV cache is stored outside the GPU and loaded back, read the [LMCache series](../lmcache/index.md). The two do not depend on each other.

## Which FlashInfer this describes

The series reads two sources.

- **The paper.** [FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving](https://arxiv.org/abs/2501.01005) (arXiv 2501.01005, v2). It describes FlashInfer v0.2 and attention only.
- **The code.** The repository [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) at commit [`4f2f8ae0`](https://github.com/flashinfer-ai/flashinfer/commit/4f2f8ae0694f06252bbdc230e7d08d0f4609e723), version 0.7.8. It holds the attention library and much more: MoE, GEMM, sampling, communication and newer kernel families.

The series centres on the attention path, the part the paper describes. Where the code has moved on, the text says so, and [3.2 Open questions](open-questions.md) collects the differences. Code links in the articles are pinned to the commit above, so the line numbers stay valid.

## How each article is built

Each article opens in three passes. Read as far as you need.

- **Overview.** What the topic is and why it exists. One screen.
- **How it works.** The components, the data flow and the order of steps.
- **Deep dive.** Internals, numbers, trade-offs and failure modes. Optional detail sits in "Go deeper" blocks that you can open.

Each pass stands on its own. If you stop after the overview, you still have a correct picture.

## How the series is written

- Every claim about FlashInfer behaviour comes from its code or the paper. Where the two disagree, the series says so and trusts the code.
- General background such as attention and memory bandwidth is standard knowledge. The paper's numbers are quoted as the paper gives them. The series ran no benchmark.
- Things that could not be verified are collected in [3.2 Open questions](open-questions.md).
- The prose follows the same short-sentence, active-voice style as the LMCache series.

## Names used in the series

| Name | Meaning |
|---|---|
| Engine | The serving engine that calls FlashInfer: vLLM, SGLang and others. |
| Wrapper | A Python class such as `BatchPrefillWithPagedKVCacheWrapper` that holds buffers and exposes `plan()` and `run()`. |
| Plan | The CPU step that decides how to split and assign the work for a batch. |
| Run | The GPU step that launches the kernel with that plan. |
| Variant | The set of hooks that defines one attention flavour, such as a mask or a soft cap. |
| KV cache | The stored K and V vectors of processed tokens. |
| Paper | The FlashInfer paper, arXiv 2501.01005. "Sec" numbers refer to it. |

The full list is in [3.1 Glossary](glossary.md).
