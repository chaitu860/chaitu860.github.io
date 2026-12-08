---
template: series.html
---

# LMCache

LMCache stores the KV cache of LLM prompts outside GPU memory and loads it back when a prompt repeats. This series explains why that is worth doing, how the system is built, and the design trade-offs. It assumes you know what an LLM is and how a transformer generates text, and nothing about LMCache.

<!--index-->

## Before you start

You should know:

- What a prompt, a token and a batch are. Article 1.1 builds up attention and the KV cache from there.
- That is all. You do not need to read code. Only two contributor notes, the code map and the hardware and build guide, point into the source.

## Which LMCache this describes

This series covers the **multiprocess (MP) design**: LMCache runs as a separate server process, and the inference engine talks to it over gRPC. The older in-process design, in which LMCache ran inside the engine process, now lives in a separate repository and is out of scope. Older blog posts and tutorials describe that design, so do not mix them with this series.

## How each article is built

Each article opens in three passes. Read as far as you need.

- **Overview.** What the topic is and why it exists. One screen.
- **How it works.** The components, the data flow and the order of steps.
- **Deep dive.** Internals, numbers, trade-offs and failure modes. Optional detail sits in "Go deeper" blocks that you can open.

Each pass stands on its own. If you stop after the overview, you still have a correct picture.

## How the series is written

- Every claim about LMCache behaviour comes from its code or documentation. Where the two disagree, the series says so and trusts the code.
- General background such as attention and memory bandwidth is standard knowledge. The numbers and their basis are given.
- Things that could not be verified are collected in [3.2 Open questions](open-questions.md).
- The prose follows the ASD-STE100 style: short sentences, active voice, one name for one thing.

## Names used in the series

| Name | Meaning |
|---|---|
| LMCache server | The separate process started with `lmcache server`. |
| Engine | The inference engine: vLLM, SGLang, TensorRT-LLM or ATOM. |
| Connector | Code that runs inside the engine and talks to the LMCache server. |
| KV cache | The stored K and V vectors of processed tokens. |
| L1 | The CPU memory tier inside the LMCache server. |
| L2 | A persistent or remote tier behind an adapter. |

After first use, "the server" means the LMCache server. The full list is in [3.1 Glossary](glossary.md).
