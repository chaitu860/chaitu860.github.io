---
template: home.html
hide:
  - navigation
  - toc
---

# Learning Inference Infra in Public

## Series

<ol class="series-list">
  <li>
    <a href="from-zero/">
      <span class="series-list__name">From zero</span>
      <span class="series-list__desc">What the machine does, from a single switch up to a small language model in C++. Moving pictures and programs you can run on the page. No background needed. 12 chapters so far.</span>
      <span class="series-list__state">In progress</span>
    </a>
  </li>
  <li>
    <a href="experiments/cache-hit-answers/">
      <span class="series-list__name">Cache test</span>
      <span class="series-list__desc">Does reusing the KV cache make the answers worse? A small vLLM experiment on two models, with what it shows and what it does not. 1 article.</span>
      <span class="series-list__state">Ready</span>
    </a>
  </li>
  <li>
    <a href="lmcache/">
      <span class="series-list__name">LMCache</span>
      <span class="series-list__desc">How LMCache stores and reuses the KV cache of LLM prompts, from first principles to the system design. 9 articles.</span>
      <span class="series-list__state">In progress</span>
    </a>
  </li>
  <li>
    <a href="flashinfer/">
      <span class="series-list__name">FlashInfer</span>
      <span class="series-list__desc">How FlashInfer computes attention for LLM serving: block-sparse KV layouts, JIT-compiled variants and the plan/run scheduler, from first principles to the source. 9 articles.</span>
      <span class="series-list__state">In progress</span>
    </a>
  </li>
</ol>

## How to read this site

I write each note after I read the code, and I fix errors when I find them. The LMCache and FlashInfer articles are written in levels (Overview, How it works, Deep dive), and each one states the source version it is based on. Code changes fast, so check the version before you trust a detail. From zero is different: its chapters build on each other, so read them in order.
