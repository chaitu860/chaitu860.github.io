# From zero

This series starts with a light switch and works up to a small language model running in C++. It is for anyone who wants to understand what a machine does when it runs a model, and who would rather begin at the bottom than at the top. Nothing appears before there is a reason for it, so you do not need to know C++, hardware or machine learning to start.

Each chapter is one page that you read from top to bottom. The pictures move by themselves. The programs can be changed and run on the page, and the numbers come from programs that were really run.

## Part 1: What the machine does

<ol class="series-list">
  <li>
    <a href="chapter-1/">
      <span class="series-list__name">1. Reading a float by hand</span>
      <span class="series-list__desc">What is inside the machine after <code>float x = 3.14f;</code> runs? Switches, bytes, hex, how a float is stored, why 3.14 never fits exactly, and why the bytes look backwards in memory.</span>
      <span class="series-list__state">Ready</span>
    </a>
  </li>
  <li>
    <a href="chapter-2/">
      <span class="series-list__name">2. Where x lives while the program runs</span>
      <span class="series-list__desc">Who does the multiplying, what an address is, and why every function call needs a place of its own. Registers, instructions and the stack, each met when it is needed.</span>
      <span class="series-list__state">Ready</span>
    </a>
  </li>
  <li>
    <a href="chapter-3/">
      <span class="series-list__name">3. How does the machine find number 700 of a thousand?</span>
      <span class="series-list__desc">Arrays and pointers, why counting starts at 0, and how reading one place too far can make a fast build say that 99 is in a table that does not hold it.</span>
      <span class="series-list__state">Ready</span>
    </a>
  </li>
  <li>
    <a href="chapter-4/">
      <span class="series-list__name">4. Why does adding up take so long?</span>
      <span class="series-list__desc">The one operation a model spends its time on, why adding in another order gives another answer, how the same loop becomes 20 times faster, and why it then waits for memory.</span>
      <span class="series-list__state">Ready</span>
    </a>
  </li>
</ol>

Coming next, in this order:

- **5. Why neighbours are fast.** Cache lines and strides.
- **6. Addresses that are not real.** Virtual memory, pages, and what the compiler does with your code.

## Part 2: A tiny language model in C++

From counting which letter follows which, to learning, attention and the key/value cache, in programs short enough to read whole.

If you already know how a transformer generates text and want to see real systems, go to the [LMCache series](../lmcache/index.md) or the [FlashInfer series](../flashinfer/index.md).
