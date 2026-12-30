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
  <li>
    <a href="chapter-5/">
      <span class="series-list__name">5. Why is the next number almost free?</span>
      <span class="series-list__desc">What is really carried when one number is fetched, and why swapping two lines of a loop can make it many times faster.</span>
      <span class="series-list__state">Ready</span>
    </a>
  </li>
  <li>
    <a href="chapter-6/">
      <span class="series-list__name">6. Can two programs own the same address?</span>
      <span class="series-list__desc">Pages, the table that turns a program's addresses into real places, and what the compiler does with your code.</span>
      <span class="series-list__state">Ready</span>
    </a>
  </li>
</ol>

## Part 2: A tiny language model in C++

From counting which letter follows which, to learning, attention and the key/value cache, in programs short enough to read whole.

<ol class="series-list">
  <li>
    <a href="chapter-7/">
      <span class="series-list__name">7. Guess the next letter</span>
      <span class="series-list__desc">The smallest language model there is: count which letter follows which, then write with it. And what a table of counts can never do, however long it gets.</span>
      <span class="series-list__state">Ready</span>
    </a>
  </li>
  <li>
    <a href="chapter-8/">
      <span class="series-list__name">8. How do you learn what you cannot count?</span>
      <span class="series-list__desc">Start with numbers that know nothing, look at what really came next, and nudge them. The bars end up where counting would have put them, without a single count.</span>
      <span class="series-list__state">Ready</span>
    </a>
  </li>
  <li>
    <a href="chapter-9/">
      <span class="series-list__name">9. Can letters share what they learned?</span>
      <span class="series-list__desc">Give each letter a short list of numbers in place of a row of its own, and what is learned from one stretch of text changes the guess after another. It beats plain counting on size, not on score, and the chapter shows why.</span>
      <span class="series-list__state">Ready</span>
    </a>
  </li>
  <li>
    <a href="chapter-10/">
      <span class="series-list__name">10. Which earlier letters matter now?</span>
      <span class="series-list__desc">Attention, worked by hand on three letters: how a letter asks a question of the ones before it, how they are scored, and how what they hold is mixed.</span>
      <span class="series-list__state">Ready</span>
    </a>
  </li>
  <li>
    <a href="chapter-11/">
      <span class="series-list__name">11. What does the whole machine do for one letter?</span>
      <span class="series-list__desc">The model from end to end, every number followed from the letters that go in to the chance of the letter that comes out, and then the text it writes.</span>
      <span class="series-list__state">Ready</span>
    </a>
  </li>
  <li>
    <a href="chapter-12/">
      <span class="series-list__name">12. Why work it all out again?</span>
      <span class="series-list__desc">Most of the work for each new letter was already done for the letter before. Keep it, and writing becomes many times faster, at a price in memory that grows with the conversation.</span>
      <span class="series-list__state">Ready</span>
    </a>
  </li>
</ol>

If you already know how a transformer generates text and want to see real systems, go to the [LMCache series](../lmcache/index.md) or the [FlashInfer series](../flashinfer/index.md).
