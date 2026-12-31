---
summary: "Reusing a saved prompt often changes the words of the answer. Does it also make the answer wrong? A small test with vLLM, two models and one GPU."
minutes: 7
status: Draft
---

# Does reusing the KV cache make the answers worse?

!!! note "The short version"
    When vLLM reuses saved work for a prompt, the text of the answer often changes. In this test I could not show that the answers become wrong more often. A small loss is still possible. Always cutting the prompt at the same places makes the answer repeatable, but it does not make it more accurate, and it costs time.

## What is the KV cache?

A language model reads your prompt token by token. A token is a word or a piece of a word. For every token, the model computes some numbers called keys and values, and it needs them again for every new token it writes.

**Why not compute them again each time?** Because that would be slow. So the model saves them. The saved numbers are called the **KV cache**.

## What is a cache hit?

Say two people ask different questions about the same long document:

```
request 1:  [long document] + "Who won?"
request 2:  [long document] + "When was it?"
```

The document is the same, so its keys and values can be reused. The second request skips the document and only computes its own question. This is called a **prefix-cache hit**. When nothing can be reused, the request is **cold**.

A hit saves a lot of time. So servers use it wherever they can.

## Why would anyone compress the cache?

Because it is big. A long conversation can take gigabytes of GPU memory. vLLM can store each number in about 4 bits instead of 16, so the cache becomes much smaller.

But 4 bits can't hold the exact number. You get back a value that is close, not equal.

## So why does a hit change the answer?

Look at what the model reads in each case, using vLLM's 4-bit cache:

```
cold:  document read with exact numbers
hit:   document read with 4-bit numbers
```

In the cold case, the model has just computed the document's keys and values, so it still has the exact ones. In a hit, only the 4-bit copies exist. The same prompt goes in, but the model works with slightly different numbers.

Usually that changes nothing. But sometimes two words are almost equally likely, and a tiny difference makes the model pick the other one. After that, the rest of the text can go a different way.

## How often does the text change?

I ran 84 prompts three times each: cold, cold again, and as a hit. The model always picks the most likely token, so there is no randomness in the choice.

| Model | Cache | Changed |
|---|---|---|
| Qwen3-4B | 4-bit | 83 of 84 |
| Qwen3-4B | 16-bit | 48 of 84 |
| Llama-3.1-8B | 4-bit | 83 of 84 |
| Llama-3.1-8B | 16-bit | 42 of 84 |

Running the same prompt cold twice never changed the text. So the changes really come from the hit.

**Why does it happen even with the normal 16-bit cache?** Because 16-bit numbers are rounded too. The GPU computes the document in batches of a different size in the two cases, and the rounding comes out slightly different. This is a known effect. Compression makes it happen more often.

## Can we stop it?

Yes. The text changes because the prompt is processed in different pieces when it is cold and when it is a hit. So always cut the prompt at the same places, for example after every 512 tokens. Then both cases do exactly the same steps.

With these fixed cuts, **0 of 84 texts changed**, in every setup I tried.

This idea is not mine. [vLLM pull request #46592](https://github.com/vllm-project/vllm/pull/46592) proposes it for the normal cache. What I add is a measurement that it also works with the 4-bit cache.

## But is a different answer a worse answer?

Not always. "It has 3 windows" and "There are 3 windows" are different texts, and both can be right. So I needed questions with known answers:

- reading questions (SQuAD), where the answer is a few words from a Wikipedia text;
- school maths problems (GSM8K), where the answer is a number.

The first 2,048 tokens are the reused part. Before the run I wrote down which number would decide the question: on the reading questions, the accuracy after a 4-bit hit minus the accuracy of a 4-bit cold run.

| Right answers | 4-bit cold | 4-bit hit | 4-bit, fixed cuts | 16-bit cold | 16-bit hit |
|---|---|---|---|---|---|
| Qwen3-4B, 1,500 reading questions | 70.0% | 68.9% | 68.7% | 70.8% | 70.8% |
| Llama-3.1-8B, 900 reading questions | 70.0% | 69.8% | 68.6% | 70.0% | 70.1% |
| Qwen3-4B, 300 maths problems | 86.0% | 86.7% | 85.7% | 90.3% | 90.3% |

## Qwen lost 1.1 points. Isn't that a loss?

It could be luck. On 31 questions only the hit was right, and on 48 only the cold run was right. With other questions, those counts would come out a bit different.

So I calculated a 95% range, which shows how much the result could move by chance:

| Model | 4-bit hit minus cold | 95% range |
|---|---|---|
| Qwen3-4B | -1.1 points | -2.3 to 0.0 |
| Llama-3.1-8B | -0.2 points | -1.6 to +1.1 |

If a range is completely below 0, the hit is very likely worse. Neither range is. But Qwen's ends exactly at 0, so it is a close call.

**The honest answer is: I could not show a loss, and I can't rule out a small one.** For Qwen it could be up to 2.3 points.

## Do the fixed cuts give better answers?

No. They give the same answer every time, and that is all. On the reading questions they scored 1.3 points (Qwen) and 1.4 points (Llama) below the normal 4-bit cold run. This was a side comparison, not the main question.

That makes sense. With cuts, the cold run also reads the earlier pieces of the prompt from their 4-bit copies. So cold and hit are now equal, but both use the less exact numbers.

## What do the cuts cost?

Time. The GPU works best on large pieces, and cuts make the pieces small. I measured this on Qwen3-4B with the 4-bit cache:

| | One large piece | Cuts every 512 tokens |
|---|---|---|
| First token, prompt of 2,088 tokens | 353 ms | 540 ms (+53%) |
| First token, prompt of 7,680 tokens | 1,459 ms | 1,963 ms (+35%) |
| 16 requests at once | 14.8 s | 17.1 s (+16%) |

I made the cuts with an existing vLLM setting, `max_num_batched_tokens=512`. That worked because I sent one request at a time in the text and accuracy tests. On a busy server this setting is not enough, because several requests share the 512 tokens and the cuts move. A version built for this could also be faster.

## What hurt the answers most?

The compression itself. On the maths problems, the 4-bit cache scored 4.3 points below the 16-bit cache, and both of those runs were cold. The range is -7.3 to -1.7.

This was not the main question of the test, and I made many comparisons, so please treat it as a hint. On the reading questions the gap was much smaller: 0.8 points for Qwen and none for Llama.

## So when are fixed cuts useful?

When you need the same request to give the same answer every time: automated tests, audits, or finding a bug. If you only want better answers, this test gives you no reason to use them.

## What this test does not show

- It covers two models, one GPU type (NVIDIA L4) and one version (vLLM 0.36.0).
- Requests were sent one at a time in the text and accuracy tests. A busy server may behave differently.
- The answers were short, and the reused part was always 2,048 tokens. Longer ones may lose more.
- 300 maths problems can only show large differences.
- The test scripts and the raw answers are not published yet.

If you want the background first, [From zero, chapter 12](../from-zero/chapter-12/index.html) builds the KV cache from nothing.
