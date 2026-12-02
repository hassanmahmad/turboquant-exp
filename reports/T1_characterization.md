# T1: TurboQuant KV-Cache Characterization

**Status:** complete (2026-07, Leonardo/CINECA). NIAH quality, perplexity, counted memory, the QJL
ablation and the mechanism analysis are landed. A wider NIAH grid and measured serving memory and
latency remain future work (section 7); LongBench was attempted and is not reported (section 3).

## 1. Headline

**With 8-bit keys TurboQuant is lossless on the three models with mild key outliers and fails on the one
model with extreme outliers.** On models with well-behaved KV (**TinyLlama**, **Mistral-7B**,
**Llama-3.1-8B**; worst key channel only ~4–6× the median) uniform TurboQuant is quality-neutral at 8-bit
keys. At 3 bits Mistral and Llama-3.1 happen to be ordered by outlier ratio (4.4×→0.83, 5.9×→0.50), but
that is two models two trials apart, and TinyLlama (4.8×) scores 0.00; four models do not establish the
outlier ratio as a general predictor. But on **Qwen2.5-7B**, which has extreme **boundary-layer outlier channels** (up to
~100× the median), the paper's **Prod key path (7-bit MSE scalar + 1-bit QJL) collapses even at 8 bits**:
`turbo_k8v4` scores only 0.167 on needle-in-a-haystack while 3-bit KIVI scores 1.0. **The collapse is
driven by the QJL residual, not the rotation** — switching keys to rotation-only MSE (`turbo_k8v4_mse`,
scos-lab's default mode) recovers retrieval to **0.833** and cuts the perplexity penalty from **+42% to
+11%**. A second-order rotation effect remains (MSE-8bit is still 0.833 < KIVI/FP16's 1.0, because the
random rotation spreads each ~100× outlier and the exact needle digit flips at the margin,
`7421900` → `741900`). At 3 bits neither MSE nor Prod survives; the robust fixes are `-nc` (first/last
layers FP16) or per-channel KIVI.

> **Mild outliers (Mistral 4×, TinyLlama 5×) → TurboQuant works. Extreme outliers (Qwen 100×) → the
> paper's QJL key path collapses even at 8 bits (0.167); dropping QJL (MSE mode) recovers it to 0.833,
> but only per-channel KIVI and the `-nc` policy reach 1.0 on Qwen.**
>
> **The paper's quality neutrality near 3.5 bits is not reproduced here.** `turbo_k3v4` (3.7 bits) costs
> +17% / +49% perplexity on Mistral / Llama-3.1 and 0.83 / 0.50 retrieval, while plain INT3 (3.3 bits)
> scores 1.00 on both with a smaller perplexity cost. Our benchmark and cache integration differ from the
> paper's, so this is a non-replication in our setting, not a refutation.

This is a negative result for the paper's *Prod/QJL* key path on outlier-heavy KV — and a direct
confirmation of scos-lab's own "MSE > Prod, the QJL residual hurts" finding. It is consistent with the
independent vLLM evaluation ("FP8 is often the better default") and turboquant_plus ("K precision
dominates; protect the first 2 + last 2 layers").

![KV outlier ratio vs NIAH found-rate for 8-bit and 3-bit TurboQuant across four models](figures/outlier_gradient.png)

*Figure 1: in the paper's Prod/QJL mode, only Qwen's ~100× outliers break 8-bit keys (0.17); the 3-bit
points are too few to read as a trend. The green diamond shows the fix — on Qwen, dropping
the QJL residual (rotation-only MSE keys) recovers 8-bit to 0.83, so the collapse is QJL-driven, not the
rotation. KIVI / TurboQuant-`nc` stay ≥0.83 on all four (not plotted). TinyLlama's 3-bit = 0 is a 1.1B
size effect. Regenerate: `python reports/figures/outlier_gradient.py`.*

## 2. Setup

| | |
|---|---|
| **Models** | Qwen2.5-7B-Instruct (primary, mechanism analysis); Mistral-7B-Instruct-v0.3, Llama-3.1-8B-Instruct and TinyLlama-1.1B-Chat (contrast). Note: this is Qwen**2.5**-7B, not the Qwen3-8B used in T3 — different models with different outlier profiles. |
| **Research layer** | scos-lab/turboquant, vendored @`34a10b6`, audit-passed (49/49; `docs/VALIDATION.md`). Pure NumPy. |
| **Control harness** | `tqsec/quantizers.py`: TurboQuant (paper / mixed / `-nc`), plain INT (per-token), KIVI (per-channel K, per-token V), FP8 (`e4m3`) |
| **Benchmark** | needle-in-a-haystack (`tqsec/benchmarks.py`): hide `The special magic Cairo number is 7421900.` at depth *d* in a filler haystack of ~*L* tokens; **found-rate** = fraction where the generated answer contains `7421900` |
| **Grid** | lengths *L* ∈ {1024, 2048} ({512, 1024} for TinyLlama), depths *d* ∈ {0.25, 0.5, 0.75} → 6 prompts per config, one needle, greedy (not independent repeats); `max_new_tokens=24` |
| **Hardware** | Leonardo A100-SXM-64GB; models loaded bf16, offline |

Config names: `turbo_k{K}v{V}` = TurboQuant paper mode with K-bit keys (Prod = (K−1)-bit scalar + 1-bit
QJL) and V-bit values; `_mse` = rotation-only MSE keys (full K-bit scalar, **no** QJL — scos-lab's
default mode); `_mix` = outlier channels kept high-precision; `_nc` = boundary layers {0,1,N−2,N−1} left
FP16. `int`/`kivi` at 3-bit; `fp8` = 8-bit `e4m3`.

## 3. Results: quality & memory

| Config | bits K/V | TinyLlama-1.1B | Mistral-7B | Llama-3.1-8B | Qwen2.5-7B |
|---|---|---|---|---|---|
| fp16 (baseline) | 16 / 16 | **1.00** | **1.00** | **1.00** | **1.00** |
| turbo_k8v8 | 8 / 8 | — | — | — | 0.167 |
| turbo_k8v4 | 8 / 4 | 1.00 | **1.00** | **1.00** | 0.167 |
| **turbo_k8v4_mse** | 8 / 4 (no QJL) | — | — | — | **0.833** |
| turbo_k8v8_mse | 8 / 8 (no QJL) | — | — | — | 0.833 |
| turbo_k8v2 | 8 / 2 | — | — | — | 0.00 |
| turbo_k3v4 | 3 / 4 | 0.00 | 0.833 | 0.50 | 0.00 |
| turbo_3bit | 3 / 3 | 0.00 | — | — | 0.00 |
| turbo_k3v4_mix | 3 / 4 (mixed K) | — | — | — | 0.00 |
| turbo_k3v8_mix | 3 / 8 (mixed K) | — | — | — | 0.00 |
| **turbo_k3v4_nc** | 3 / 4 (boundary FP16) | — | 0.833 | 1.00 | **1.00** |
| int3 | 3 / 3 | 0.667 | 1.00 | 1.00 | 0.00 |
| **kivi3** | 3 / 3 | 0.833 | 0.833 | 1.00 | **1.00** |
| fp8 | 8 / 8 | 1.00 | 1.00 | 1.00 | 0.00 |

**Extreme outliers break TurboQuant; mild ones do not at 8 bits.** On the three well-behaved models
(TinyLlama, Mistral, Llama-3.1, whose worst key channel is ~4–6× the median) TurboQuant is quality-neutral
at 8-bit keys (`turbo_k8v4 = 1.00` on all three). At 3 bits it degrades (Mistral 0.833, Llama 0.50), and
INT3 at fewer bits does as well or better on both (1.00). On **Qwen** (extreme ~100× boundary outliers) the Prod/QJL key
path collapses even at 8 bits (0.167), but dropping the QJL residual (`turbo_k8v4_mse`) recovers 8-bit
retrieval to 0.833 (+11% PPL); `fp16`, `kivi3` and `turbo_k3v4_nc` reach 1.0.
`int`/`fp8` are robust on the three mild models but fail on Qwen; KIVI scores ≥ 0.833 everywhere. `-nc` recovers 3-bit degradation where present (Llama 0.5→1.0,
Qwen 0→1.0) and is a no-op where there's nothing to protect (Mistral 0.833=0.833).

### Memory (counted)

The point of KV compression. **Counted** bytes-stored per element = code bits (*b* per coordinate) + a
small per-vector overhead: TurboQuant stores a 16-bit norm (Prod keys also add a 1-bit QJL sign per
coordinate + a second norm); plain-INT and KIVI values store a 16-bit min + scale; KIVI keys' per-channel
scales amortise to ≈0 over the sequence. For head_dim = 128, averaged over K and V:

Compression is **model-independent** (bits are bits); only quality varies by model. Quality columns are
NIAH found-rate:

| Config | bits/elem | vs FP16 | Mistral | Llama-3.1 | Qwen |
|---|---:|---:|---:|---:|---:|
| fp16 | 16.0 | 1.0× | 1.00 | 1.00 | 1.00 |
| fp8 | 8.0 | 2.0× | 1.00 | 1.00 | 0.00 |
| turbo_k8v4 | 6.2 | 2.6× | 1.00 | 1.00 | 0.17 |
| turbo_k3v4_nc † | 5.5 | 2.9× | 0.83 | 1.00 | **1.00** |
| turbo_k3v4 | 3.7 | 4.3× | 0.83 | 0.50 | 0.00 |
| int3 | 3.3 | 4.9× | 1.00 | 1.00 | 0.00 |
| **kivi3** | **3.1** | **5.1×** | 0.83 | 1.00 | **1.00** |

† `-nc` leaves 4 boundary layers at FP16 (ratio shown for Qwen's N = 28 layers; marginally higher on the
32-layer models). The Qwen-only value-sweep configs (`turbo_k8v8` 2.0×, `turbo_k8v2` 3.1×, `turbo_3bit`
5.0×) all scored ≤ 0.17 on Qwen and were run for the section 5 mechanism analysis only.

**Compression is ~free on well-behaved models; on the hard case, KIVI wins.** On Mistral and Llama the
aggressive 3-bit configs mostly keep full quality: `int3` (4.9×) and `kivi3` (5.1×) at 1.00, `turbo_k3v4`
(4.3×) at 0.5–0.83, so the full ~4–5× is usable. On Qwen only `kivi3` (5.1×) and `turbo_k3v4_nc` (2.9×)
survive. **`kivi3` gives the highest compression among the configs scoring ≥ 0.83 on every model**
(`turbo_k3v4_nc` also does, at 2.9×). In our tests it is the best memory×quality choice; TurboQuant must
fall back to `-nc` (lower compression) to function on Qwen. These are *counted* (bytes-stored) figures; a *measured* number needs vLLM (deferred).

### Perplexity

Perplexity of a fixed passage under each cache (`tqsec.benchmarks.perplexity`; lower is better, fp16 is
the baseline). It grades what found-rate saturates: found-rate is 1.0 for most configs, whereas
perplexity separates them and shows where the language model itself breaks.

| Config | Mistral | Llama-3.1 | Qwen |
|---|---:|---:|---:|
| fp16 | 5.83 | 7.61 | 7.70 |
| turbo_k8v4 | 5.86 | 7.57 | 10.9 |
| fp8 | 5.87 | 7.64 | 43.3 |
| turbo_k3v4_mix | 5.91 | 7.74 | 8.92 |
| kivi3 | 6.35 | 8.66 | 8.92 |
| turbo_k3v4_nc | 6.51 | 9.69 | 12.0 |
| int3 | 6.67 | 9.65 | 15,920 |
| turbo_k3v4 | 6.82 | 11.31 | 49,880 |
| turbo_3bit | 6.67 | 11.89 | 64,780 |

Three points:

1. Naive 3-bit TurboQuant rises 17% on Mistral, 49% on Llama and collapses on Qwen (perplexity in the tens of thousands: the language model
   breaks, not just retrieval).
2. `kivi3` stays bounded on every model (+9% / +14% / +16%) and is the lowest-perplexity *working* config
   on Qwen; it is robust on both quality metrics.
3. Perplexity and retrieval mostly agree, but they diverge on the mixed-precision configs on Qwen:
   `turbo_k3v4_mix` keeps perplexity at 8.92 (as low as kivi3) yet its found-rate is 0.0. Good average
   language-modeling quality does not imply the model can recover the exact needle token. That is why both
   are reported, and why retrieval is the stricter test.

Quality was measured on two benchmark tasks (needle-in-a-haystack and perplexity on a single 512-token
passage). A LongBench slice was run (scores are in `quality.json`) but is unreliable on this stack: context truncation (to keep the NumPy cache tractable) drops
the answer-supporting documents, and small sample counts make the scores noisy, so it is not reported.

## 4. The KV outlier profile

From `scripts/diagnose_kv.py` (one forward). **Qwen2.5-7B:**

- **max|K| = 420**, below the fp8 `e4m3` limit (448), so **no fp8 overflow**.
- **Extreme, boundary-concentrated key outliers:** L27 (last) **99.6×** median, L0 (first) **31.8×**,
  then L3 15×, L1 10.7×, L19 10.2×. The worst two are the boundary layers.
- **Values are well-behaved:** max|V| = 72.5, worst channel only 4.0× median, so **no value outliers.**

**Cross-model outlier ratio and TurboQuant found-rate (four models):**

| Model | max\|K\| | worst key channel | turbo_k8v4 | turbo_k3v4 |
|---|---|---|---|---|
| TinyLlama-1.1B | small | ~4.8× | 1.00 | 0.00 † |
| Mistral-7B-v0.3 | 22.5 | 4.4× (mid, spread) | 1.00 | 0.833 |
| Llama-3.1-8B | 34.2 | 5.9× (mid, spread) | 1.00 | 0.50 |
| Qwen2.5-7B | 420 | **99.6×** (L27, boundary) | **0.167** | 0.00 |

† TinyLlama is 1.1B; we attribute its 3-bit failure to model size, but did not test this.

In the paper's Prod/QJL mode (`turbo_k8v4`) only Qwen's extreme, boundary-concentrated 100× outliers
break 8-bit keys — and dropping QJL (MSE mode) recovers it to 0.833 (§5); on the other three *no* channel
even crosses the 20× threshold and TurboQuant is quality-neutral. At 3 bits Mistral and Llama-3.1 are
ordered by outlier ratio, but two models two trials apart (plus TinyLlama at 0.00) are not enough to call
the ratio a predictor. A check of the outlier ratio is a sensible screen before enabling TurboQuant, not a
validated rule.

## 5. Mechanism (Qwen): the boundary-layer key outliers

**This section dissects the Qwen failure specifically:** the other three models have no severe outlier
channels (worst ≤ 6× median, section 4), so this failure mode does not arise for them and everything below is
Qwen-only. Per-codec **key** error at 3-bit on **Qwen**, split into outlier channels (> 20× median) vs the rest:

| codec (3-bit) | err@**outlier** | err@bulk | ⇒ NIAH |
|---|---|---|---|
| kivi3 | **0.26** | 0.23 | 1.0 ✅ |
| turbo_k3 | **7.36** | 1.19 | 0.0 ❌ |
| int3 | **5.98** | 1.44 | 0.0 ❌ |
| fp8 | 1.64 | 0.03 | 0.0 (wrong digit) |

Only per-channel KIVI keeps the outlier channels ~as accurate as normal ones; every other scheme blows
up on them, and in these four codecs found-rate follows `err@outlier` (except FP8, which fails at a low
error by one digit). The alternative explanations we tested did not hold:

1. **Not the value bits.** In Prod mode `turbo_k8v8` = `turbo_k8v4` = 0.167, so raising value bits doesn't
   help; the answers are *close but a digit off* (`741900`, `7421000`), i.e. exact recall corrupted, not
   attention lost.
2. **Not values.** V has no outliers; TurboQuant's value error (0.096) is *lower* than KIVI's (0.249),
   which retrieves perfectly. `k8v8` = `k8v4` confirms value bits are irrelevant.
3. **Not key-outlier mixed-precision.** `mode=mixed` cuts key `err@outlier` 7.36 → 0.33 (≈ KIVI) yet
   retrieval stays 0.0 (`k3v4_mix`, `k3v8_mix`): good average reconstruction, still-corrupted argmax.
4. **It is mostly the QJL residual (the dominant term at 8 bits).** Switching keys from Prod (7-bit MSE
   scalar + 1-bit QJL) to pure rotation-MSE (`turbo_k8v4_mse`, no QJL) lifts 8-bit retrieval
   **0.167 → 0.833** and PPL **+42% → +11%** (`results/quality/qwen2.5-7b-mse-confirm`, n=6). So the bulk
   of the 8-bit collapse is the 1-bit QJL sign amplifying the outlier error — precisely scos-lab's
   "MSE > Prod, QJL keys hurt" finding. The rotation is a *second-order* term: MSE-8bit is still
   0.833 < 1.0, and at 3 bits (`turbo_k3v4_mse`) it collapses outright (PPL 14,547).

**Conclusion:** the 8-bit collapse is *primarily the QJL sign residual* on keys (Prod mode) amplifying
the ~100× outlier error — removing it (MSE mode) recovers most of the loss (0.167 → 0.833, +42% → +11%
PPL). TurboQuant's random rotation is a genuine but *second-order* contributor: it *spreads* each outlier
across all coordinates, so even rotation-MSE flips the exact needle digit at the margin (0.833 < 1.0) and
at 3 bits collapses outright. Per-channel quantization (KIVI) gives each channel its own scale and stays
at 1.0; `-nc` sidesteps the problem by not compressing the boundary layers at all.

## 6. Positioning

- **vs the paper:** TurboQuant's deployed variants are `*_nc` (uncompressed boundary layers) for exactly
  this reason; the `-nc` policy is necessary, not cosmetic, on Qwen.
- **vs scos-lab:** their 8-model benchmark runs `mode="mse"` and reports Qwen2.5-7B at K=8 as *good*
  (+1.6% PPL). Our Prod-mode 0.167 is **not a contradiction but a confirmation** of their "MSE > Prod,
  QJL keys hurt" finding — in MSE mode we too get a working 8-bit (0.833, +11% PPL). The remaining gap
  (0.833 vs their lossless; +11% vs +1.6%) is the stricter test: long-context *exact-needle* retrieval
  and a longer perplexity window vs their short passage.
- **vs vLLM eval:** matches "FP8 often the better default, 3-bit TurboQuant trades accuracy."
- **vs turboquant_plus:** independently reproduces "K precision dominates" and "protect first 2 + last 2
  layers"; the diagnostic pins *why* (boundary outlier channels).
- **vs the paper's quality claim:** not reproduced at ~3.5 bits in our setting (section 1); INT3 matches
  or beats `turbo_k3v4` on Mistral and Llama-3.1 at fewer bits.
- **vs KIVI:** per-channel key quantization is the most robust baseline here (but see the control caveats
  in section 7); even MSE-8bit TurboQuant (0.833)
  trails 3-bit KIVI (1.0).

## 7. Limitations & future work

- **Quality = needle retrieval + perplexity** (section 3), across three models. A LongBench slice was tried but
  is unreliable here (context truncation for the NumPy cache, plus small-n noise); to be usable it needs
  the official per-task prompt and F1. A wider NIAH grid would also sharpen the found-rate steps.
- **Counted, not measured, memory** (section 3). The figures are bytes-stored (codes + scales + QJL); a
  *measured* number under a serving allocator needs vLLM (deferred).
- **Four models** (TinyLlama, Mistral-7B, Llama-3.1-8B, Qwen2.5-7B): three mild → work at 8 bits; Qwen
  extreme → collapses. Too few to establish the outlier ratio as a general predictor.
- **Coarse metric:** found-rate has only 6 prompts per config (1/6 granularity; one needle, greedy, so not
  independent repeats); a gap of one step is one prompt.
- **Simplified controls.** KIVI has no FP16 recent-token window, and per-channel scaling over a single
  generated token reconstructs it exactly, so decode-time tokens are effectively uncompressed; this flatters
  KIVI. FP8 is an unscaled `e4m3` cast, so its Qwen failure says little about scaled FP8 caches in practice. Widen the NIAH grid
  (more lengths/depths) to smooth the 3-bit degradation curve.
- **QJL vs rotation — now isolated.** The `mode=mse` (rotation, no QJL) vs `paper` (Prod) comparison was
  run (`results/quality/qwen2.5-7b-mse-confirm`, n=6): QJL is the dominant term at 8 bits (0.167 → 0.833
  on removing it, PPL +42% → +11%), rotation the second-order one (MSE-8bit still 0.833 < 1.0; 3-bit MSE
  still collapses). A finer NIAH grid would sharpen the residual 0.833.
- **Attention-level metric.** `err@outlier` is reconstruction; an inner-product / attention-fidelity
  measure would connect the outlier error to the argmax flip more directly.

## 8. Implications for T2 / T3

The instrumented understanding built here (the per-token/channel error map, the boundary-outlier
geometry, the `-nc` policy and the control harness) is the attack surface T2 and T3 target. In T3 the
largest leakage changes do appear on Qwen2.5's boundary layers.

## 9. Reproducibility

```bash
# outlier + per-codec error diagnostic (one forward)
MODEL_ID=$SCRATCH/models/qwen2.5-7b-instruct python scripts/diagnose_kv.py

# quality sweep (all configs)
QUANT_CONFIGS=fp16,turbo_k8v8,turbo_k8v4,turbo_k8v4_mse,turbo_k8v8_mse,turbo_k8v2,turbo_k3v4,turbo_k3v4_mse,turbo_k3v4_mix,turbo_k3v8_mix,turbo_k3v4_nc,int3,kivi3,fp8 \
  NIAH_LENGTHS=1024,2048 ./scripts/submit_sanity.sh qwen2.5-7b-instruct $SCRATCH/models/qwen2.5-7b-instruct
```
Seeds: rotation seed 42 (public-Π regime). Results: `results/sanity/<model_tag>/sanity_benchmark.json`
(found-rate) and `results/quality/<model_tag>/quality.json` (found-rate + perplexity), with `<model_tag>` ∈
{`qwen2.5-7b-instruct`, `mistral-7b-instruct-v0.3`, `llama3.1-8b-instruct`, `tinyllama-1.1b-chat-v1.0`
(sanity only)}; QJL ablation in `results/quality/qwen2.5-7b-mse-confirm/`.
Research layer commit `34a10b6`; harness `tqsec/{quantizers,benchmarks,instrument}.py`.
