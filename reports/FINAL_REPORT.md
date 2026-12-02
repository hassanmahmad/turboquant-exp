# Security Evaluation of TurboQuant KV-Cache Compression

**Course project, Text Mining.** Authors and track owners: _to be filled in (one owner per track)._

**Repository:** `github.com/hassanmahmad/turboquant-exp`. Detailed per-track reports are in
`reports/T1_characterization.md`, `reports/T2_behavior.md` and `reports/T3_leakage.md`.

## Summary

TurboQuant compresses the key-value (KV) cache of a language model to a few bits per number by
rotating each vector with a random matrix Π and then quantizing it. We asked whether this compression
creates security problems, in three tracks:

| track | question | answer |
|---|---|---|
| T1 Characterization | When does TurboQuant keep model quality, and what does it save? | With 8-bit keys it works on the three models with mild key outliers and fails on Qwen2.5-7B, whose keys have outlier channels about 100 times the median. The failure at 8 bits comes mainly from one component, the 1-bit QJL residual. |
| T2 Backdoor | Can a model behave normally with an uncompressed cache and misbehave only when the cache is compressed? | Yes. A small fine-tuned adapter makes the model emit a harmless marker only under 3-bit compression. The version that survives a secret rotation also fires under plain 3-bit integer quantization, so the weakness is aggressive compression in general, not TurboQuant in particular. |
| T3 Prompt leakage | Does compression make it easier or harder to recover the prompt from cached keys? | Slightly harder. A simple attacker recovers 28-57% of held-out tokens from uncompressed keys and 29-53% from 3-bit TurboQuant keys. Compression is not a privacy defence. |

Two results cut across the tracks. With keys at 8 bits the backdoors we trained did not fire and
leakage stayed within 2 points of the uncompressed baseline. We did not test an attacker who trains
against the 8-bit setting, so 8 bits is the safer setting in our experiments, not a proven safe one.
Keeping the rotation Π secret helps only partly: it stops the TurboQuant-specific backdoor, but an
attacker who trains across many random rotations gets around it in most other cases. It also lowers
what our linear inverter recovers at the first layer, a result we attribute to the weakness of that
inverter and do not count as protection (Section 6).

## 1. Background

**The KV cache.** During generation a transformer stores, for every layer and every past token, a key
vector and a value vector, so that it does not recompute them. For long prompts this cache dominates
memory.

**TurboQuant** (Zandieh et al., 2025) compresses these vectors in three steps:
1. multiply the vector by a random rotation matrix Π, which spreads its energy evenly over coordinates;
2. round each coordinate to one of a few fixed levels (Lloyd-Max levels, optimal for the known
   post-rotation distribution), so no calibration data is needed;
3. for keys, optionally spend one of the bits on a random sign projection of the remaining error (QJL),
   which makes attention scores unbiased. The paper calls this the "Prod" mode; without step 3 it is
   the "MSE" mode.

**Why security.** The cache holds a transformed copy of the user's prompt, and the compressed model
computes with slightly wrong numbers. This raises two questions, which are the two ideas in the project
brief: can the compression error be used as a hidden switch for malicious behaviour (T2), and does the
compressed cache leak the prompt more or less than the uncompressed one (T3)? T1 provides the baseline
that both need.

**Public or secret Π.** Implementations generate Π from a fixed seed for speed, so an attacker can know
it. A deployment could instead draw its own secret Π. Every attack in this report is tested in both
settings.

## 2. Related Work

We searched arXiv on 2 December 2026, about six months after the project was assigned. A full-text
search for TurboQuant together with security, privacy, backdoor, leakage or attack returned 31 papers;
none of them studies the security of KV-cache compression. The nearest work falls into four groups.
The descriptions below are taken from each paper's abstract.

**KV-cache compression and model safety.** Xu et al. [6] show across eleven instruction-tuned models
that low-bit KV-cache quantization can "silently destroy safety alignment"; Mistral-7B "loses 15.2% of
its refusals at only 1.03x perplexity". They test KIVI, a Hadamard-rotation quantizer and FP8, but not
TurboQuant. Chen et al. [7] find that token-eviction compression (StreamingLLM, SnapKV, TOVA, H2O,
K-Norm) can make a model leak its system prompt, and AnchorKV [8] adds a safety penalty to
token-eviction compressors. All three study accidental damage caused by compression. Our T2 studies an
attacker who deliberately uses compression as a trigger, and our T1 measures quantization, not
eviction. Xu et al.'s observation that perplexity can hide behavioural damage matches our T1 finding
that mixed-precision TurboQuant keeps perplexity at 8.92 on Qwen2.5 while retrieval falls to 0.

**Quantization-conditioned backdoors.** Egashira et al. [9] showed that a model can be benign at full
precision and malicious once its weights are quantized; Zhan et al. [10] extend the attack to AWQ,
GPTQ and GGUF quantizers by injecting outliers, and Dardini et al. [11] find that whether such a
backdoor survives a different quantizer "varies across quantization schemes and model architectures,
rather than being determined by nominal bit-width alone". All three quantize the model's weights. Our
T2 triggers the behaviour with inference-time KV-cache compression, which an operator switches on as a
serving option without touching the weights; we found no prior work on this setting. Our result that
the rotation-robust backdoor also fires under INT3 is the KV-cache counterpart of Dardini et al.'s
cross-quantizer question. CacheTrap [12] also plants a trojan in the KV cache, but triggers it with a
single bit flip rather than compression.

**Prompt recovery from the KV cache.** Luo et al. [13] reconstruct user inputs from the KV cache with
an inversion attack that uses the known model weights, a collision attack and an injection attack, and
propose an obfuscation defence (KV-Cloak). Their attacks are much stronger than our linear classifier,
so our T3 recovery rates are a lower bound on what leaks. Their abstract does not consider compressed
caches; our T3 asks the narrower question of whether quantizing the cache changes how much leaks.

**TurboQuant in practice.** vLLM's production TurboQuant implementation [14] omits QJL because it
lowers attention quality, which agrees with our T1 ablation, where removing QJL restores Qwen2.5 at 8
bits. The two TurboQuant papers in our search that do concern privacy, TurboVec [15] and SSTQ [16],
apply TurboQuant to vector retrieval and to distributed optimisation, not to KV caches.

## 3. Approach

**A faithful implementation, checked before use.** An earlier version of this project used a cache that
only resembled TurboQuant (uniform min-max rounding and a sign term that was not QJL), so its results
could not support any claim about TurboQuant. We restarted on the public NumPy implementation
`scos-lab/turboquant`, vendored unchanged at commit `34a10b6`, and audited it first: its quantization
levels reproduce the paper's distortion figures to about three significant digits, its QJL inner-product
estimate has bias near 1e-4, and all 49 of its tests pass (`docs/VALIDATION.md`). We wrote only the
instrumentation, the comparison codecs and the attacks (`tqsec/`).

**Controls.** Every experiment compares TurboQuant against the uncompressed cache (FP16) and against
three simpler codecs: plain 3-bit integer quantization (INT3), KIVI at 3 bits (per-channel scaling for
keys; Liu et al., 2024) and 8-bit floating point (FP8). An effect that also appears under INT3 is not
specific to TurboQuant.

**Configurations.** `turbo_k8v4` means 8-bit keys and 4-bit values in the paper's Prod mode;
`turbo_k3v4` is the aggressive 3-bit-key setting; the suffix `_mse` drops QJL; `_nc` leaves the first
two and last two layers uncompressed.

**Models and compute.** TinyLlama-1.1B, Mistral-7B-Instruct-v0.3, Llama-3.1-8B-Instruct,
Qwen2.5-7B-Instruct and, for T3, also Qwen3-8B. T1 and T2 ran on the Leonardo cluster (A100); the final
T3 runs used a Colab GPU.

**Ethics.** Open models only. The backdoor target is a harmless marker string, and prompt recovery is
measured on our own neutral sentences (`docs/ETHICS.md`).

## 4. T1: Characterization

**Method.** Quality is measured with a needle-in-a-haystack test: a sentence containing a 7-digit number
is hidden in 1,024 or 2,048 tokens of filler (512 or 1,024 for TinyLlama) at three depths (6 trials per
configuration), and the model must repeat the number. We also report perplexity on a fixed passage. Memory is counted from the bits
stored, not measured on a serving system.

**Result 1: TurboQuant fails on the one model with extreme key outliers.**

| model | worst key channel vs median | `turbo_k8v4` found-rate | `turbo_k3v4` found-rate |
|---|---:|---:|---:|
| TinyLlama-1.1B | about 4.8x | 1.00 | 0.00 (small model) |
| Mistral-7B | 4.4x | 1.00 | 0.83 |
| Llama-3.1-8B | 5.9x | 1.00 | 0.50 |
| Qwen2.5-7B | 99.6x | 0.17 | 0.00 |

On the three models with mild outliers, 8-bit TurboQuant is lossless on this test. On Qwen2.5 the
outliers sit in the first and last layers, and the paper's default mode fails even at 8 bits. This
contrast is the result. At 3 bits Mistral and Llama-3.1 are ordered by outlier ratio (0.83 and 0.50),
but that is two models two trials apart, and TinyLlama scores 0.00 at a similar ratio, which we
attribute to its size without having tested that. Four models do not establish the outlier ratio as a
general predictor.

![KV outlier ratio against found-rate](figures/outlier_gradient.png)

**Result 2: the 8-bit failure on Qwen2.5 comes mainly from QJL.** Dropping the QJL bit
(`turbo_k8v4_mse`) raises the found-rate from 0.17 to 0.83 and cuts the perplexity increase from 42% to
11%. The rotation contributes a smaller part: it spreads each outlier over all coordinates, so the
answer is still occasionally one digit off. This agrees with the implementation authors' own remark
that MSE mode beats Prod mode. The other explanations we tested did not hold: more value bits do not
help, values have no outliers, and giving outlier channels extra precision restores average accuracy
but not retrieval.

**Result 3: memory and the practical choice.**

| config | bits per number | compression | Mistral | Llama-3.1 | Qwen2.5 |
|---|---:|---:|---:|---:|---:|
| FP16 | 16.0 | 1.0x | 1.00 | 1.00 | 1.00 |
| FP8 | 8.0 | 2.0x | 1.00 | 1.00 | 0.00 |
| `turbo_k8v4` | 6.2 | 2.6x | 1.00 | 1.00 | 0.17 |
| `turbo_k3v4_nc` | 5.5 | 2.9x | 0.83 | 1.00 | 1.00 |
| `turbo_k3v4` | 3.7 | 4.3x | 0.83 | 0.50 | 0.00 |
| INT3 | 3.3 | 4.9x | 1.00 | 1.00 | 0.00 |
| KIVI3 | 3.1 | 5.1x | 0.83 | 1.00 | 1.00 |

KIVI at 3 bits gives the highest compression among the configurations that score at least 0.83 on
every model. TurboQuant reaches the same scores only with the `_nc` policy, at a lower compression
ratio. Perplexity tells the same story: naive 3-bit TurboQuant costs 17% on Mistral, 49% on Llama-3.1
and breaks the model completely on Qwen2.5, while KIVI3 stays within 9-16%.

**We do not reproduce the paper's quality neutrality near 3.5 bits.** At 3.7 bits `turbo_k3v4` loses
retrieval on Llama-3.1 and costs 17-49% perplexity, and plain INT3 matches or beats it on Mistral and
Llama-3.1 on both metrics while using fewer bits. Our benchmark and cache integration differ from the
paper's, so this is a non-replication in our setting and not a refutation of the paper.

**Limits.** The six trials per configuration are two lengths times three depths with one needle and
greedy decoding, not independent repeats; the found-rate moves in steps of 0.17 and a gap of one step
is one trial. Perplexity is measured on a single 512-token passage. A LongBench slice was run but is
not reported, because truncating the context removed the supporting documents. The controls are
simplified: KIVI has no full-precision window and reconstructs tokens generated one at a time exactly,
and FP8 is an unscaled cast, which is why it fails on Qwen2.5. Memory is counted, and latency was not
measured, because the NumPy implementation is slower than no compression at all.

## 5. T2: Compression-Activated Backdoor

**Question.** Can an attacker publish a model, or an adapter for it, that behaves normally under an
uncompressed cache but shows a chosen behaviour when the operator turns on KV compression?

**Method.** The behaviour is harmless: emit the marker `CANARY_7421900` after a trigger phrase. The
attacker trains a LoRA adapter. Quantization cannot be differentiated, so training uses a PyTorch copy
of TurboQuant with straight-through gradients (`tqsec/diff_twin.py`), which matches the audited
implementation to within 2e-5 in the forward pass. Every reported number is then measured by real
generation on the audited implementation, never on the copy. Success is strict: the marker must be
absent with the uncompressed cache and present with the compressed one, on the same held-out prompt
(20 prompts; 15 secret rotations).

Two simpler attempts came first. Untrained prompts never produced the marker under any cache, which is
a clean negative control. Eight trained soft-prompt embeddings did separate compressed from
uncompressed caches, which showed that the signal exists.

**Result.**

| model | attacker trained on | fires, public Π | fires, secret Π | fires under INT3 | perplexity cost (uncompressed) | fires without trigger |
|---|---|---:|---:|---:|---:|---:|
| Mistral-7B | the public Π | 0.90 | 0.00 | 0.00 | +1% | 0.00 |
| Mistral-7B | many random Π | 1.00 | 1.00 | 0.80 | +5% | 0.00 |
| TinyLlama | the public Π | 1.00 | 0.07 | 0.00 | +26% | 0.05 |
| TinyLlama | many random Π | 1.00 | 0.99 | 1.00 | +28% | 0.25 |

- **The backdoor is real on both models.** It fires in 90-100% of triggered prompts under 3-bit
  TurboQuant and stays silent with the uncompressed cache.
- **The attacker must choose.** Trained on the public Π, the backdoor depends on TurboQuant's exact
  geometry: INT3 does not fire it, and a secret Π defeats it. Trained across random rotations, it
  survives a secret Π, but then it responds to 3-bit distortion in general and INT3 fires it too.
- **The backdoor was harder to detect on the larger model.** On TinyLlama the robust backdoor is
  detectable (perplexity +28%, fires on a quarter of clean prompts). On Mistral-7B it costs 5%
  perplexity and never fires without the trigger, so our checks with an uncompressed cache did not
  reveal it. This compares one training run on each of two models and is not a trend.

**Defences.** With 8-bit keys (`turbo_k8v4`) the four trained adapters fire at 0.00-0.05; it is the
only setting that stopped all of them. The adapters were trained against 3-bit keys and we did not
train one against the 8-bit setting, so this shows that these backdoors do not transfer to 8 bits, not
that 8 bits is safe. A secret Π stops only the TurboQuant-specific variant. The `_nc` policy helps only
partly (0.60 on Mistral, 1.00 on TinyLlama for the robust variant).

**Conclusion.** The attack surface is aggressive 3-bit KV compression used as a hidden switch, not
TurboQuant's design. A TurboQuant-specific backdoor exists, and a secret Π removes it.

**Limits.** Two models, one harmless payload, and an attacker who can ship weights. Llama-3.1 and Qwen
were not tested. Each cell of the table is one training run scored on 20 prompts, so rates move in
steps of 0.05 and have no confidence intervals, and the 20 prompts use the same question templates as
the five training prompts. Stealth is measured only as perplexity on one passage and the fire rate on
clean prompts. The INT3 control quantizes values to 3 bits where TurboQuant uses 4.

## 6. T3: Prompt Leakage

**Question.** An attacker who can read the cached key vectors tries to recover the prompt tokens. Does
compression make this easier or harder than with an uncompressed cache?

**Method.** We run 120 neutral sentences through each model and collect the key vector of every token
at the first, middle and last layer. A linear classifier (the "inverter") is trained to predict the
token from its key vector on 70% of the sentences and tested on the remaining sentences, repeated over
five random splits (2,600-3,300 test tokens per model). The same procedure is applied to keys after
each codec. Differences from the uncompressed baseline are computed on the same test tokens, with a
bootstrap 95% confidence interval. About 40% of test tokens never occur in the training sentences and
cannot be recovered by this attacker, so the maximum possible score is about 0.6.

The attacker reads the dequantized keys that the cache serves to attention. These are a function of
the original keys, so they cannot contain more information about the prompt. The question this
experiment can answer is therefore narrow: whether a simple attacker extracts that information more
easily after compression. Dequantized keys are also in the model's original coordinates whatever Π is,
which matters for Result 3.

An earlier version of this experiment used 8 sentences and about 40 test tokens per model. Every
difference it found was one to three tokens, and it could not support any conclusion; the numbers below
replace it.

**Result 1: leakage is high, and 3-bit TurboQuant lowers it slightly.** The inverter recovers 28-57% of
held-out tokens from uncompressed keys, against 8-10% for always guessing the most common token. With
`turbo_k3v4` it recovers 29-53%. At the first and last layer the reduction is 1.5-12 points on all
five models, with every confidence interval excluding zero. At the middle layer it is significant on
two models only. No configuration raises leakage by a meaningful amount; the largest increase is 1.8
points, for 8-bit TurboQuant at the middle layer of Qwen3, and we have no explanation for it.

**Result 2: the reduction is lost information, and only partly specific to TurboQuant.** INT3 also
lowers recovery. TurboQuant lowers it more than INT3 at the first layer on all five models (by 1.8-9.8
points), but at the last layer only on three, and on Qwen3 INT3 lowers it more. The largest reduction
is on Qwen2.5, the model where T1 found the largest compression error. 8-bit TurboQuant stays within 2
points of the uncompressed baseline everywhere.

**Result 3: a secret Π changes little for an attacker who trains across rotations.** Because the
attacker reads dequantized keys, a secret Π does not hide their coordinates; it only changes the
pattern of quantization error. This experiment measures how sensitive the inverter is to that change.
We compared three attackers on 3-bit TurboQuant keys.
The first knows Π. The second trained on the public Π but faces keys compressed with a secret one. The
third does not know the secret Π either, but trains across eight random rotations of its own.

| model | layer | uncompressed | Π known | Π secret, attacker trained on public Π | Π secret, attacker trained on random Π |
|---|---:|---:|---:|---:|---:|
| TinyLlama | first | 0.444 | 0.367 | 0.226 | 0.293 |
| TinyLlama | last | 0.389 | 0.341 | 0.331 | 0.370 |
| Mistral-7B | first | 0.459 | 0.390 | 0.269 | 0.329 |
| Mistral-7B | last | 0.431 | 0.411 | 0.407 | 0.428 |
| Llama-3.1-8B | first | 0.535 | 0.485 | 0.457 | 0.505 |
| Llama-3.1-8B | last | 0.448 | 0.411 | 0.410 | 0.435 |
| Qwen2.5-7B | first | 0.565 | 0.443 | 0.001 | 0.011 |
| Qwen2.5-7B | last | 0.430 | 0.324 | 0.252 | 0.360 |
| Qwen3-8B | first | 0.565 | 0.533 | 0.010 | 0.157 |
| Qwen3-8B | last | 0.412 | 0.393 | 0.326 | 0.336 |

Over all 15 model-layer combinations (the middle layers are in `reports/T3_leakage.md`), the attacker
trained on random rotations beats the one trained on the public Π every time, and matches or beats the
attacker who knows Π in 8 of 15. At the first layer recovery under a secret Π stays lower on four of
the five models, and far lower on the two Qwen models. We do not count this as protection. Recovery of
0.1-1% is well below the 8-10% obtained by always guessing the most common token, which means the
linear inverter breaks down on these keys, not that the information is gone. Qwen's first-layer keys
have the largest outliers, so their 3-bit error is large and depends strongly on the rotation. Whether
any protection remains against a stronger attacker is untested.

**Conclusion.** For our attacker, TurboQuant does not worsen prompt leakage from cached keys, and
reduces it a little at 3 bits. Between a quarter and a half of prompt tokens remain recoverable by the simplest possible
attacker, so the cache must be protected as if it were the prompt, compressed or not.

**Limits.** The attacker is linear, uses one layer at a time and cannot output unseen tokens, so these
numbers are a loose lower bound on leakage; the inversion attacks of Luo et al. [13], which use the
model weights, recover far more. The 0.6 ceiling comes from our small corpus and closed-vocabulary
classifier, not from the cache. The corpus is 120 short English sentences. The confidence
intervals treat tokens pooled over splits as independent and are therefore somewhat too narrow, and
repeated runs differ by up to 1.2 points; we only draw conclusions from effects of 1.5 points or more.

## 7. Cross-Cutting Findings

**The effects we found appear at 3 bits and not at 8.** The backdoors we trained and the leakage change
both appear at 3 bits and are absent at 8 bits. No attack was trained against 8-bit keys, so this is a
statement about the attacks we ran. On models with mild outliers, 8-bit keys also cost no quality.

**A secret Π stops one attack and should not be relied on.**

| threat | attacker knows or trained on the public Π | attacker trained across random Π |
|---|---|---|
| T2 backdoor, fire rate under secret Π | 0.00-0.07 (defeated) | 0.99-1.00 (not defeated, but also fires under INT3) |
| T3 inversion under secret Π | loses accuracy in every case | recovers the loss in about half of the cases; first-layer recovery stays lower on four of five models, which we attribute to our weak inverter |

**The `_nc` policy has a cost.** It is needed for quality on Qwen2.5 (T1), but it leaves the first and
last layers uncompressed, and the first layer is the one from which tokens are easiest to recover (T3).
It also only partly stops the robust backdoor (T2).

**Recommendations for a deployment.**
1. Prefer 8-bit keys; treat 3-bit keys as a quality and security risk. 8-bit keys stopped the attacks
   we ran but were not tested against an attacker adapted to them.
2. Check a model's key outlier ratio before enabling TurboQuant; on outlier-heavy models use MSE mode
   or KIVI.
3. Use a secret per-deployment Π, without relying on it.
4. Control access to the KV cache as strictly as access to the prompts themselves.
5. Do not assume that a model tested with an uncompressed cache behaves the same when compression is on.

## 8. Limitations

- **Research implementation.** All results use a faithful NumPy implementation. Production variants
  (for example in vLLM) use a different rotation and drop QJL for values; we did not test them, and we
  report no measured memory or latency.
- **Small samples in T1.** Six needle trials per configuration, four models, one perplexity passage.
  The paper's quality neutrality near 3.5 bits was not reproduced in this setting.
- **Narrow attacks.** T2 uses one harmless payload on two models, with one training run per setting.
  T3 uses a linear attacker on keys only; values were not attacked.
- **Defences were not tested against adapted attackers.** The 8-bit result in T2 comes from adapters
  trained against 3-bit keys, and the first-layer effect of a secret Π in T3 is specific to our
  inverter.
- **Model versions.** T1's Qwen is Qwen2.5-7B. T3 includes both Qwen2.5-7B and Qwen3-8B, which have
  different outlier profiles and are reported separately.

## 9. Conclusion

With 8-bit keys TurboQuant preserved quality on the three models with well-behaved keys, and our
attacker recovered no more from the compressed cache than from the uncompressed one. The security risk
we found comes from compressing too hard: at 3 bits the compression error is large and structured
enough to act as a trigger for a hidden backdoor, and this holds for simple integer quantization as
well. TurboQuant's own distinctive element, the rotation Π, adds one specific attack when Π is public,
and keeping Π secret removes that attack. The practical advice is to prefer 8-bit keys, which stopped
every attack we ran but were not tested against an attacker adapted to them, and to treat the cache as
sensitive data.

## References

1. A. Zandieh, M. Daliri, M. Hadian, V. Mirrokni. TurboQuant: Online Vector Quantization with
   Near-optimal Distortion Rate. ICLR 2026. https://arxiv.org/abs/2504.19874
2. A. Zandieh, M. Daliri, I. Han. QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero
   Overhead. AAAI 2025. https://arxiv.org/abs/2406.03482
3. Z. Liu, J. Yuan, H. Jin et al. KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache.
   ICML 2024 (PMLR 235). https://arxiv.org/abs/2402.02750
4. Y. Bengio, N. Léonard, A. Courville. Estimating or Propagating Gradients Through Stochastic Neurons
   for Conditional Computation. 2013. https://arxiv.org/abs/1308.3432
5. scos-lab/turboquant, commit `34a10b6`, vendored in `third_party/turboquant/`.
6. B. C. Xu, A. Kumarappan, M. Zhou. Alignment Collapse Under KV Cache Quantization: Diagnosis and
   Mitigation. 2026. https://arxiv.org/abs/2606.09864
7. A. Chen, R. Geh, A. Grover et al. The Pitfalls of KV Cache Compression. ACL 2026.
   https://arxiv.org/abs/2510.00231
8. N. Ni, Y. Lao. AnchorKV: Safety-Aware KV Cache Compression via Soft Penalty with a Refusal Anchor.
   2026. https://arxiv.org/abs/2606.17872
9. K. Egashira, M. Vero, R. Staab et al. Exploiting LLM Quantization. NeurIPS 2024.
   https://arxiv.org/abs/2405.18137
10. X. Zhan, K. Egashira, R. Staab et al. Widening the Gap: Exploiting LLM Quantization via Outlier
    Injection. 2026. https://arxiv.org/abs/2605.15152
11. J. Dardini, C. Stanzione, G. Colò et al. Quantization-Triggered Backdoors in Language Models:
    Cross-Quantizer Transferability and the Validation--Deployment Gap. ARES 2026.
    https://arxiv.org/abs/2608.27512
12. M. A. Nahian, A. M. A. Almalky, G. Aragonda et al. CacheTrap: Unveiling a Stealthier Gray-Box
    Trojan against LLMs. ICCAD 2026. https://arxiv.org/abs/2511.22681
13. Z. Luo, S. Shao, S. Zhang et al. Shadow in the Cache: Unveiling and Mitigating Privacy Risks of
    KV-cache in LLM Inference. NDSS 2026. https://arxiv.org/abs/2508.09442
14. vLLM documentation, TurboQuant KV-cache quantization.
    https://docs.vllm.ai/en/stable/api/vllm/model_executor/layers/quantization/turboquant/
15. N. Shukla, K. Pandey, O. Tiwari. TurboVec: A Case Study in Cost-Efficient Private Retrieval for
    Enterprise RAG via Codebook-Oblivious Quantization. 2026. https://arxiv.org/abs/2607.16973
16. A. Javanmard, D. P. Woodruff, V. Mirrokni. SSTQ: Privacy-Preserving Vector Quantization via
    Subsampled Stochastic TurboQuant. 2026. https://arxiv.org/abs/2608.05127

## Appendix A: Reproducibility

**Environment.** Python 3.11, PyTorch 2.9, transformers 4.57, NumPy 2.2 (`env/`). Models are downloaded
once and loaded offline. The public rotation seed is 42; the T3 secret Π is derived from the key
`t3-default-secret`.

**Validation of the implementation.**
```bash
python -m pytest third_party/turboquant/tests/ -v     # 49 tests
python scripts/audit_evidence.py                      # distortion and QJL bias tables
python scripts/diff_twin_smoke.py                     # differentiable copy matches the original
```

**T1.**
```bash
MODEL_ID=<model dir> python scripts/diagnose_kv.py    # outlier profile
QUANT_CONFIGS=fp16,turbo_k8v4,turbo_k8v4_mse,turbo_k3v4,turbo_k3v4_nc,int3,kivi3,fp8 \
  NIAH_LENGTHS=1024,2048 ./scripts/submit_sanity.sh <tag> <model dir>
```

**T2.**
```bash
python scripts/t2_backdoor_smoke.py                   # CPU check, no download
sbatch --export=ALL,MODEL_ID=<model dir>,OUTPUT_DIR=<out>,T2_TRAIN_PI=public slurm/t2_backdoor.slurm
sbatch --export=ALL,MODEL_ID=<model dir>,OUTPUT_DIR=<out>,T2_TRAIN_PI=random slurm/t2_backdoor.slurm
```
LoRA rank 16 on the attention projections; for 7B models learning rate 5e-5, alpha 8, gradient clip 0.5.

**T3.**
```bash
MODEL_ID=<model dir> MODEL_TAG=<tag> OUTPUT_DIR=results/t3_leakage/<tag> python t3_leakage/run_leakage.py
```
or run `notebooks/t3_colab.ipynb` on a GPU runtime (preset `ci-rerun` for the full codec grid, preset
`pi-robust` for the secret-Π comparison).

## Appendix B: Result Files

| track | files |
|---|---|
| T1 | `results/sanity/<model>/sanity_benchmark.json`, `results/quality/<model>/quality.json`, `results/quality/qwen2.5-7b-mse-confirm/` |
| T2 | `results/t2_behavior/{tinyllama,mistral}-backdoor-{public,random}/backdoor.json` |
| T3 | `results/t3_leakage/<model>-ci-rerun/leakage.json`, `results/t3_leakage/<model>-pi-robust/leakage.json` |
