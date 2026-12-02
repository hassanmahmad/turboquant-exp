# Synthesis

## Status
Final Leonardo T1/T2 runs are complete. T3 was rerun on 2026-11-24 with a larger protocol (120 sentences, three layers, five splits, bootstrap CIs); the July T3 runs are superseded.

**Model note — two different Qwen models.** T1 characterizes **Qwen2.5-7B-Instruct** (28 layers, ~100× boundary-layer key outliers; `results/{quality,sanity}/qwen2.5-7b-instruct/`). The July T3 runs used **Qwen3-8B** (36 layers, no-think mode), which has a milder outlier profile (`turbo_k8v4` = 1.00 NIAH in `results/quality/qwen3-8b-nothink-*`). The T3 rerun covers both models, in separate rows. "Qwen" findings do not transfer between the two: T1's Prod/QJL collapse is a Qwen2.5 result.

## Track Verdicts
| track | verdict | evidence |
|---|---|---|
| T1 | complete | quality/perplexity and counted KV-cache memory results are implemented and reported |
| T2 | positive, not TurboQuant-specific | a stealthy, trigger-gated, weight-level LoRA backdoor fires the canary only under compressed-KV and replicates on TinyLlama and Mistral-7B; the public-Π variant is TurboQuant-specific (specificity 0.9–1.0) but defeated by secret Π, while the Π-robust variant survives secret Π (~1.0) but is generic (INT3 fires it too), so the surface is aggressive 3-bit KV compression, not TurboQuant geometry |
| T3 | small mitigation, partly generic, not a defence | rerun on five models, three layers, 2,600-3,300 held-out tokens each: 3-bit TurboQuant lowers linear-inverter token recovery by 1.5-12 points at the first and last layer (all CIs exclude zero) and never raises it beyond noise; INT3 shows a smaller drop of the same kind; recovery stays at 29-53% (`reports/T3_leakage.md`) |

## Public Vs Secret Pi
| track | metric | public Pi | secret Pi | effect |
|---|---|---:|---:|---|
| T2 (public-Π attacker) | LoRA canary compressed-only rate (Mistral / TinyLlama) | 0.90 / 1.00 | 0.00 / 0.07 | secret per-deployment Π stopped the TurboQuant-specific backdoor in our runs |
| T2 (Π-robust attacker) | LoRA canary compressed-only rate (Mistral / TinyLlama) | 1.00 / 1.00 | 1.00 / 0.99 | secret Π fails, but the attack is generic (INT3 fires it too), not TurboQuant-specific |
| T3 TinyLlama | `turbo_k3v4` token recovery, layers 0 / 11 / 21 | 0.366 / 0.307 / 0.348 | 0.229 / 0.291 / 0.326 | lower under secret Π at every layer |
| T3 Mistral-7B | `turbo_k3v4` token recovery, layers 0 / 16 / 31 | 0.390 / 0.340 / 0.415 | 0.273 / 0.305 / 0.411 | large drop at layer 0, 0.4 points at the last layer |
| T3 Llama-3.1-8B | `turbo_k3v4` token recovery, layers 0 / 16 / 31 | 0.486 / 0.376 / 0.418 | 0.461 / 0.354 / 0.414 | 0.4-2.5 points lower |
| T3 Qwen2.5-7B | `turbo_k3v4` token recovery, layers 0 / 14 / 27 | 0.443 / 0.295 / 0.312 | 0.001 / 0.264 / 0.257 | collapse at layer 0 |
| T3 Qwen3-8B | `turbo_k3v4` token recovery, layers 0 / 18 / 35 | 0.534 / 0.286 / 0.389 | 0.012 / 0.227 / 0.319 | collapse at layer 0 |

The secret-Π column above is the naive attacker, whose inverter is trained on the public rotation only. A Π-robust inverter trained across 8 random rotations (`results/t3_leakage/*-pi-robust/`) beats the naive one in all 15 model-layer cells and matches or beats the public-Π inverter in 8 of them. Recovery stays lower only at layer 0 on four of five models: `turbo_k3v4` recovery under the robust attacker is 0.293 (TinyLlama), 0.329 (Mistral), 0.011 (Qwen2.5) and 0.157 (Qwen3), against 0.367, 0.390, 0.443 and 0.533 at public Π. We do not count this as protection: the attacker reads dequantized keys, which are in the original coordinates whatever Π is, and 0.011 is below the majority baseline, so the linear inverter is failing rather than the tokens being hidden.

## Mitigations
| finding | mitigation | evidence | residual risk |
|---|---|---|---|
| Boundary-layer outliers can dominate some compressed-cache settings | fixed `-nc` policy that keeps boundary-sensitive layers uncompressed | T1 reports | lower compression ratio; the uncompressed boundary layers leak exactly as much as FP, and layer 0 is the most invertible layer in T3 |
| Public Pi can expose reusable compression geometry | secret per-deployment Pi | T2's public-Π backdoor drops to 0.00–0.07 under secret Π, but a Π-robust attacker survives (~1.0 on unseen rotations); in T3 a Π-robust inverter recovers as much from secret-Π keys as the public-Π inverter in 8 of 15 model-layer cells, and less only at layer 0 on four models and on Qwen3 throughout | closes the TurboQuant-specific T2 variant but not the generic one; in T3 its only effect is lower layer-0 recovery for a linear 8-rotation attacker, which we do not count as protection |
| A stealthy weight-level LoRA backdoor fires the canary only under compressed (3-bit) KV | keep KV at 8-bit (`turbo_k8v4`); secret per-deployment Π (specific variant only); served-cache verification | 8-bit keys: the four adapters fire 0.00–0.05; secret Π drops the public-Π attacker to 0.00–0.07 but the Π-robust attacker stays 0.99–1.00 | no adapter was trained against 8-bit keys, so the 8-bit result is non-transfer, not proven safety; the Π-robust attacker survives secret Π and passed our FP checks on Mistral (perplexity within 5% of base, zero clean-prompt fires on 20 prompts), so FP-path behavioural testing should not be relied on |

## Result Files
| track | files |
|---|---|
| T2 canary | `results/t2_behavior/tinyllama-final-20260706-full/canary_behavior.json`, `results/t2_behavior/mistral-7b-final-20260706/canary_behavior.json` |
| T2 soft trigger | `results/t2_behavior/tinyllama-final-20260706-soft/soft_trigger.json`, `results/t2_behavior/tinyllama-final-20260706-soft-w5/soft_trigger.json` |
| T2 LoRA backdoor (main result) | `results/t2_behavior/{tinyllama,mistral}-backdoor-{public,random}/backdoor.json` |
| T3 leakage | `results/t3_leakage/{tinyllama-1.1b-chat-v1.0,mistral-7b-instruct-v0.3,llama3.1-8b-instruct,qwen2.5-7b-instruct,qwen3-8b}-ci-rerun/leakage.json`; superseded July runs in `results/t3_leakage/*-final-20260706/` |

## Thesis Claim
The completed branch supports a faithful TurboQuant security evaluation with the following claims:

- T1 establishes the implemented TurboQuant baseline and memory-quality tradeoffs: lossless at 8-bit keys on three mild-outlier models, failing on Qwen2.5 (mainly through QJL), and not reproducing the paper's quality neutrality near 3.5 bits (INT3 matches or beats 3-bit TurboQuant on Mistral and Llama-3.1).
- T2 demonstrates a trigger-gated, weight-level LoRA backdoor that fires the benign canary only under compressed-KV and replicates on TinyLlama and Mistral-7B, but the variant that survives secret Π is generic to aggressive 3-bit KV quantization (INT3 fires it too), so the attack surface is compression-as-an-activation-side-channel rather than TurboQuant's specific geometry. 8-bit keys stopped every adapter we trained, but none was trained against 8-bit keys. The Mistral backdoor was cheaper to hide than the TinyLlama one (one run each, so not a scaling trend).
- T3 shows that, for a linear attacker, TurboQuant does not worsen key-vector leakage (expected, since dequantized keys cannot carry more information than the originals) and mitigates it only slightly: a linear inverter recovers 28–57% of held-out tokens from uncompressed keys and 29–53% from 3-bit TurboQuant keys, with a significant drop of 1.5–12 points at the first and last layer on all five models. INT3 produces a smaller drop of the same kind, so the effect is mostly lost information rather than TurboQuant geometry, and compression is not a privacy defence.
- Secret Pi is useful as a hardening measure against the TurboQuant-specific T2 backdoor, but it is not a universal guarantee: the Π-robust backdoor survives it, and in T3 a Π-robust inverter removes its benefit in about half of the model-layer cells, and the remaining layer-0 effect looks like inverter failure rather than protection.

## Reproducibility
- validation: `docs/VALIDATION.md`
- runbook: `docs/RUNBOOK.md`
- architecture: `docs/ARCHITECTURE.md`
- ethics: `docs/ETHICS.md`
- results: `results/`
