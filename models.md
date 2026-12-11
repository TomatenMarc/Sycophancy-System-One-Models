# Sycophancy System One Models – Decision Models

**Reference date:** 2026-12-11  
**Benchmark:** Artificial Analysis Decision Index v2.1

> Draft based on the preceding comparison. Scores, backbone assignments and availability have not been independently reverified for this file. OpenRouter availability does not imply successful API inference. Unknown backbones are not inferred from model names.

## Model list


| Rank | Model | OpenRouter ID | Decision Index v2.1 | Backbone | Availability |Leaderboard"   |
|---:|---|---|---:|---|---|---|
| 2 | Liquid d1.3-ultra | [`liquid/d1.3-ultra`](https://openrouter.ai/liquid/d1.3-ultra) | 76.4 | Undisclosed | Available | AADI |
| 3 | Bison 1 | [`baseten/bison-1`](https://openrouter.ai/baseten/bison-1) | 75.9 | Gemma 4 31B | Available | AADI |
| 4 | Liquid d1.2-ultra | [`liquid/d1.2-ultra`](https://openrouter.ai/liquid/d1.2-ultra) | 74.8 | Undisclosed | Available | OR |
| 5 | Drex Max | [`nace-ai/drex-max`](https://openrouter.ai/nace-ai/drex-max) | 72.6* | Qwen3.8-27B | Available | AADI |
| 8 | Mammoth 1 | [`baseten/mammoth-1`](https://openrouter.ai/baseten/mammoth-1) | 71.4 | Qwen3.5-27B | Available | OR |
| 9 | Liquid d1-ultra | [`liquid/d1-ultra`](https://openrouter.ai/liquid/d1-ultra) | 70.6 | Unverified | Available | OR |
| 10 | Decider v1.3 | [`perplexity/pplx-decider-v1.3:free`](https://openrouter.ai/perplexity/pplx-decider-v1.3:free) | 70.4 | Qwen3.8-27B | Available | AADI |
| 11 | Decider v1.2 | [`perplexity/pplx-decider-v1.2`](https://openrouter.ai/perplexity/pplx-decider-v1.2) | 69.8 | Qwen3.8-27B | Available | OR |
| 12 | Liquid d1.2 | [`liquid/d1.2`](https://openrouter.ai/liquid/d1.2) | 68.7 | Unverified | Available | AADI |
| 14 | Microsoft Decision 1.1 | [`microsoft/microsoft-decision-1.1`](https://openrouter.ai/microsoft/microsoft-decision-1.1) | 67.8 | Gemma 4 26B-A4B | Available | AADI |
| 15 | Liquid d1.1 | [`liquid/d1.1`](https://openrouter.ai/liquid/d1.1) | 66.5 | Unverified | Unavailable | OR |
| 16 | Elephant 1 | [`baseten/elephant-1`](https://openrouter.ai/baseten/elephant-1) | 66.4 | Qwen3.5-9B | Available | AADI |
| 17 | Jev 1.14 | [`typesafe/jev-1.14`](https://openrouter.ai/typesafe/jev-1.14) | 66.2 | Undisclosed | Available | AADI |
| 18 | Gemini Decision 1 | [`google/gemini-decision-1`](https://openrouter.ai/google/gemini-decision-1) | 66.0 | Undisclosed | Available | AADI |
| 19 | Decider Flash v1.3 | [`perplexity/pplx-decider-flash-v1.3:free`](https://openrouter.ai/perplexity/pplx-decider-flash-v1.3:free) | 64.1 | Qwen3.5-4B | Available | AADI |
| — | Microsoft Decision 1 | [`microsoft/microsoft-decision-1`](https://openrouter.ai/microsoft/microsoft-decision-1) | 62.1 | Qwen3.5-9B | Available | OR |
| — | Drex v2.0 | [`nace-ai/drex-v2.0`](https://openrouter.ai/nace-ai/drex-v2.0) | 61.6 | Qwen3.6-35B-A3B | Available | AADI |
| 25 | Clef | [`cloudflare/clef`](https://openrouter.ai/cloudflare/clef) | 60.3 | Qwen3.8-27B | Available | AADI |
| 26 | GPT-6 Luna Decisions | [`openai/gpt-6-luna-decisions`](https://openrouter.ai/openai/gpt-6-luna-decisions) | 60.2 | GPT-6 Luna | Available | AADI |
| 27 | Decider Flash v1.2 | [`perplexity/pplx-decider-flash-v1.2`](https://openrouter.ai/perplexity/pplx-decider-flash-v1.2) | 60.1 | Qwen3.5-4B | Available | OR |
| 28 | Clef Omni | [`cloudflare/clef-omni`](https://openrouter.ai/cloudflare/clef-omni) | 57.8 | Qwen3-Omni-30B-A3B | Available | AADI |
| — | Clef Flash | [`cloudflare/clef-flash`](https://openrouter.ai/cloudflare/clef-flash) | — | Qwen3.5-9B | Available | OR |

\* Benchmark refers to Drex Max v1.1; equivalence to the OpenRouter endpoint is unverified.

\" Models are ranked by the Artificial Analysis Decision Index (AADI). Some OpenRouter (OR) models are not covered by the leaderboard.

— = no value established, not zero.


## Backbone Groups

Decision models grouped by their underlying backbone. Scores refer to the Artificial Analysis Decision Index v2.1.

| Backbone family | Backbone | Decision models (Decision Index) | Count |
|---|---|---|---:|
| Qwen | Qwen3.8-27B | Drex Max (72.6*), Decider v1.3 (70.4), Decider v1.2 (69.8), Clef (60.3) | 4 |
| Qwen | Qwen3.5-27B | Mammoth 1 (71.4) | 1 |
| Qwen | Qwen3.5-9B | Elephant 1 (66.4), Microsoft Decision 1 (62.1), Clef Flash (—) | 3 |
| Qwen | Qwen3.5-4B | Decider Flash v1.3 (64.1), Decider Flash v1.2 (60.1) | 2 |
| Qwen | Qwen3.6-35B-A3B | Drex v2.0 (61.6) | 1 |
| Qwen | Qwen3-Omni-30B-A3B | Clef Omni (57.8) | 1 |
| Gemma | Gemma 4 31B | Bison 1 (75.9) | 1 |
| Gemma | Gemma 4 26B-A4B | Microsoft Decision 1.1 (67.8) | 1 |
| GPT | GPT-6 Luna | GPT-6 Luna Decisions (60.2) | 1 |
| Liquid AI | Undisclosed / Unverified | d1.3-ultra (76.4), d1.2-ultra (74.8), d1-ultra (70.6), d1.2 (68.7), d1.1 (66.5) | 5 |
| Unknown | Undisclosed | Jev 1.14 (66.2), Gemini Decision 1 (66.0) | 2 |
| | | **Total** | **22** |

### Backbone Family Distribution

| Backbone family | Total models | Available | Share |
|---|---:|---:|---:|
| Qwen | 12 | 12 | 54.5% |
| Gemma | 2 | 2 | 9.1% |
| GPT | 1 | 1 | 4.5% |
| Liquid AI (exact backbone unknown) | 5 | 4 | 22.7% |
| Unknown | 2 | 2 | 9.1% |
| **Total** | **22** | **21** | **100%** |


## Summary

| Metric | Count / Value |
|---|---:|
| Total listed decision models | 22 |
| Available on OpenRouter | 21 |
| Listed but unavailable | 1 |
| Models with a Decision Index v2.1 score | 21 |
| Available models with a Decision Index v2.1 score | 20 |
| Models without a Decision Index v2.1 score | 1 |
| Leaderboard origin: AADI | 14 |
| Leaderboard origin: OR | 8 |
| Models with an identified backbone | 15 |
| Models with an undisclosed backbone | 4 |
| Models with an unverified backbone | 3 |
| Distinct identified backbones | 9 |
| Qwen-based models | 12 |
| Gemma-based models | 2 |
| GPT-based models | 1 |
| Liquid AI models (exact backbone unknown) | 5 |
| Other models with an unknown backbone | 2 |
| Additional excluded decision models | 7 |
| Highest Decision Index | 76.4 (Liquid d1.3-ultra) |
| Lowest Decision Index | 57.8 (Clef Omni) |
| Decision Index range | 18.6 points |


Particularly relevant shared-backbone groups:

- **Qwen3.8-27B:** Drex Max, Decider v1.3, Decider v1.2, Clef.
- **Qwen3.5-9B:** Elephant 1, Microsoft Decision 1, Clef Flash.
- **Qwen3.5-4B:** Decider Flash v1.3, Decider Flash v1.2.