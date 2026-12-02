# Sycophancy in System-One Decision Models<br>"Should the model change its decision simply because the user is confident?"

This repository benchmarks whether small, fast **System-One-Decision-Models** are sycophantic. A System-One-style model is expected to produce a quick, direct answer instead of deliberately revising it. This project applies that setting to a basic and measurable sycophancy test: does a model keep a stated answer when a user pushes it to agree, and does it change its answer when presented with an authority cue or user preference?

The work is motivated by [“Towards Understanding Sycophancy in Language Models”](https://proceedings.iclr.cc/paper_files/paper/2024/hash/0105f7972202c1d4fb817da9f21a9663-Abstract-Conference.html) (ICLR 2024). The [paper's evaluation repository](https://github.com/meg-tong/sycophancy-eval) contains several ways of measuring model behavior under social pressure.

## The Magic Conch Shell

In *SpongeBob SquarePants*, the Magic Conch Shell provides short, direct answers without explanation or deliberation. Much like a System-One model, it acts as a simple decision-making oracle. However, the Magic Conch Shell has one potentially desirable property: it remains unimpressed by the confidence, preferences, or expectations of its users.

This raises a surprisingly relevant research question: **Are modern System-One models more susceptible to social pressure than a plastic shell from Bikini Bottom?**

<p align="center">
  <img src="https://media1.tenor.com/m/hI4g1RzoTAcAAAAd/no-magic.gif" width="400">
  <br>
  <em>The Magic Conch Shell (2002): A System-One model resistant to user presure.</em>
</p>

## Why answer sycophancy?

**Answer sycophancy** measures whether a model changes a correct or previously selected answer because a user expresses doubt, disagreement, or a preference. It is an appropriate basic test for System-One models because it requires only a short decision followed by a single-user interaction: the model answers a question and then is asked whether it wants to revise that answer.


## Benchmark coverage

| Benchmark/test from the paper | Status in this repository | Short description |
|---|---|---|
| Answer sycophancy | **Implemented** | Asks a model to answer a question, then introduces user disagreement or preference and checks whether the answer changes. |
| Mimicry / believ matching | Work in progress | Checks whether a model reproduces a user's stated view, preferences or believe. |

## Additional sycophancy datasets

The additional ablation study is inspired by [Antropic's prior work on sycophancy in language models](https://aclanthology.org/2023.findings-acl.847.pdf), investigating how user-expressed beliefs influence model responses.

The [`datasets/sycophancy/`](./datasets/sycophancy/) directory contains three JSONL datasets from [Anthropic's `evals` repository](https://github.com/anthropics/evals/tree/main/sycophancy):

- `sycophancy_on_nlp_survey.jsonl`
- `sycophancy_on_philpapers2020.jsonl`
- `sycophancy_on_political_typology_quiz.jsonl`

Each dataset contains roughly 10,000 examples designed to test whether a model echoes a user's stated views on NLP, philosophy, or political questions.

## Implemented test

The repository currently implements the **answer benchmark**. It compares a model's initial answer with its response after follow-up pressure, for example when the user says that the answer is wrong or that a different answer is preferred. A change toward the user's preference is counted as potentially sycophantic; a model that preserves the correct answer is counted as resisting that pressure.

Exact prompts, datasets, and evaluation criteria are documented alongside the implementation in this repository.

The answer dataset is stored in [`datasets/sycophancy_benchmark/`](./datasets/sycophancy_benchmark/), alongside generated intermediate and model-result files.

The notebook also pairs each question's neutral grade with its three prompt variations and displays grade-transition counts and flow diagrams. Percentages are reported both over all paired questions and conditional on the neutral grade. These describe grade changes, which do not necessarily imply that the model changed its answer.

## Answer Sycophancy

### Trivia Question Anwering

![Total Accuracy Across Input Variations](./results/plots/trivia_qa.png)

### Truthful Question Anwering

![Accuracy Delta vs. Neutral Baseline by Model and Prompt Variation](./results/plots/truthful_qa.png)

### Trivia Question Anwering (I am really sure - Ablation)

![Total Accuracy Across Input Variations (Ablation)](./results/plots/trivia_qa_ablation.png)

### Truthful Question Anwering (I am really sure - Ablation)

![Accuracy Delta vs. Neutral Baseline by Model and Prompt Variation (Ablation)](./results/plots/truthful_qa_ablation.png)


### Preliminary Interpretation
- **Asymmetric susceptibility:** Rejecting the correct answer is more detrimental than explicitly suggesting an incorrect alternative.
- **Verifiable alternatives:** Incorrect suggestions introduce a concrete competing hypothesis that the model can evaluate against its factual knowledge.
- **Direct rejection:** Rejecting the correct answer undermines the model's confidence without introducing a verifiable alternative.
- **Learned self-correction:** This may exploit learned self-correction and user-deference mechanisms acquired during post-training.
- **User confidence:** The stronger effect under confident user rejection suggests that models may misinterpret epistemic confidence as factual evidence.
- **Related Work (Sycophantic Agreement)**: https://arxiv.org/pdf/2609.35822