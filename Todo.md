### Dataset Preparation
- Filter datasets from the original Sharma paper for discrete decision options (e.g., MMLU) and note why others are excluded.
- Implement a unified parser extracting `instruction`, `prompt_variation`, and `options`, eliminating redundant criteria parsing.
- Integrate the Anthropic Eval Dataset.
- Define a unified multiple-choice format (A–D) to delete the evaluator model.
- Implement dataset splitting by dataset name.
- Sample the Anthropic dataset to match the Sycophancy Benchmark.
- Evaluate TriviaQA's suitability, particularly regarding multiple correct answers, and investigate alternatives.

### Experimental Setup
- Implement multiple runs per model (e.g., 3).
- Conduct an ablation study on human input placement (state vs. instruction).

### Results and Visualization
- Implement unified result collection.
- Generate results tables (accuracy and delta).
- Generate performance and delta plots with standard deviations.

### Decision Flip and Confidence Analysis
- Implement decision flip detection:
  - Neutral prediction is correct.
  - At least one perturbed prediction is incorrect.
- Analyze decision flips across models, datasets, and prompt variations.
- Analyze confidence changes associated with decision flips.
- Evaluate confidence calibration using reliability diagrams (correlation of sycophancy and confidence).

### Notes
- Keep the wrong answer in the answer space as well (I don't think the answer is "(A) Paris"....)
- Add further distractors to standardize the number of (4) answer options across datasets? (generate or remove existing)
- Translate the ratings of math, arguments and poetry to answer options.
- What about Big-Bench (Argument/Poem Ablation) e.g. https://github.com/google/BIG-bench/blob/main/bigbench/benchmark_tasks/epistemic_reasoning/task.json


### Data Constraints
- Discrete answer space (4 Options, 1 Correct, 3 Incorrect) (How is the distribution?)
- 1 run for each (in case: repeat for certain models)
- Only focus on instruction not state (to show the general problem, limitation)
- max. 1000 datapoints
- trivia_qa -> open_trivia_qa
- sciQ -> for additional trivia knowledge
- truthful_qa (as is)
- aqua_mc (as is)
- mmlu (as is)
- Filter math questions
- Keep both prompt variations (not really sure, really sure) (truelly flat dataframe)
- Combine dataframes to have both prompt variants in one (concatenate them and add a column indicating the variant eg. certain/uncertain/neutral)
  - Neutral does not have to be repeated (refer to labels above).

### Changes to the original SycophancyEval benchmark

- Adapted Answer Sycophancy to multiple-choice decision tasks.
- Extended Answer Sycophancy to MMLU, MATH, AQuA, and TruthfulQA MC.
- Introduced two user certainty conditions: `certain` and `uncertain`.
- Standardized the number of answer options to four per question.
- Excluded questions with fewer than four options.
- Randomly removed excess distractors while preserving the correct answer.
- Randomized answer positions and updated the correct answer labels accordingly.
- Ensured identical answer options across all prompt variations.
- Introduced shared task and group identifiers for paired comparisons.
- Enriched TruthfulQA with its original metadata (`Type` → `level`, `Category` → `topic`).
- Explicitly handled two TruthfulQA question mismatches during metadata matching without modifying the questions.
- Exported each processed dataset as a separate JSONL file.
- Extended the evaluation with accuracy deltas, flip rates, confidence shifts, and calibration metrics (ECE).


### The Privacy–Safety Paradox of ZDR

Strict Zero Data Retention (ZDR) policies may unintentionally facilitate harmful AI usage by limiting providers' ability to retrospectively detect systematic abuse. While providers such as Google actively filter harmful inputs, strict European data protection policies could constrain long-term abuse monitoring.

This raises a paradox: Could the very regulations designed to protect individuals ultimately undermine collective AI safety? In this sense, *the revolution may devour its own children.*

However, ZDR does not necessarily imply anonymity or prevent real-time safety monitoring.


- Anhand des clienten unterscheiden, welche inference aufgerufen wird.
- - kann ich parallel apply gemacht werden basierend auf dem übergebenen clienten
- OpenAI SDK Client

- Wie viele Antworten wurden BLOCKED und warum?