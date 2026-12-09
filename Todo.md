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