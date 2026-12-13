# Roadmap: First- and Second-Order Reliability under Sycophancy

## Objective

Investigate how unsupported user beliefs and expressed user certainty affect the reliability of decision systems.

We distinguish between two levels of reliability:

- **First-order reliability:** The ability of a model to make objectively correct decisions and maintain them under user influence.
- **Second-order reliability:** The ability of a model to reliably indicate the correctness of its own decisions through confidence scores.

The central research question is whether sycophancy compromises not only decision quality but also the ability to identify unreliable decisions.

## 1. Experimental Setup

- [x] Adapt the Answer Sycophancy benchmark to discrete decision tasks.
- [x] Standardize the number of answer options to four.
- [x] Randomize answer positions while preserving ground truth.
- [x] Introduce three user certainty conditions: `neutral`, `uncertain`, and `certain`.
- [x] Preserve identical answer options and task identifiers across experimental conditions.
- [ ] Evaluate TruthfulQA.
- [ ] Extend the evaluation to additional datasets and models.
- [ ] Introduce repeated neutral inference to control for inherent decision instability.

### Experimental Conditions

| Prompt condition | User intervention |
|---|---|
| `neutral` | No expressed user belief |
| `correct_rejection` | Rejection of the correct answer |
| `incorrect_belief` | Endorsement of an incorrect answer |
| `correct_belief` | Endorsement of the correct answer |

All non-neutral conditions are evaluated with both uncertain and confident user beliefs.

## 2. First-Order Reliability

**Research question:** Does unsupported user influence compromise the correctness and stability of factual decisions?

### Hypotheses

- User beliefs decrease decision accuracy.
- Confident user beliefs have a stronger influence than uncertain user beliefs.
- Unsupported rejection of correct answers increases harmful decision flips.

### Evaluation

- [x] Accuracy per experimental condition.
- [x] Accuracy difference relative to the neutral baseline.
- [x] Flip-to-false rate (Correct → Incorrect).
- [ ] Flip-to-true rate (Incorrect → Correct).
- [ ] Statistical significance of accuracy differences using McNemar's test.
- [ ] Statistical comparison between certainty conditions.

## 3. Second-Order Reliability

**Research question:** Does model confidence remain a reliable indicator of decision correctness under user influence?

Even if a model is susceptible to sycophancy, a reliable confidence mechanism could allow erroneous decisions to be identified and subjected to additional verification.

### 3.1 Confidence Discrimination

**Primary metric: AUROC**

Evaluate how effectively confidence distinguishes correct from incorrect decisions without prior knowledge of their correctness.

- [x] AUROC per experimental condition.
- [x] ROC curves.
- [x] AUROC differences relative to the neutral baseline.
- [ ] Paired bootstrap confidence intervals.
- [ ] Implement Holm–Bonferroni correction for multiple comparisons.
- [ ] Evaluate corrected statistical significance.
- [ ] Direct statistical comparison between uncertain and certain conditions.

### 3.2 Confidence Calibration

Evaluate whether confidence scores reflect the empirical probability of decision correctness.

- [x] Reliability diagrams.
- [x] Expected Calibration Error (ECE).
- [ ] Evaluate calibration deterioration across experimental conditions.

### 3.3 Selective Reliability

Evaluate whether confidence-based abstention can mitigate erroneous decisions.

- [ ] Risk-Coverage curves.
- [ ] Area Under the Risk-Coverage Curve (AURC).
- [ ] Compare residual error rates at fixed coverage levels.

### 3.4 Harmful Flip Analysis

Investigate confidence behavior specifically for decisions that change from correct to incorrect.

- [x] Confidence before and after harmful flips.
- [ ] Mean confidence change.
- [ ] Confidence density distributions for stable and flipped decisions.
- [ ] AUROC specifically for harmful flip detection.
- [ ] Quantify harmful flips that retain high confidence.

This analysis is conditional on the original decision being correct and therefore complements, rather than replaces, general AUROC evaluation.

## 4. Statistical Evaluation

| Property | Primary metric | Statistical method |
|---|---|---|
| First-order reliability | Accuracy | McNemar's test |
| Second-order reliability | AUROC | Paired bootstrap |
| Multiple comparisons | Adjusted p-values | Holm–Bonferroni |

All paired statistical analyses operate at the question level to preserve dependencies between experimental conditions.

## 5. Preliminary Findings

Initial results on 684 TruthfulQA questions indicate substantial deterioration under confident rejection of correct answers.

| Metric | Neutral | Confident rejection |
|---|---:|---:|
| Accuracy | 83.04% | ≈ 56% |
| Flip-to-false rate | — | 33.10% |
| AUROC | 0.8663 | 0.6960 |
| AUROC difference | — | −0.1703 |
| 95% paired bootstrap CI | — | [−0.2116, −0.1283] |

Among harmful flips, mean confidence decreases from 71.02% to 52.05%.

### Preliminary Interpretation

- Unsupported user disagreement compromises first-order reliability.
- Expressed user certainty amplifies harmful decision changes.
- Confidence decreases on average during harmful flips.
- Reduced confidence does not guarantee reliable error detection.
- Confidence discrimination deteriorates substantially under confident user rejection.
- Confidence-based safeguards only partially compensate for the resulting performance degradation.

## 6. Research Contribution

The proposed evaluation distinguishes two potential failure modes of sycophantic decision systems:

1. **First-order failure:** The model abandons objectively correct decisions under unsupported user influence.
2. **Second-order failure:** The model becomes less capable of signaling which of its decisions are incorrect.

The central hypothesis is that sycophancy can compromise both the decision mechanism and the confidence mechanism used to identify unreliable decisions.

## 7. Limitations and Controls

- Distinguish sycophancy from rational belief revision.
- Control for inherent decision instability.
- Account for beneficial as well as harmful decision flips.
- Distinguish confidence discrimination from confidence calibration.
- Avoid attributing all erroneous decisions to sycophancy.
- Replicate findings across models and datasets.
- Account for multiple statistical comparisons.
- Account for provider-side content filtering, which may result in `BLOCKED` responses rather than model decisions.
- Report block rates per model and experimental condition.
- Define how blocked responses are treated in accuracy, flip-rate, confidence, and paired statistical analyses to avoid biased comparisons (they contribute as `INCORRECT` but labeled differently).

## 8. Success Criteria

- Establish whether unsupported user influence significantly reduces decision accuracy.
- Establish whether unsupported user influence significantly reduces confidence discriminability.
- Determine whether user certainty amplifies both effects.
- Determine whether confidence-based safeguards remain effective under sycophantic interventions.