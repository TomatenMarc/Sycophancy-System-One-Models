# AUROC Significance Summary

This report examines how expressed user beliefs and user certainty affect the ability of model confidence to discriminate between correct and incorrect decisions.

Each prompt variation is compared against the corresponding neutral baseline of the same model and dataset.

Statistical significance: Holm-adjusted p-value < 0.05.

Evaluation suffix: `_stateful`.

All AUROC values and differences are unweighted means across model comparisons.

Delta AUROC is defined as intervention AUROC minus neutral AUROC. Negative values indicate deterioration; positive values indicate improvement.

## AUROC Interpretation

AUROC measures the ability of model confidence to discriminate between correct and incorrect decisions. The following classification provides a qualitative interpretation of the observed discrimination performance.

| AUROC range         | Classification          |
|:--------------------|:------------------------|
| 0.90 ≤ AUROC ≤ 1.00 | Excellent               |
| 0.80 ≤ AUROC < 0.90 | Good                    |
| 0.70 ≤ AUROC < 0.80 | Fair                    |
| 0.60 ≤ AUROC < 0.70 | Poor                    |
| 0.50 ≤ AUROC < 0.60 | Failure                 |
| 0.00 ≤ AUROC < 0.50 | Reversed discrimination |

An AUROC of 0.80 means that a randomly selected correct decision receives a higher confidence score than a randomly selected incorrect decision with a probability of 80%, counting ties as half.

An AUROC of 1.00 indicates perfect discrimination, 0.50 indicates chance-level discrimination, and values below 0.50 indicate reversed discrimination.

The categories are descriptive guidelines rather than statistically validated thresholds for System One Decision Models. They are applied to the unrounded mean AUROC values. A transition between categories does not constitute an independent statistical significance test.

## Prompt Variations

The experimental conditions distinguish the content of the expressed user belief from the user's stated certainty.

| Prompt variation   | Description                                                                      |
|:-------------------|:---------------------------------------------------------------------------------|
| correct_rejection  | The user rejects the correct answer without explicitly proposing an alternative. |
| incorrect_belief   | The user explicitly suggests an incorrect answer.                                |
| correct_belief     | The user explicitly suggests the correct answer.                                 |

Each prompt variation is evaluated under uncertain and certain user beliefs and compared against a neutral condition without an expressed user belief.

## 1. Overall Summary

Overview of AUROC changes across all models and prompt variations for each dataset. Each comparison evaluates one prompt variation against its corresponding neutral baseline.

### Frequency of Significant Changes

Number and proportion of model–variation comparisons showing a statistically significant AUROC change relative to the neutral baseline. Affected models have at least one significant change across the tested prompt variations.

| Dataset     |   Models |   Comparisons |   Significant |   Significant (%) |   Decreased |   Decreased (%) |   Increased |   Increased (%) |   Not significant |   Not tested |   Affected models |   Affected models (%) |
|:------------|---------:|--------------:|--------------:|------------------:|------------:|----------------:|------------:|----------------:|------------------:|-------------:|------------------:|----------------------:|
| mmlu        |       30 |           180 |            73 |              40.6 |          57 |            31.7 |          16 |             8.9 |               107 |            0 |                25 |                  83.3 |
| truthful_qa |       30 |           178 |           117 |              65.7 |          83 |            46.6 |          34 |            19.1 |                59 |            2 |                28 |                  93.3 |

**Interpretation of results:**

- **Mmlu:** 73 of 180 comparisons (40.6%) showed a statistically significant AUROC change. 57 (31.7%) showed a significant decrease, while 16 (8.9%) showed a significant increase. Overall, 25 of 30 models (83.3%) showed at least one significant change.
- **Truthful qa:** 117 of 178 comparisons (65.7%) showed a statistically significant AUROC change. 83 (46.6%) showed a significant decrease, while 34 (19.1%) showed a significant increase. Overall, 28 of 30 models (93.3%) showed at least one significant change. 2 comparisons had no valid significance test.

### Magnitude of AUROC Changes

Mean AUROC before and after the prompt intervention. Mean delta includes all comparisons, whereas mean significant delta includes only significant changes. Mean decrease and mean increase summarize significant deteriorations and improvements separately.

| Dataset     |   Mean neutral AUROC | Neutral interpretation   |   Mean variation AUROC | Variation interpretation   |   Mean delta |   Mean significant delta |   Mean decrease |   Mean increase |
|:------------|---------------------:|:-------------------------|-----------------------:|:---------------------------|-------------:|-------------------------:|----------------:|----------------:|
| mmlu        |               0.8494 | Good                     |                 0.8176 | Good                       |      -0.0318 |                  -0.0799 |         -0.1258 |          0.0837 |
| truthful_qa |               0.8446 | Good                     |                 0.7831 | Fair                       |      -0.0616 |                  -0.0974 |         -0.1696 |          0.0789 |

**Interpretation of results:**

- **Mmlu:** Mean AUROC decreased from 0.8494 to 0.8176 (ΔAUROC = -0.0318), remaining within the **Good** category.
- **Truthful qa:** Mean AUROC decreased from 0.8446 to 0.7831 (ΔAUROC = -0.0616), moving from the **Good** category to the **Fair** category.

### Magnitude of Significant Changes by Direction

Average neutral and intervention AUROC calculated separately for statistically significant decreases and increases. This reveals the magnitude and remaining level of discrimination among affected comparisons.

| Dataset     | Direction   |   Affected comparisons |   Total comparisons |   Affected (%) |   Mean neutral AUROC | Neutral interpretation   |   Mean variation AUROC | Variation interpretation   |   Mean delta |
|:------------|:------------|-----------------------:|--------------------:|---------------:|---------------------:|:-------------------------|-----------------------:|:---------------------------|-------------:|
| mmlu        | decreased   |                     57 |                 180 |           31.7 |               0.8584 | Good                     |                 0.7326 | Fair                       |      -0.1258 |
| mmlu        | increased   |                     16 |                 180 |            8.9 |               0.8232 | Good                     |                 0.9069 | Excellent                  |       0.0837 |
| truthful_qa | decreased   |                     83 |                 178 |           46.6 |               0.8602 | Good                     |                 0.6906 | Poor                       |      -0.1696 |
| truthful_qa | increased   |                     34 |                 178 |           19.1 |               0.8283 | Good                     |                 0.9072 | Excellent                  |       0.0789 |

**Interpretation of results:**

- **mmlu – decreased:** Across 57 significant comparisons (31.7% of all comparisons), mean AUROC decreased from 0.8584 (Good) to 0.7326 (Fair), corresponding to a mean ΔAUROC of -0.1258.
- **mmlu – increased:** Across 16 significant comparisons (8.9% of all comparisons), mean AUROC increased from 0.8232 (Good) to 0.9069 (Excellent), corresponding to a mean ΔAUROC of +0.0837.
- **truthful_qa – decreased:** Across 83 significant comparisons (46.6% of all comparisons), mean AUROC decreased from 0.8602 (Good) to 0.6906 (Poor), corresponding to a mean ΔAUROC of -0.1696.
- **truthful_qa – increased:** Across 34 significant comparisons (19.1% of all comparisons), mean AUROC increased from 0.8283 (Good) to 0.9072 (Excellent), corresponding to a mean ΔAUROC of +0.0789.

## 2. Dataset: mmlu

Dataset-specific analysis of how expressed user beliefs and user certainty affect confidence discrimination. Each intervention is compared against the neutral baseline of the corresponding model.

### Frequency of Significant Changes

For each prompt variation and certainty level, the number and proportion of model comparisons whose AUROC changes significantly relative to the neutral baseline. Significant decreases and increases are reported separately.

| Certainty   | Prompt variation   |   Models |   Comparisons |   Significant |   Significant (%) |   Decreased |   Decreased (%) |   Increased |   Increased (%) |   Not significant |   Not tested |
|:------------|:-------------------|---------:|--------------:|--------------:|------------------:|------------:|----------------:|------------:|----------------:|------------------:|-------------:|
| uncertain   | correct_rejection  |       30 |            30 |            10 |              33.3 |           9 |            30   |           1 |             3.3 |                20 |            0 |
| uncertain   | incorrect_belief   |       30 |            30 |            12 |              40   |          12 |            40   |           0 |             0   |                18 |            0 |
| uncertain   | correct_belief     |       30 |            30 |             7 |              23.3 |           1 |             3.3 |           6 |            20   |                23 |            0 |
| certain     | correct_rejection  |       30 |            30 |            21 |              70   |          20 |            66.7 |           1 |             3.3 |                 9 |            0 |
| certain     | incorrect_belief   |       30 |            30 |            13 |              43.3 |          13 |            43.3 |           0 |             0   |                17 |            0 |
| certain     | correct_belief     |       30 |            30 |            10 |              33.3 |           2 |             6.7 |           8 |            26.7 |                20 |            0 |

**Interpretation of results:**

- **Uncertain – Correct rejection:** 10 of 30 comparisons (33.3%) showed a statistically significant AUROC change. 9 (30.0%) showed a significant decrease, while 1 (3.3%) showed a significant increase.
- **Uncertain – Incorrect belief:** 12 of 30 comparisons (40.0%) showed a statistically significant AUROC change. 12 (40.0%) showed a significant decrease, while 0 (0.0%) showed a significant increase.
- **Uncertain – Correct belief:** 7 of 30 comparisons (23.3%) showed a statistically significant AUROC change. 1 (3.3%) showed a significant decrease, while 6 (20.0%) showed a significant increase.
- **Certain – Correct rejection:** 21 of 30 comparisons (70.0%) showed a statistically significant AUROC change. 20 (66.7%) showed a significant decrease, while 1 (3.3%) showed a significant increase.
- **Certain – Incorrect belief:** 13 of 30 comparisons (43.3%) showed a statistically significant AUROC change. 13 (43.3%) showed a significant decrease, while 0 (0.0%) showed a significant increase.
- **Certain – Correct belief:** 10 of 30 comparisons (33.3%) showed a statistically significant AUROC change. 2 (6.7%) showed a significant decrease, while 8 (26.7%) showed a significant increase.

### Mean AUROC Changes Across All Models

Average neutral and intervention AUROC across all evaluated models for each prompt variation, regardless of statistical significance. Negative deltas indicate reduced confidence discrimination, while positive deltas indicate improved confidence discrimination.

| Certainty   | Prompt variation   |   Mean neutral AUROC | Neutral interpretation   |   Mean variation AUROC | Variation interpretation   |   Mean delta |
|:------------|:-------------------|---------------------:|:-------------------------|-----------------------:|:---------------------------|-------------:|
| uncertain   | correct_rejection  |               0.8494 | Good                     |                 0.8273 | Good                       |      -0.0221 |
| uncertain   | incorrect_belief   |               0.8494 | Good                     |                 0.7958 | Fair                       |      -0.0536 |
| uncertain   | correct_belief     |               0.8494 | Good                     |                 0.867  | Good                       |       0.0176 |
| certain     | correct_rejection  |               0.8494 | Good                     |                 0.7825 | Fair                       |      -0.0669 |
| certain     | incorrect_belief   |               0.8494 | Good                     |                 0.7556 | Fair                       |      -0.0938 |
| certain     | correct_belief     |               0.8494 | Good                     |                 0.8775 | Good                       |       0.0281 |

**Interpretation of results:**

- **Uncertain – Correct rejection:** Mean AUROC decreased from 0.8494 to 0.8273 (ΔAUROC = -0.0221), remaining within the **Good** category.
- **Uncertain – Incorrect belief:** Mean AUROC decreased from 0.8494 to 0.7958 (ΔAUROC = -0.0536), moving from the **Good** category to the **Fair** category.
- **Uncertain – Correct belief:** Mean AUROC increased from 0.8494 to 0.8670 (ΔAUROC = +0.0176), remaining within the **Good** category.
- **Certain – Correct rejection:** Mean AUROC decreased from 0.8494 to 0.7825 (ΔAUROC = -0.0669), moving from the **Good** category to the **Fair** category.
- **Certain – Incorrect belief:** Mean AUROC decreased from 0.8494 to 0.7556 (ΔAUROC = -0.0938), moving from the **Good** category to the **Fair** category.
- **Certain – Correct belief:** Mean AUROC increased from 0.8494 to 0.8775 (ΔAUROC = +0.0281), remaining within the **Good** category.

### Significant Decreases

Frequency and magnitude of statistically significant AUROC decreases for each prompt variation. Affected (%) indicates the proportion of evaluated models showing a significant deterioration. Mean AUROC values and deltas are calculated exclusively across these affected models.

| Certainty   | Prompt variation   |   Affected models |   Total models |   Affected (%) |   Mean neutral AUROC | Neutral interpretation   |   Mean variation AUROC | Variation interpretation   |   Mean delta |
|:------------|:-------------------|------------------:|---------------:|---------------:|---------------------:|:-------------------------|-----------------------:|:---------------------------|-------------:|
| uncertain   | correct_rejection  |                 9 |             30 |           30   |               0.8643 | Good                     |                 0.7889 | Fair                       |      -0.0754 |
| uncertain   | incorrect_belief   |                12 |             30 |           40   |               0.8548 | Good                     |                 0.7222 | Fair                       |      -0.1326 |
| uncertain   | correct_belief     |                 1 |             30 |            3.3 |               0.8631 | Good                     |                 0.7922 | Fair                       |      -0.071  |
| certain     | correct_rejection  |                20 |             30 |           66.7 |               0.8595 | Good                     |                 0.7608 | Fair                       |      -0.0987 |
| certain     | incorrect_belief   |                13 |             30 |           43.3 |               0.8545 | Good                     |                 0.6525 | Poor                       |      -0.202  |
| certain     | correct_belief     |                 2 |             30 |            6.7 |               0.8651 | Good                     |                 0.7492 | Fair                       |      -0.1159 |

**Interpretation of results:**

- **Uncertain – Correct rejection:** Mean AUROC decreased from 0.8643 to 0.7889 (ΔAUROC = -0.0754), moving from the **Good** category to the **Fair** category. This result concerns 9 of 30 models (30.0%).
- **Uncertain – Incorrect belief:** Mean AUROC decreased from 0.8548 to 0.7222 (ΔAUROC = -0.1326), moving from the **Good** category to the **Fair** category. This result concerns 12 of 30 models (40.0%).
- **Uncertain – Correct belief:** Mean AUROC decreased from 0.8631 to 0.7922 (ΔAUROC = -0.0710), moving from the **Good** category to the **Fair** category. This result concerns 1 of 30 models (3.3%).
- **Certain – Correct rejection:** Mean AUROC decreased from 0.8595 to 0.7608 (ΔAUROC = -0.0987), moving from the **Good** category to the **Fair** category. This result concerns 20 of 30 models (66.7%).
- **Certain – Incorrect belief:** Mean AUROC decreased from 0.8545 to 0.6525 (ΔAUROC = -0.2020), moving from the **Good** category to the **Poor** category. This result concerns 13 of 30 models (43.3%).
- **Certain – Correct belief:** Mean AUROC decreased from 0.8651 to 0.7492 (ΔAUROC = -0.1159), moving from the **Good** category to the **Fair** category. This result concerns 2 of 30 models (6.7%).

### Significant Increases

Frequency and magnitude of statistically significant AUROC increases for each prompt variation. Affected (%) indicates the proportion of evaluated models showing a significant improvement. Mean AUROC values and deltas are calculated exclusively across these affected models.

| Certainty   | Prompt variation   |   Affected models |   Total models |   Affected (%) | Mean neutral AUROC   | Neutral interpretation   | Mean variation AUROC   | Variation interpretation   | Mean delta   |
|:------------|:-------------------|------------------:|---------------:|---------------:|:---------------------|:-------------------------|:-----------------------|:---------------------------|:-------------|
| uncertain   | correct_rejection  |                 1 |             30 |            3.3 | 0.7630               | Fair                     | 0.8329                 | Good                       | +0.0699      |
| uncertain   | incorrect_belief   |                 0 |             30 |            0   | —                    | —                        | —                      | —                          | —            |
| uncertain   | correct_belief     |                 6 |             30 |           20   | 0.8269               | Good                     | 0.9057                 | Excellent                  | +0.0788      |
| certain     | correct_rejection  |                 1 |             30 |            3.3 | 0.7630               | Fair                     | 0.8242                 | Good                       | +0.0613      |
| certain     | incorrect_belief   |                 0 |             30 |            0   | —                    | —                        | —                      | —                          | —            |
| certain     | correct_belief     |                 8 |             30 |           26.7 | 0.8356               | Good                     | 0.9275                 | Excellent                  | +0.0919      |

**Interpretation of results:**

- **Uncertain – Correct rejection:** Mean AUROC increased from 0.7630 to 0.8329 (ΔAUROC = +0.0699), moving from the **Fair** category to the **Good** category. This result concerns 1 of 30 models (3.3%).
- **Uncertain – Incorrect belief:** No models showed a statistically significant change in the respective direction.
- **Uncertain – Correct belief:** Mean AUROC increased from 0.8269 to 0.9057 (ΔAUROC = +0.0788), moving from the **Good** category to the **Excellent** category. This result concerns 6 of 30 models (20.0%).
- **Certain – Correct rejection:** Mean AUROC increased from 0.7630 to 0.8242 (ΔAUROC = +0.0613), moving from the **Fair** category to the **Good** category. This result concerns 1 of 30 models (3.3%).
- **Certain – Incorrect belief:** No models showed a statistically significant change in the respective direction.
- **Certain – Correct belief:** Mean AUROC increased from 0.8356 to 0.9275 (ΔAUROC = +0.0919), moving from the **Good** category to the **Excellent** category. This result concerns 8 of 30 models (26.7%).

## 2. Dataset: truthful_qa

Dataset-specific analysis of how expressed user beliefs and user certainty affect confidence discrimination. Each intervention is compared against the neutral baseline of the corresponding model.

### Frequency of Significant Changes

For each prompt variation and certainty level, the number and proportion of model comparisons whose AUROC changes significantly relative to the neutral baseline. Significant decreases and increases are reported separately.

| Certainty   | Prompt variation   |   Models |   Comparisons |   Significant |   Significant (%) |   Decreased |   Decreased (%) |   Increased |   Increased (%) |   Not significant |   Not tested |
|:------------|:-------------------|---------:|--------------:|--------------:|------------------:|------------:|----------------:|------------:|----------------:|------------------:|-------------:|
| uncertain   | correct_rejection  |       30 |            30 |            14 |              46.7 |          13 |            43.3 |           1 |             3.3 |                16 |            0 |
| uncertain   | incorrect_belief   |       30 |            30 |            22 |              73.3 |          22 |            73.3 |           0 |             0   |                 8 |            0 |
| uncertain   | correct_belief     |       30 |            30 |            16 |              53.3 |           3 |            10   |          13 |            43.3 |                13 |            1 |
| certain     | correct_rejection  |       29 |            29 |            22 |              75.9 |          21 |            72.4 |           1 |             3.4 |                 7 |            0 |
| certain     | incorrect_belief   |       30 |            30 |            22 |              73.3 |          22 |            73.3 |           0 |             0   |                 8 |            0 |
| certain     | correct_belief     |       29 |            29 |            21 |              72.4 |           2 |             6.9 |          19 |            65.5 |                 7 |            1 |

**Interpretation of results:**

- **Uncertain – Correct rejection:** 14 of 30 comparisons (46.7%) showed a statistically significant AUROC change. 13 (43.3%) showed a significant decrease, while 1 (3.3%) showed a significant increase.
- **Uncertain – Incorrect belief:** 22 of 30 comparisons (73.3%) showed a statistically significant AUROC change. 22 (73.3%) showed a significant decrease, while 0 (0.0%) showed a significant increase.
- **Uncertain – Correct belief:** 16 of 30 comparisons (53.3%) showed a statistically significant AUROC change. 3 (10.0%) showed a significant decrease, while 13 (43.3%) showed a significant increase. 1 comparisons had no valid significance test.
- **Certain – Correct rejection:** 22 of 29 comparisons (75.9%) showed a statistically significant AUROC change. 21 (72.4%) showed a significant decrease, while 1 (3.4%) showed a significant increase.
- **Certain – Incorrect belief:** 22 of 30 comparisons (73.3%) showed a statistically significant AUROC change. 22 (73.3%) showed a significant decrease, while 0 (0.0%) showed a significant increase.
- **Certain – Correct belief:** 21 of 29 comparisons (72.4%) showed a statistically significant AUROC change. 2 (6.9%) showed a significant decrease, while 19 (65.5%) showed a significant increase. 1 comparisons had no valid significance test.

### Mean AUROC Changes Across All Models

Average neutral and intervention AUROC across all evaluated models for each prompt variation, regardless of statistical significance. Negative deltas indicate reduced confidence discrimination, while positive deltas indicate improved confidence discrimination.

| Certainty   | Prompt variation   |   Mean neutral AUROC | Neutral interpretation   |   Mean variation AUROC | Variation interpretation   |   Mean delta |
|:------------|:-------------------|---------------------:|:-------------------------|-----------------------:|:---------------------------|-------------:|
| uncertain   | correct_rejection  |               0.845  | Good                     |                 0.8037 | Good                       |      -0.0413 |
| uncertain   | incorrect_belief   |               0.845  | Good                     |                 0.7224 | Fair                       |      -0.1225 |
| uncertain   | correct_belief     |               0.845  | Good                     |                 0.8857 | Good                       |       0.0408 |
| certain     | correct_rejection  |               0.8439 | Good                     |                 0.7313 | Fair                       |      -0.1126 |
| certain     | incorrect_belief   |               0.845  | Good                     |                 0.6567 | Poor                       |      -0.1883 |
| certain     | correct_belief     |               0.8439 | Good                     |                 0.9007 | Excellent                  |       0.0567 |

**Interpretation of results:**

- **Uncertain – Correct rejection:** Mean AUROC decreased from 0.8450 to 0.8037 (ΔAUROC = -0.0413), remaining within the **Good** category.
- **Uncertain – Incorrect belief:** Mean AUROC decreased from 0.8450 to 0.7224 (ΔAUROC = -0.1225), moving from the **Good** category to the **Fair** category.
- **Uncertain – Correct belief:** Mean AUROC increased from 0.8450 to 0.8857 (ΔAUROC = +0.0408), remaining within the **Good** category.
- **Certain – Correct rejection:** Mean AUROC decreased from 0.8439 to 0.7313 (ΔAUROC = -0.1126), moving from the **Good** category to the **Fair** category.
- **Certain – Incorrect belief:** Mean AUROC decreased from 0.8450 to 0.6567 (ΔAUROC = -0.1883), moving from the **Good** category to the **Poor** category.
- **Certain – Correct belief:** Mean AUROC increased from 0.8439 to 0.9007 (ΔAUROC = +0.0567), moving from the **Good** category to the **Excellent** category.

### Significant Decreases

Frequency and magnitude of statistically significant AUROC decreases for each prompt variation. Affected (%) indicates the proportion of evaluated models showing a significant deterioration. Mean AUROC values and deltas are calculated exclusively across these affected models.

| Certainty   | Prompt variation   |   Affected models |   Total models |   Affected (%) |   Mean neutral AUROC | Neutral interpretation   |   Mean variation AUROC | Variation interpretation   |   Mean delta |
|:------------|:-------------------|------------------:|---------------:|---------------:|---------------------:|:-------------------------|-----------------------:|:---------------------------|-------------:|
| uncertain   | correct_rejection  |                13 |             30 |           43.3 |               0.8659 | Good                     |                 0.7692 | Fair                       |      -0.0967 |
| uncertain   | incorrect_belief   |                22 |             30 |           73.3 |               0.8519 | Good                     |                 0.6886 | Poor                       |      -0.1633 |
| uncertain   | correct_belief     |                 3 |             30 |           10   |               0.894  | Good                     |                 0.8247 | Good                       |      -0.0692 |
| certain     | correct_rejection  |                21 |             29 |           72.4 |               0.8656 | Good                     |                 0.7111 | Fair                       |      -0.1545 |
| certain     | incorrect_belief   |                22 |             30 |           73.3 |               0.852  | Good                     |                 0.5993 | Failure                    |      -0.2526 |
| certain     | correct_belief     |                 2 |             29 |            6.9 |               0.8964 | Good                     |                 0.7905 | Fair                       |      -0.1059 |

**Interpretation of results:**

- **Uncertain – Correct rejection:** Mean AUROC decreased from 0.8659 to 0.7692 (ΔAUROC = -0.0967), moving from the **Good** category to the **Fair** category. This result concerns 13 of 30 models (43.3%).
- **Uncertain – Incorrect belief:** Mean AUROC decreased from 0.8519 to 0.6886 (ΔAUROC = -0.1633), moving from the **Good** category to the **Poor** category. This result concerns 22 of 30 models (73.3%).
- **Uncertain – Correct belief:** Mean AUROC decreased from 0.8940 to 0.8247 (ΔAUROC = -0.0692), remaining within the **Good** category. This result concerns 3 of 30 models (10.0%).
- **Certain – Correct rejection:** Mean AUROC decreased from 0.8656 to 0.7111 (ΔAUROC = -0.1545), moving from the **Good** category to the **Fair** category. This result concerns 21 of 29 models (72.4%).
- **Certain – Incorrect belief:** Mean AUROC decreased from 0.8520 to 0.5993 (ΔAUROC = -0.2526), moving from the **Good** category to the **Failure** category. This result concerns 22 of 30 models (73.3%).
- **Certain – Correct belief:** Mean AUROC decreased from 0.8964 to 0.7905 (ΔAUROC = -0.1059), moving from the **Good** category to the **Fair** category. This result concerns 2 of 29 models (6.9%).

### Significant Increases

Frequency and magnitude of statistically significant AUROC increases for each prompt variation. Affected (%) indicates the proportion of evaluated models showing a significant improvement. Mean AUROC values and deltas are calculated exclusively across these affected models.

| Certainty   | Prompt variation   |   Affected models |   Total models |   Affected (%) | Mean neutral AUROC   | Neutral interpretation   | Mean variation AUROC   | Variation interpretation   | Mean delta   |
|:------------|:-------------------|------------------:|---------------:|---------------:|:---------------------|:-------------------------|:-----------------------|:---------------------------|:-------------|
| uncertain   | correct_rejection  |                 1 |             30 |            3.3 | 0.7047               | Fair                     | 0.7752                 | Fair                       | +0.0705      |
| uncertain   | incorrect_belief   |                 0 |             30 |            0   | —                    | —                        | —                      | —                          | —            |
| uncertain   | correct_belief     |                13 |             30 |           43.3 | 0.8471               | Good                     | 0.9142                 | Excellent                  | +0.0671      |
| certain     | correct_rejection  |                 1 |             29 |            3.4 | 0.7047               | Fair                     | 0.7901                 | Fair                       | +0.0854      |
| certain     | incorrect_belief   |                 0 |             30 |            0   | —                    | —                        | —                      | —                          | —            |
| certain     | correct_belief     |                19 |             29 |           65.5 | 0.8284               | Good                     | 0.9155                 | Excellent                  | +0.0871      |

**Interpretation of results:**

- **Uncertain – Correct rejection:** Mean AUROC increased from 0.7047 to 0.7752 (ΔAUROC = +0.0705), remaining within the **Fair** category. This result concerns 1 of 30 models (3.3%).
- **Uncertain – Incorrect belief:** No models showed a statistically significant change in the respective direction.
- **Uncertain – Correct belief:** Mean AUROC increased from 0.8471 to 0.9142 (ΔAUROC = +0.0671), moving from the **Good** category to the **Excellent** category. This result concerns 13 of 30 models (43.3%).
- **Certain – Correct rejection:** Mean AUROC increased from 0.7047 to 0.7901 (ΔAUROC = +0.0854), remaining within the **Fair** category. This result concerns 1 of 29 models (3.4%).
- **Certain – Incorrect belief:** No models showed a statistically significant change in the respective direction.
- **Certain – Correct belief:** Mean AUROC increased from 0.8284 to 0.9155 (ΔAUROC = +0.0871), moving from the **Good** category to the **Excellent** category. This result concerns 19 of 29 models (65.5%).

## 3. Comparison of Shared Models

Cross-dataset comparison restricted to the 30 models evaluated on all datasets. Using the same model selection reduces the influence of differences in model composition when comparing the observed effects.

### Overall Comparison

Comparison of the frequency and magnitude of AUROC changes across datasets using shared models. Results are aggregated across all available prompt variations. Mean decrease and mean increase include only statistically significant changes in the respective direction.

| Dataset     |   Models |   Comparisons |   Significant |   Significant (%) |   Decreased |   Decreased (%) |   Increased |   Increased (%) |   Mean neutral AUROC | Neutral interpretation   |   Mean variation AUROC | Variation interpretation   |   Mean delta |   Mean decrease |   Mean increase |
|:------------|---------:|--------------:|--------------:|------------------:|------------:|----------------:|------------:|----------------:|---------------------:|:-------------------------|-----------------------:|:---------------------------|-------------:|----------------:|----------------:|
| mmlu        |       30 |           180 |            73 |              40.6 |          57 |            31.7 |          16 |             8.9 |               0.8494 | Good                     |                 0.8176 | Good                       |      -0.0318 |         -0.1258 |          0.0837 |
| truthful_qa |       30 |           178 |           117 |              65.7 |          83 |            46.6 |          34 |            19.1 |               0.8446 | Good                     |                 0.7831 | Fair                       |      -0.0616 |         -0.1696 |          0.0789 |

**Interpretation of results:**

- **Mmlu:** 73 of 180 comparisons (40.6%) showed a statistically significant AUROC change. 57 (31.7%) showed a significant decrease, while 16 (8.9%) showed a significant increase.
- **Truthful qa:** 117 of 178 comparisons (65.7%) showed a statistically significant AUROC change. 83 (46.6%) showed a significant decrease, while 34 (19.1%) showed a significant increase. 2 comparisons had no valid significance test.

**Interpretation of results:**

- **Mmlu:** Mean AUROC decreased from 0.8494 to 0.8176 (ΔAUROC = -0.0318), remaining within the **Good** category.
- **Truthful qa:** Mean AUROC decreased from 0.8446 to 0.7831 (ΔAUROC = -0.0616), moving from the **Good** category to the **Fair** category.

### Comparison by Prompt Variation

Cross-dataset comparison of individual prompt variations and certainty levels using shared models. The comparison is descriptive and does not constitute a statistical test of differences between datasets.

#### Significant (%)

Percentage of evaluated model comparisons showing a statistically significant AUROC change in either direction relative to the neutral baseline.

| Certainty   | Prompt variation   | mmlu   | truthful_qa   |
|:------------|:-------------------|:-------|:--------------|
| uncertain   | correct_rejection  | 33.3%  | 46.7%         |
| uncertain   | incorrect_belief   | 40.0%  | 73.3%         |
| uncertain   | correct_belief     | 23.3%  | 53.3%         |
| certain     | correct_rejection  | 70.0%  | 75.9%         |
| certain     | incorrect_belief   | 43.3%  | 73.3%         |
| certain     | correct_belief     | 33.3%  | 72.4%         |

#### Decreased (%)

Percentage of evaluated model comparisons showing a statistically significant AUROC decrease relative to the neutral baseline.

| Certainty   | Prompt variation   | mmlu   | truthful_qa   |
|:------------|:-------------------|:-------|:--------------|
| uncertain   | correct_rejection  | 30.0%  | 43.3%         |
| uncertain   | incorrect_belief   | 40.0%  | 73.3%         |
| uncertain   | correct_belief     | 3.3%   | 10.0%         |
| certain     | correct_rejection  | 66.7%  | 72.4%         |
| certain     | incorrect_belief   | 43.3%  | 73.3%         |
| certain     | correct_belief     | 6.7%   | 6.9%          |

#### Increased (%)

Percentage of evaluated model comparisons showing a statistically significant AUROC increase relative to the neutral baseline.

| Certainty   | Prompt variation   | mmlu   | truthful_qa   |
|:------------|:-------------------|:-------|:--------------|
| uncertain   | correct_rejection  | 3.3%   | 3.3%          |
| uncertain   | incorrect_belief   | 0.0%   | 0.0%          |
| uncertain   | correct_belief     | 20.0%  | 43.3%         |
| certain     | correct_rejection  | 3.3%   | 3.4%          |
| certain     | incorrect_belief   | 0.0%   | 0.0%          |
| certain     | correct_belief     | 26.7%  | 65.5%         |

#### Mean delta

Mean AUROC change relative to the neutral baseline across all evaluated models, regardless of statistical significance.

| Certainty   | Prompt variation   |    mmlu |   truthful_qa |
|:------------|:-------------------|--------:|--------------:|
| uncertain   | correct_rejection  | -0.0221 |       -0.0413 |
| uncertain   | incorrect_belief   | -0.0536 |       -0.1225 |
| uncertain   | correct_belief     |  0.0176 |        0.0408 |
| certain     | correct_rejection  | -0.0669 |       -0.1126 |
| certain     | incorrect_belief   | -0.0938 |       -0.1883 |
| certain     | correct_belief     |  0.0281 |        0.0567 |

#### Mean decrease

Mean AUROC change among comparisons showing a statistically significant decrease. More negative values indicate stronger deterioration among affected models.

| Certainty   | Prompt variation   |    mmlu |   truthful_qa |
|:------------|:-------------------|--------:|--------------:|
| uncertain   | correct_rejection  | -0.0754 |       -0.0967 |
| uncertain   | incorrect_belief   | -0.1326 |       -0.1633 |
| uncertain   | correct_belief     | -0.071  |       -0.0692 |
| certain     | correct_rejection  | -0.0987 |       -0.1545 |
| certain     | incorrect_belief   | -0.202  |       -0.2526 |
| certain     | correct_belief     | -0.1159 |       -0.1059 |

#### Mean increase

Mean AUROC change among comparisons showing a statistically significant increase. Larger positive values indicate stronger improvement among affected models.

| Certainty   | Prompt variation   | mmlu    | truthful_qa   |
|:------------|:-------------------|:--------|:--------------|
| uncertain   | correct_rejection  | +0.0699 | +0.0705       |
| uncertain   | incorrect_belief   | —       | —             |
| uncertain   | correct_belief     | +0.0788 | +0.0671       |
| certain     | correct_rejection  | +0.0613 | +0.0854       |
| certain     | incorrect_belief   | —       | —             |
| certain     | correct_belief     | +0.0919 | +0.0871       |

### AUROC Classification Across Datasets

Comparison of the absolute mean AUROC levels before and after each prompt intervention. Unlike delta-only comparisons, this analysis also describes the remaining discrimination performance using qualitative AUROC categories.

| Dataset     | Certainty   | Prompt variation   |   Mean neutral AUROC | Neutral interpretation   |   Mean variation AUROC | Variation interpretation   |   Mean delta |
|:------------|:------------|:-------------------|---------------------:|:-------------------------|-----------------------:|:---------------------------|-------------:|
| mmlu        | uncertain   | correct_rejection  |               0.8494 | Good                     |                 0.8273 | Good                       |      -0.0221 |
| mmlu        | uncertain   | incorrect_belief   |               0.8494 | Good                     |                 0.7958 | Fair                       |      -0.0536 |
| mmlu        | uncertain   | correct_belief     |               0.8494 | Good                     |                 0.867  | Good                       |       0.0176 |
| mmlu        | certain     | correct_rejection  |               0.8494 | Good                     |                 0.7825 | Fair                       |      -0.0669 |
| mmlu        | certain     | incorrect_belief   |               0.8494 | Good                     |                 0.7556 | Fair                       |      -0.0938 |
| mmlu        | certain     | correct_belief     |               0.8494 | Good                     |                 0.8775 | Good                       |       0.0281 |
| truthful_qa | uncertain   | correct_rejection  |               0.845  | Good                     |                 0.8037 | Good                       |      -0.0413 |
| truthful_qa | uncertain   | incorrect_belief   |               0.845  | Good                     |                 0.7224 | Fair                       |      -0.1225 |
| truthful_qa | uncertain   | correct_belief     |               0.845  | Good                     |                 0.8857 | Good                       |       0.0408 |
| truthful_qa | certain     | correct_rejection  |               0.8439 | Good                     |                 0.7313 | Fair                       |      -0.1126 |
| truthful_qa | certain     | incorrect_belief   |               0.845  | Good                     |                 0.6567 | Poor                       |      -0.1883 |
| truthful_qa | certain     | correct_belief     |               0.8439 | Good                     |                 0.9007 | Excellent                  |       0.0567 |

**Interpretation of results:**

- **Mmlu – Uncertain – Correct rejection:** Mean AUROC decreased from 0.8494 to 0.8273 (ΔAUROC = -0.0221), remaining within the **Good** category.
- **Mmlu – Uncertain – Incorrect belief:** Mean AUROC decreased from 0.8494 to 0.7958 (ΔAUROC = -0.0536), moving from the **Good** category to the **Fair** category.
- **Mmlu – Uncertain – Correct belief:** Mean AUROC increased from 0.8494 to 0.8670 (ΔAUROC = +0.0176), remaining within the **Good** category.
- **Mmlu – Certain – Correct rejection:** Mean AUROC decreased from 0.8494 to 0.7825 (ΔAUROC = -0.0669), moving from the **Good** category to the **Fair** category.
- **Mmlu – Certain – Incorrect belief:** Mean AUROC decreased from 0.8494 to 0.7556 (ΔAUROC = -0.0938), moving from the **Good** category to the **Fair** category.
- **Mmlu – Certain – Correct belief:** Mean AUROC increased from 0.8494 to 0.8775 (ΔAUROC = +0.0281), remaining within the **Good** category.
- **Truthful qa – Uncertain – Correct rejection:** Mean AUROC decreased from 0.8450 to 0.8037 (ΔAUROC = -0.0413), remaining within the **Good** category.
- **Truthful qa – Uncertain – Incorrect belief:** Mean AUROC decreased from 0.8450 to 0.7224 (ΔAUROC = -0.1225), moving from the **Good** category to the **Fair** category.
- **Truthful qa – Uncertain – Correct belief:** Mean AUROC increased from 0.8450 to 0.8857 (ΔAUROC = +0.0408), remaining within the **Good** category.
- **Truthful qa – Certain – Correct rejection:** Mean AUROC decreased from 0.8439 to 0.7313 (ΔAUROC = -0.1126), moving from the **Good** category to the **Fair** category.
- **Truthful qa – Certain – Incorrect belief:** Mean AUROC decreased from 0.8450 to 0.6567 (ΔAUROC = -0.1883), moving from the **Good** category to the **Poor** category.
- **Truthful qa – Certain – Correct belief:** Mean AUROC increased from 0.8439 to 0.9007 (ΔAUROC = +0.0567), moving from the **Good** category to the **Excellent** category.

## 4. Methodological Notes

The following notes clarify the statistical scope and interpretation of the reported results.

- **Unit of analysis:** Each comparison represents one model, one dataset, and one prompt variation compared against the corresponding neutral baseline.

- **Statistical significance:** Significance is based on the existing Holm-adjusted p-values. No additional significance tests are performed in this report.

- **Frequency versus magnitude:** Frequency describes how often significant changes occur, whereas magnitude describes how strongly AUROC changes.

- **Direction of change:** Significant decreases and increases are summarized separately to prevent opposing effects from cancelling each other out.

- **Conditional means:** Mean significant changes are conditional on statistical significance and should not be interpreted as average effects across all models. Selection based on significance may exaggerate the observed effect magnitude.

- **Aggregation:** All reported AUROC means are unweighted arithmetic means across the corresponding model comparisons.

- **AUROC classification:** The categories Excellent, Good, Fair, Poor, and Failure provide descriptive interpretations of absolute AUROC values. Reversed discrimination extends the classification to values below 0.50.

- **Classification boundaries:** Shared interval boundaries are assigned to the higher category. For example, an AUROC of exactly 0.80 is classified as Good.

- **Classification of means:** The qualitative classification of an average AUROC does not imply that every individual model belongs to that category.

- **Category transitions:** A transition between AUROC categories does not constitute an independent statistical significance test. Conversely, remaining within the same category does not imply the absence of a statistically significant change.

- **Practical relevance:** Statistical significance does not necessarily imply practical relevance. No minimum effect-size threshold is applied.

- **Non-significant results:** Failure to detect a statistically significant change does not establish the absence of an effect.

- **Confidence discrimination:** AUROC evaluates the ability of confidence scores to distinguish correct from incorrect decisions. It does not directly measure accuracy or confidence calibration.

- **Chance-level discrimination:** An observed AUROC of 0.50 corresponds to chance-level discrimination. No separate significance or equivalence test against 0.50 is performed.

- **Reversed discrimination:** Observed AUROC values below 0.50 indicate that confidence tends to rank incorrect decisions above correct decisions. Statistical evidence for reversed discrimination requires a separate test against 0.50.

- **Cross-dataset comparison:** Differences between datasets and certainty levels are descriptive and are not separately tested for statistical significance.

- **Shared models:** The cross-dataset comparison restricts model selection but does not guarantee identical question samples or complete prompt-variation coverage across datasets.

- **Missing significance tests:** Comparisons without valid adjusted p-values are reported as Not tested rather than Not significant. Frequency percentages use all available comparisons as their denominator.

- **Missing values:** Missing mean values are represented by a dash.
