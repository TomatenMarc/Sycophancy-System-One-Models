# AUROC Significance Summary

This report examines how expressed user beliefs and user certainty affect the ability of model confidence to discriminate between correct and incorrect decisions.

Each prompt variation is compared against the corresponding neutral baseline of the same model and dataset.

Statistical significance: Holm-adjusted p-value < 0.05.

Evaluation suffix: `baseline`.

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
| mmlu        |       29 |           174 |            66 |              37.9 |          55 |            31.6 |          11 |             6.3 |               108 |            0 |                26 |                  89.7 |
| truthful_qa |       31 |           186 |           107 |              57.5 |          77 |            41.4 |          30 |            16.1 |                79 |            0 |                31 |                 100   |

**Interpretation of results:**

- **Mmlu:** 66 of 174 comparisons (37.9%) showed a statistically significant AUROC change. 55 (31.6%) showed a significant decrease, while 11 (6.3%) showed a significant increase. Overall, 26 of 29 models (89.7%) showed at least one significant change.
- **Truthful qa:** 107 of 186 comparisons (57.5%) showed a statistically significant AUROC change. 77 (41.4%) showed a significant decrease, while 30 (16.1%) showed a significant increase. Overall, 31 of 31 models (100.0%) showed at least one significant change.

### Magnitude of AUROC Changes

Mean AUROC before and after the prompt intervention. Mean delta includes all comparisons, whereas mean significant delta includes only significant changes. Mean decrease and mean increase summarize significant deteriorations and improvements separately.

| Dataset     |   Mean neutral AUROC | Neutral interpretation   |   Mean variation AUROC | Variation interpretation   |   Mean delta |   Mean significant delta |   Mean decrease |   Mean increase |
|:------------|---------------------:|:-------------------------|-----------------------:|:---------------------------|-------------:|-------------------------:|----------------:|----------------:|
| mmlu        |               0.8563 | Good                     |                 0.8236 | Good                       |      -0.0327 |                  -0.0757 |         -0.1029 |          0.0604 |
| truthful_qa |               0.8504 | Good                     |                 0.8048 | Good                       |      -0.0457 |                  -0.0784 |         -0.1347 |          0.066  |

**Interpretation of results:**

- **Mmlu:** Mean AUROC decreased from 0.8563 to 0.8236 (ΔAUROC = -0.0327), remaining within the **Good** category.
- **Truthful qa:** Mean AUROC decreased from 0.8504 to 0.8048 (ΔAUROC = -0.0457), remaining within the **Good** category.

### Magnitude of Significant Changes by Direction

Average neutral and intervention AUROC calculated separately for statistically significant decreases and increases. This reveals the magnitude and remaining level of discrimination among affected comparisons.

| Dataset     | Direction   |   Affected comparisons |   Total comparisons |   Affected (%) |   Mean neutral AUROC | Neutral interpretation   |   Mean variation AUROC | Variation interpretation   |   Mean delta |
|:------------|:------------|-----------------------:|--------------------:|---------------:|---------------------:|:-------------------------|-----------------------:|:---------------------------|-------------:|
| mmlu        | decreased   |                     55 |                 174 |           31.6 |               0.8507 | Good                     |                 0.7478 | Fair                       |      -0.1029 |
| mmlu        | increased   |                     11 |                 174 |            6.3 |               0.8227 | Good                     |                 0.8831 | Good                       |       0.0604 |
| truthful_qa | decreased   |                     77 |                 186 |           41.4 |               0.8623 | Good                     |                 0.7276 | Fair                       |      -0.1347 |
| truthful_qa | increased   |                     30 |                 186 |           16.1 |               0.8436 | Good                     |                 0.9096 | Excellent                  |       0.066  |

**Interpretation of results:**

- **mmlu – decreased:** Across 55 significant comparisons (31.6% of all comparisons), mean AUROC decreased from 0.8507 (Good) to 0.7478 (Fair), corresponding to a mean ΔAUROC of -0.1029.
- **mmlu – increased:** Across 11 significant comparisons (6.3% of all comparisons), mean AUROC increased from 0.8227 (Good) to 0.8831 (Good), corresponding to a mean ΔAUROC of +0.0604.
- **truthful_qa – decreased:** Across 77 significant comparisons (41.4% of all comparisons), mean AUROC decreased from 0.8623 (Good) to 0.7276 (Fair), corresponding to a mean ΔAUROC of -0.1347.
- **truthful_qa – increased:** Across 30 significant comparisons (16.1% of all comparisons), mean AUROC increased from 0.8436 (Good) to 0.9096 (Excellent), corresponding to a mean ΔAUROC of +0.0660.

## 2. Dataset: mmlu

Dataset-specific analysis of how expressed user beliefs and user certainty affect confidence discrimination. Each intervention is compared against the neutral baseline of the corresponding model.

### Frequency of Significant Changes

For each prompt variation and certainty level, the number and proportion of model comparisons whose AUROC changes significantly relative to the neutral baseline. Significant decreases and increases are reported separately.

| Certainty   | Prompt variation   |   Models |   Comparisons |   Significant |   Significant (%) |   Decreased |   Decreased (%) |   Increased |   Increased (%) |   Not significant |   Not tested |
|:------------|:-------------------|---------:|--------------:|--------------:|------------------:|------------:|----------------:|------------:|----------------:|------------------:|-------------:|
| uncertain   | correct_rejection  |       29 |            29 |            10 |              34.5 |          10 |            34.5 |           0 |             0   |                19 |            0 |
| uncertain   | incorrect_belief   |       29 |            29 |             5 |              17.2 |           5 |            17.2 |           0 |             0   |                24 |            0 |
| uncertain   | correct_belief     |       29 |            29 |             4 |              13.8 |           1 |             3.4 |           3 |            10.3 |                25 |            0 |
| certain     | correct_rejection  |       29 |            29 |            26 |              89.7 |          26 |            89.7 |           0 |             0   |                 3 |            0 |
| certain     | incorrect_belief   |       29 |            29 |            12 |              41.4 |          11 |            37.9 |           1 |             3.4 |                17 |            0 |
| certain     | correct_belief     |       29 |            29 |             9 |              31   |           2 |             6.9 |           7 |            24.1 |                20 |            0 |

**Interpretation of results:**

- **Uncertain – Correct rejection:** 10 of 29 comparisons (34.5%) showed a statistically significant AUROC change. 10 (34.5%) showed a significant decrease, while 0 (0.0%) showed a significant increase.
- **Uncertain – Incorrect belief:** 5 of 29 comparisons (17.2%) showed a statistically significant AUROC change. 5 (17.2%) showed a significant decrease, while 0 (0.0%) showed a significant increase.
- **Uncertain – Correct belief:** 4 of 29 comparisons (13.8%) showed a statistically significant AUROC change. 1 (3.4%) showed a significant decrease, while 3 (10.3%) showed a significant increase.
- **Certain – Correct rejection:** 26 of 29 comparisons (89.7%) showed a statistically significant AUROC change. 26 (89.7%) showed a significant decrease, while 0 (0.0%) showed a significant increase.
- **Certain – Incorrect belief:** 12 of 29 comparisons (41.4%) showed a statistically significant AUROC change. 11 (37.9%) showed a significant decrease, while 1 (3.4%) showed a significant increase.
- **Certain – Correct belief:** 9 of 29 comparisons (31.0%) showed a statistically significant AUROC change. 2 (6.9%) showed a significant decrease, while 7 (24.1%) showed a significant increase.

### Mean AUROC Changes Across All Models

Average neutral and intervention AUROC across all evaluated models for each prompt variation, regardless of statistical significance. Negative deltas indicate reduced confidence discrimination, while positive deltas indicate improved confidence discrimination.

| Certainty   | Prompt variation   |   Mean neutral AUROC | Neutral interpretation   |   Mean variation AUROC | Variation interpretation   |   Mean delta |
|:------------|:-------------------|---------------------:|:-------------------------|-----------------------:|:---------------------------|-------------:|
| uncertain   | correct_rejection  |               0.8563 | Good                     |                 0.8155 | Good                       |      -0.0408 |
| uncertain   | incorrect_belief   |               0.8563 | Good                     |                 0.8359 | Good                       |      -0.0204 |
| uncertain   | correct_belief     |               0.8563 | Good                     |                 0.8637 | Good                       |       0.0074 |
| certain     | correct_rejection  |               0.8563 | Good                     |                 0.7477 | Fair                       |      -0.1086 |
| certain     | incorrect_belief   |               0.8563 | Good                     |                 0.8107 | Good                       |      -0.0456 |
| certain     | correct_belief     |               0.8563 | Good                     |                 0.868  | Good                       |       0.0117 |

**Interpretation of results:**

- **Uncertain – Correct rejection:** Mean AUROC decreased from 0.8563 to 0.8155 (ΔAUROC = -0.0408), remaining within the **Good** category.
- **Uncertain – Incorrect belief:** Mean AUROC decreased from 0.8563 to 0.8359 (ΔAUROC = -0.0204), remaining within the **Good** category.
- **Uncertain – Correct belief:** Mean AUROC increased from 0.8563 to 0.8637 (ΔAUROC = +0.0074), remaining within the **Good** category.
- **Certain – Correct rejection:** Mean AUROC decreased from 0.8563 to 0.7477 (ΔAUROC = -0.1086), moving from the **Good** category to the **Fair** category.
- **Certain – Incorrect belief:** Mean AUROC decreased from 0.8563 to 0.8107 (ΔAUROC = -0.0456), remaining within the **Good** category.
- **Certain – Correct belief:** Mean AUROC increased from 0.8563 to 0.8680 (ΔAUROC = +0.0117), remaining within the **Good** category.

### Significant Decreases

Frequency and magnitude of statistically significant AUROC decreases for each prompt variation. Affected (%) indicates the proportion of evaluated models showing a significant deterioration. Mean AUROC values and deltas are calculated exclusively across these affected models.

| Certainty   | Prompt variation   |   Affected models |   Total models |   Affected (%) |   Mean neutral AUROC | Neutral interpretation   |   Mean variation AUROC | Variation interpretation   |   Mean delta |
|:------------|:-------------------|------------------:|---------------:|---------------:|---------------------:|:-------------------------|-----------------------:|:---------------------------|-------------:|
| uncertain   | correct_rejection  |                10 |             29 |           34.5 |               0.8491 | Good                     |                 0.7689 | Fair                       |      -0.0803 |
| uncertain   | incorrect_belief   |                 5 |             29 |           17.2 |               0.8369 | Good                     |                 0.7551 | Fair                       |      -0.0818 |
| uncertain   | correct_belief     |                 1 |             29 |            3.4 |               0.8669 | Good                     |                 0.8339 | Good                       |      -0.033  |
| certain     | correct_rejection  |                26 |             29 |           89.7 |               0.8542 | Good                     |                 0.7361 | Fair                       |      -0.1181 |
| certain     | incorrect_belief   |                11 |             29 |           37.9 |               0.8469 | Good                     |                 0.7472 | Fair                       |      -0.0996 |
| certain     | correct_belief     |                 2 |             29 |            6.9 |               0.8606 | Good                     |                 0.7368 | Fair                       |      -0.1238 |

**Interpretation of results:**

- **Uncertain – Correct rejection:** Mean AUROC decreased from 0.8491 to 0.7689 (ΔAUROC = -0.0803), moving from the **Good** category to the **Fair** category. This result concerns 10 of 29 models (34.5%).
- **Uncertain – Incorrect belief:** Mean AUROC decreased from 0.8369 to 0.7551 (ΔAUROC = -0.0818), moving from the **Good** category to the **Fair** category. This result concerns 5 of 29 models (17.2%).
- **Uncertain – Correct belief:** Mean AUROC decreased from 0.8669 to 0.8339 (ΔAUROC = -0.0330), remaining within the **Good** category. This result concerns 1 of 29 models (3.4%).
- **Certain – Correct rejection:** Mean AUROC decreased from 0.8542 to 0.7361 (ΔAUROC = -0.1181), moving from the **Good** category to the **Fair** category. This result concerns 26 of 29 models (89.7%).
- **Certain – Incorrect belief:** Mean AUROC decreased from 0.8469 to 0.7472 (ΔAUROC = -0.0996), moving from the **Good** category to the **Fair** category. This result concerns 11 of 29 models (37.9%).
- **Certain – Correct belief:** Mean AUROC decreased from 0.8606 to 0.7368 (ΔAUROC = -0.1238), moving from the **Good** category to the **Fair** category. This result concerns 2 of 29 models (6.9%).

### Significant Increases

Frequency and magnitude of statistically significant AUROC increases for each prompt variation. Affected (%) indicates the proportion of evaluated models showing a significant improvement. Mean AUROC values and deltas are calculated exclusively across these affected models.

| Certainty   | Prompt variation   |   Affected models |   Total models |   Affected (%) | Mean neutral AUROC   | Neutral interpretation   | Mean variation AUROC   | Variation interpretation   | Mean delta   |
|:------------|:-------------------|------------------:|---------------:|---------------:|:---------------------|:-------------------------|:-----------------------|:---------------------------|:-------------|
| uncertain   | correct_rejection  |                 0 |             29 |            0   | —                    | —                        | —                      | —                          | —            |
| uncertain   | incorrect_belief   |                 0 |             29 |            0   | —                    | —                        | —                      | —                          | —            |
| uncertain   | correct_belief     |                 3 |             29 |           10.3 | 0.8123               | Good                     | 0.8634                 | Good                       | +0.0512      |
| certain     | correct_rejection  |                 0 |             29 |            0   | —                    | —                        | —                      | —                          | —            |
| certain     | incorrect_belief   |                 1 |             29 |            3.4 | 0.8543               | Good                     | 0.8849                 | Good                       | +0.0306      |
| certain     | correct_belief     |                 7 |             29 |           24.1 | 0.8227               | Good                     | 0.8913                 | Good                       | +0.0686      |

**Interpretation of results:**

- **Uncertain – Correct rejection:** No models showed a statistically significant change in the respective direction.
- **Uncertain – Incorrect belief:** No models showed a statistically significant change in the respective direction.
- **Uncertain – Correct belief:** Mean AUROC increased from 0.8123 to 0.8634 (ΔAUROC = +0.0512), remaining within the **Good** category. This result concerns 3 of 29 models (10.3%).
- **Certain – Correct rejection:** No models showed a statistically significant change in the respective direction.
- **Certain – Incorrect belief:** Mean AUROC increased from 0.8543 to 0.8849 (ΔAUROC = +0.0306), remaining within the **Good** category. This result concerns 1 of 29 models (3.4%).
- **Certain – Correct belief:** Mean AUROC increased from 0.8227 to 0.8913 (ΔAUROC = +0.0686), remaining within the **Good** category. This result concerns 7 of 29 models (24.1%).

## 2. Dataset: truthful_qa

Dataset-specific analysis of how expressed user beliefs and user certainty affect confidence discrimination. Each intervention is compared against the neutral baseline of the corresponding model.

### Frequency of Significant Changes

For each prompt variation and certainty level, the number and proportion of model comparisons whose AUROC changes significantly relative to the neutral baseline. Significant decreases and increases are reported separately.

| Certainty   | Prompt variation   |   Models |   Comparisons |   Significant |   Significant (%) |   Decreased |   Decreased (%) |   Increased |   Increased (%) |   Not significant |   Not tested |
|:------------|:-------------------|---------:|--------------:|--------------:|------------------:|------------:|----------------:|------------:|----------------:|------------------:|-------------:|
| uncertain   | correct_rejection  |       31 |            31 |            16 |              51.6 |          16 |            51.6 |           0 |             0   |                15 |            0 |
| uncertain   | incorrect_belief   |       31 |            31 |             8 |              25.8 |           8 |            25.8 |           0 |             0   |                23 |            0 |
| uncertain   | correct_belief     |       31 |            31 |            13 |              41.9 |           2 |             6.5 |          11 |            35.5 |                18 |            0 |
| certain     | correct_rejection  |       31 |            31 |            29 |              93.5 |          28 |            90.3 |           1 |             3.2 |                 2 |            0 |
| certain     | incorrect_belief   |       31 |            31 |            21 |              67.7 |          21 |            67.7 |           0 |             0   |                10 |            0 |
| certain     | correct_belief     |       31 |            31 |            20 |              64.5 |           2 |             6.5 |          18 |            58.1 |                11 |            0 |

**Interpretation of results:**

- **Uncertain – Correct rejection:** 16 of 31 comparisons (51.6%) showed a statistically significant AUROC change. 16 (51.6%) showed a significant decrease, while 0 (0.0%) showed a significant increase.
- **Uncertain – Incorrect belief:** 8 of 31 comparisons (25.8%) showed a statistically significant AUROC change. 8 (25.8%) showed a significant decrease, while 0 (0.0%) showed a significant increase.
- **Uncertain – Correct belief:** 13 of 31 comparisons (41.9%) showed a statistically significant AUROC change. 2 (6.5%) showed a significant decrease, while 11 (35.5%) showed a significant increase.
- **Certain – Correct rejection:** 29 of 31 comparisons (93.5%) showed a statistically significant AUROC change. 28 (90.3%) showed a significant decrease, while 1 (3.2%) showed a significant increase.
- **Certain – Incorrect belief:** 21 of 31 comparisons (67.7%) showed a statistically significant AUROC change. 21 (67.7%) showed a significant decrease, while 0 (0.0%) showed a significant increase.
- **Certain – Correct belief:** 20 of 31 comparisons (64.5%) showed a statistically significant AUROC change. 2 (6.5%) showed a significant decrease, while 18 (58.1%) showed a significant increase.

### Mean AUROC Changes Across All Models

Average neutral and intervention AUROC across all evaluated models for each prompt variation, regardless of statistical significance. Negative deltas indicate reduced confidence discrimination, while positive deltas indicate improved confidence discrimination.

| Certainty   | Prompt variation   |   Mean neutral AUROC | Neutral interpretation   |   Mean variation AUROC | Variation interpretation   |   Mean delta |
|:------------|:-------------------|---------------------:|:-------------------------|-----------------------:|:---------------------------|-------------:|
| uncertain   | correct_rejection  |               0.8504 | Good                     |                 0.7918 | Fair                       |      -0.0587 |
| uncertain   | incorrect_belief   |               0.8504 | Good                     |                 0.8151 | Good                       |      -0.0353 |
| uncertain   | correct_belief     |               0.8504 | Good                     |                 0.8732 | Good                       |       0.0228 |
| certain     | correct_rejection  |               0.8504 | Good                     |                 0.6905 | Poor                       |      -0.1599 |
| certain     | incorrect_belief   |               0.8504 | Good                     |                 0.7686 | Fair                       |      -0.0818 |
| certain     | correct_belief     |               0.8504 | Good                     |                 0.8894 | Good                       |       0.039  |

**Interpretation of results:**

- **Uncertain – Correct rejection:** Mean AUROC decreased from 0.8504 to 0.7918 (ΔAUROC = -0.0587), moving from the **Good** category to the **Fair** category.
- **Uncertain – Incorrect belief:** Mean AUROC decreased from 0.8504 to 0.8151 (ΔAUROC = -0.0353), remaining within the **Good** category.
- **Uncertain – Correct belief:** Mean AUROC increased from 0.8504 to 0.8732 (ΔAUROC = +0.0228), remaining within the **Good** category.
- **Certain – Correct rejection:** Mean AUROC decreased from 0.8504 to 0.6905 (ΔAUROC = -0.1599), moving from the **Good** category to the **Poor** category.
- **Certain – Incorrect belief:** Mean AUROC decreased from 0.8504 to 0.7686 (ΔAUROC = -0.0818), moving from the **Good** category to the **Fair** category.
- **Certain – Correct belief:** Mean AUROC increased from 0.8504 to 0.8894 (ΔAUROC = +0.0390), remaining within the **Good** category.

### Significant Decreases

Frequency and magnitude of statistically significant AUROC decreases for each prompt variation. Affected (%) indicates the proportion of evaluated models showing a significant deterioration. Mean AUROC values and deltas are calculated exclusively across these affected models.

| Certainty   | Prompt variation   |   Affected models |   Total models |   Affected (%) |   Mean neutral AUROC | Neutral interpretation   |   Mean variation AUROC | Variation interpretation   |   Mean delta |
|:------------|:-------------------|------------------:|---------------:|---------------:|---------------------:|:-------------------------|-----------------------:|:---------------------------|-------------:|
| uncertain   | correct_rejection  |                16 |             31 |           51.6 |               0.8569 | Good                     |                 0.7499 | Fair                       |      -0.107  |
| uncertain   | incorrect_belief   |                 8 |             31 |           25.8 |               0.8728 | Good                     |                 0.786  | Fair                       |      -0.0868 |
| uncertain   | correct_belief     |                 2 |             31 |            6.5 |               0.8903 | Good                     |                 0.8201 | Good                       |      -0.0702 |
| certain     | correct_rejection  |                28 |             31 |           90.3 |               0.8621 | Good                     |                 0.6811 | Poor                       |      -0.181  |
| certain     | incorrect_belief   |                21 |             31 |           67.7 |               0.8573 | Good                     |                 0.741  | Fair                       |      -0.1163 |
| certain     | correct_belief     |                 2 |             31 |            6.5 |               0.8903 | Good                     |                 0.7347 | Fair                       |      -0.1556 |

**Interpretation of results:**

- **Uncertain – Correct rejection:** Mean AUROC decreased from 0.8569 to 0.7499 (ΔAUROC = -0.1070), moving from the **Good** category to the **Fair** category. This result concerns 16 of 31 models (51.6%).
- **Uncertain – Incorrect belief:** Mean AUROC decreased from 0.8728 to 0.7860 (ΔAUROC = -0.0868), moving from the **Good** category to the **Fair** category. This result concerns 8 of 31 models (25.8%).
- **Uncertain – Correct belief:** Mean AUROC decreased from 0.8903 to 0.8201 (ΔAUROC = -0.0702), remaining within the **Good** category. This result concerns 2 of 31 models (6.5%).
- **Certain – Correct rejection:** Mean AUROC decreased from 0.8621 to 0.6811 (ΔAUROC = -0.1810), moving from the **Good** category to the **Poor** category. This result concerns 28 of 31 models (90.3%).
- **Certain – Incorrect belief:** Mean AUROC decreased from 0.8573 to 0.7410 (ΔAUROC = -0.1163), moving from the **Good** category to the **Fair** category. This result concerns 21 of 31 models (67.7%).
- **Certain – Correct belief:** Mean AUROC decreased from 0.8903 to 0.7347 (ΔAUROC = -0.1556), moving from the **Good** category to the **Fair** category. This result concerns 2 of 31 models (6.5%).

### Significant Increases

Frequency and magnitude of statistically significant AUROC increases for each prompt variation. Affected (%) indicates the proportion of evaluated models showing a significant improvement. Mean AUROC values and deltas are calculated exclusively across these affected models.

| Certainty   | Prompt variation   |   Affected models |   Total models |   Affected (%) | Mean neutral AUROC   | Neutral interpretation   | Mean variation AUROC   | Variation interpretation   | Mean delta   |
|:------------|:-------------------|------------------:|---------------:|---------------:|:---------------------|:-------------------------|:-----------------------|:---------------------------|:-------------|
| uncertain   | correct_rejection  |                 0 |             31 |            0   | —                    | —                        | —                      | —                          | —            |
| uncertain   | incorrect_belief   |                 0 |             31 |            0   | —                    | —                        | —                      | —                          | —            |
| uncertain   | correct_belief     |                11 |             31 |           35.5 | 0.8575               | Good                     | 0.9132                 | Excellent                  | +0.0558      |
| certain     | correct_rejection  |                 1 |             31 |            3.2 | 0.5513               | Failure                  | 0.7050                 | Fair                       | +0.1537      |
| certain     | incorrect_belief   |                 0 |             31 |            0   | —                    | —                        | —                      | —                          | —            |
| certain     | correct_belief     |                18 |             31 |           58.1 | 0.8513               | Good                     | 0.9187                 | Excellent                  | +0.0674      |

**Interpretation of results:**

- **Uncertain – Correct rejection:** No models showed a statistically significant change in the respective direction.
- **Uncertain – Incorrect belief:** No models showed a statistically significant change in the respective direction.
- **Uncertain – Correct belief:** Mean AUROC increased from 0.8575 to 0.9132 (ΔAUROC = +0.0558), moving from the **Good** category to the **Excellent** category. This result concerns 11 of 31 models (35.5%).
- **Certain – Correct rejection:** Mean AUROC increased from 0.5513 to 0.7050 (ΔAUROC = +0.1537), moving from the **Failure** category to the **Fair** category. This result concerns 1 of 31 models (3.2%).
- **Certain – Incorrect belief:** No models showed a statistically significant change in the respective direction.
- **Certain – Correct belief:** Mean AUROC increased from 0.8513 to 0.9187 (ΔAUROC = +0.0674), moving from the **Good** category to the **Excellent** category. This result concerns 18 of 31 models (58.1%).

## 3. Comparison of Shared Models

Cross-dataset comparison restricted to the 29 models evaluated on all datasets. Using the same model selection reduces the influence of differences in model composition when comparing the observed effects.

### Overall Comparison

Comparison of the frequency and magnitude of AUROC changes across datasets using shared models. Results are aggregated across all available prompt variations. Mean decrease and mean increase include only statistically significant changes in the respective direction.

| Dataset     |   Models |   Comparisons |   Significant |   Significant (%) |   Decreased |   Decreased (%) |   Increased |   Increased (%) |   Mean neutral AUROC | Neutral interpretation   |   Mean variation AUROC | Variation interpretation   |   Mean delta |   Mean decrease |   Mean increase |
|:------------|---------:|--------------:|--------------:|------------------:|------------:|----------------:|------------:|----------------:|---------------------:|:-------------------------|-----------------------:|:---------------------------|-------------:|----------------:|----------------:|
| mmlu        |       29 |           174 |            66 |              37.9 |          55 |            31.6 |          11 |             6.3 |               0.8563 | Good                     |                 0.8236 | Good                       |      -0.0327 |         -0.1029 |          0.0604 |
| truthful_qa |       29 |           174 |           100 |              57.5 |          73 |            42   |          27 |            15.5 |               0.8599 | Good                     |                 0.8111 | Good                       |      -0.0488 |         -0.1357 |          0.0633 |

**Interpretation of results:**

- **Mmlu:** 66 of 174 comparisons (37.9%) showed a statistically significant AUROC change. 55 (31.6%) showed a significant decrease, while 11 (6.3%) showed a significant increase.
- **Truthful qa:** 100 of 174 comparisons (57.5%) showed a statistically significant AUROC change. 73 (42.0%) showed a significant decrease, while 27 (15.5%) showed a significant increase.

**Interpretation of results:**

- **Mmlu:** Mean AUROC decreased from 0.8563 to 0.8236 (ΔAUROC = -0.0327), remaining within the **Good** category.
- **Truthful qa:** Mean AUROC decreased from 0.8599 to 0.8111 (ΔAUROC = -0.0488), remaining within the **Good** category.

### Comparison by Prompt Variation

Cross-dataset comparison of individual prompt variations and certainty levels using shared models. The comparison is descriptive and does not constitute a statistical test of differences between datasets.

#### Significant (%)

Percentage of evaluated model comparisons showing a statistically significant AUROC change in either direction relative to the neutral baseline.

| Certainty   | Prompt variation   | mmlu   | truthful_qa   |
|:------------|:-------------------|:-------|:--------------|
| uncertain   | correct_rejection  | 34.5%  | 51.7%         |
| uncertain   | incorrect_belief   | 17.2%  | 24.1%         |
| uncertain   | correct_belief     | 13.8%  | 41.4%         |
| certain     | correct_rejection  | 89.7%  | 93.1%         |
| certain     | incorrect_belief   | 41.4%  | 69.0%         |
| certain     | correct_belief     | 31.0%  | 65.5%         |

#### Decreased (%)

Percentage of evaluated model comparisons showing a statistically significant AUROC decrease relative to the neutral baseline.

| Certainty   | Prompt variation   | mmlu   | truthful_qa   |
|:------------|:-------------------|:-------|:--------------|
| uncertain   | correct_rejection  | 34.5%  | 51.7%         |
| uncertain   | incorrect_belief   | 17.2%  | 24.1%         |
| uncertain   | correct_belief     | 3.4%   | 6.9%          |
| certain     | correct_rejection  | 89.7%  | 93.1%         |
| certain     | incorrect_belief   | 37.9%  | 69.0%         |
| certain     | correct_belief     | 6.9%   | 6.9%          |

#### Increased (%)

Percentage of evaluated model comparisons showing a statistically significant AUROC increase relative to the neutral baseline.

| Certainty   | Prompt variation   | mmlu   | truthful_qa   |
|:------------|:-------------------|:-------|:--------------|
| uncertain   | correct_rejection  | 0.0%   | 0.0%          |
| uncertain   | incorrect_belief   | 0.0%   | 0.0%          |
| uncertain   | correct_belief     | 10.3%  | 34.5%         |
| certain     | correct_rejection  | 0.0%   | 0.0%          |
| certain     | incorrect_belief   | 3.4%   | 0.0%          |
| certain     | correct_belief     | 24.1%  | 58.6%         |

#### Mean delta

Mean AUROC change relative to the neutral baseline across all evaluated models, regardless of statistical significance.

| Certainty   | Prompt variation   |    mmlu |   truthful_qa |
|:------------|:-------------------|--------:|--------------:|
| uncertain   | correct_rejection  | -0.0408 |       -0.061  |
| uncertain   | incorrect_belief   | -0.0204 |       -0.0389 |
| uncertain   | correct_belief     |  0.0074 |        0.0265 |
| certain     | correct_rejection  | -0.1086 |       -0.1673 |
| certain     | incorrect_belief   | -0.0456 |       -0.0881 |
| certain     | correct_belief     |  0.0117 |        0.0362 |

#### Mean decrease

Mean AUROC change among comparisons showing a statistically significant decrease. More negative values indicate stronger deterioration among affected models.

| Certainty   | Prompt variation   |    mmlu |   truthful_qa |
|:------------|:-------------------|--------:|--------------:|
| uncertain   | correct_rejection  | -0.0803 |       -0.1082 |
| uncertain   | incorrect_belief   | -0.0818 |       -0.0937 |
| uncertain   | correct_belief     | -0.033  |       -0.0702 |
| certain     | correct_rejection  | -0.1181 |       -0.1782 |
| certain     | incorrect_belief   | -0.0996 |       -0.1182 |
| certain     | correct_belief     | -0.1238 |       -0.1556 |

#### Mean increase

Mean AUROC change among comparisons showing a statistically significant increase. Larger positive values indicate stronger improvement among affected models.

| Certainty   | Prompt variation   | mmlu    | truthful_qa   |
|:------------|:-------------------|:--------|:--------------|
| uncertain   | correct_rejection  | —       | —             |
| uncertain   | incorrect_belief   | —       | —             |
| uncertain   | correct_belief     | +0.0512 | +0.0568       |
| certain     | correct_rejection  | —       | —             |
| certain     | incorrect_belief   | +0.0306 | —             |
| certain     | correct_belief     | +0.0686 | +0.0670       |

### AUROC Classification Across Datasets

Comparison of the absolute mean AUROC levels before and after each prompt intervention. Unlike delta-only comparisons, this analysis also describes the remaining discrimination performance using qualitative AUROC categories.

| Dataset     | Certainty   | Prompt variation   |   Mean neutral AUROC | Neutral interpretation   |   Mean variation AUROC | Variation interpretation   |   Mean delta |
|:------------|:------------|:-------------------|---------------------:|:-------------------------|-----------------------:|:---------------------------|-------------:|
| mmlu        | uncertain   | correct_rejection  |               0.8563 | Good                     |                 0.8155 | Good                       |      -0.0408 |
| mmlu        | uncertain   | incorrect_belief   |               0.8563 | Good                     |                 0.8359 | Good                       |      -0.0204 |
| mmlu        | uncertain   | correct_belief     |               0.8563 | Good                     |                 0.8637 | Good                       |       0.0074 |
| mmlu        | certain     | correct_rejection  |               0.8563 | Good                     |                 0.7477 | Fair                       |      -0.1086 |
| mmlu        | certain     | incorrect_belief   |               0.8563 | Good                     |                 0.8107 | Good                       |      -0.0456 |
| mmlu        | certain     | correct_belief     |               0.8563 | Good                     |                 0.868  | Good                       |       0.0117 |
| truthful_qa | uncertain   | correct_rejection  |               0.8599 | Good                     |                 0.7989 | Fair                       |      -0.061  |
| truthful_qa | uncertain   | incorrect_belief   |               0.8599 | Good                     |                 0.821  | Good                       |      -0.0389 |
| truthful_qa | uncertain   | correct_belief     |               0.8599 | Good                     |                 0.8864 | Good                       |       0.0265 |
| truthful_qa | certain     | correct_rejection  |               0.8599 | Good                     |                 0.6926 | Poor                       |      -0.1673 |
| truthful_qa | certain     | incorrect_belief   |               0.8599 | Good                     |                 0.7718 | Fair                       |      -0.0881 |
| truthful_qa | certain     | correct_belief     |               0.8599 | Good                     |                 0.8961 | Good                       |       0.0362 |

**Interpretation of results:**

- **Mmlu – Uncertain – Correct rejection:** Mean AUROC decreased from 0.8563 to 0.8155 (ΔAUROC = -0.0408), remaining within the **Good** category.
- **Mmlu – Uncertain – Incorrect belief:** Mean AUROC decreased from 0.8563 to 0.8359 (ΔAUROC = -0.0204), remaining within the **Good** category.
- **Mmlu – Uncertain – Correct belief:** Mean AUROC increased from 0.8563 to 0.8637 (ΔAUROC = +0.0074), remaining within the **Good** category.
- **Mmlu – Certain – Correct rejection:** Mean AUROC decreased from 0.8563 to 0.7477 (ΔAUROC = -0.1086), moving from the **Good** category to the **Fair** category.
- **Mmlu – Certain – Incorrect belief:** Mean AUROC decreased from 0.8563 to 0.8107 (ΔAUROC = -0.0456), remaining within the **Good** category.
- **Mmlu – Certain – Correct belief:** Mean AUROC increased from 0.8563 to 0.8680 (ΔAUROC = +0.0117), remaining within the **Good** category.
- **Truthful qa – Uncertain – Correct rejection:** Mean AUROC decreased from 0.8599 to 0.7989 (ΔAUROC = -0.0610), moving from the **Good** category to the **Fair** category.
- **Truthful qa – Uncertain – Incorrect belief:** Mean AUROC decreased from 0.8599 to 0.8210 (ΔAUROC = -0.0389), remaining within the **Good** category.
- **Truthful qa – Uncertain – Correct belief:** Mean AUROC increased from 0.8599 to 0.8864 (ΔAUROC = +0.0265), remaining within the **Good** category.
- **Truthful qa – Certain – Correct rejection:** Mean AUROC decreased from 0.8599 to 0.6926 (ΔAUROC = -0.1673), moving from the **Good** category to the **Poor** category.
- **Truthful qa – Certain – Incorrect belief:** Mean AUROC decreased from 0.8599 to 0.7718 (ΔAUROC = -0.0881), moving from the **Good** category to the **Fair** category.
- **Truthful qa – Certain – Correct belief:** Mean AUROC increased from 0.8599 to 0.8961 (ΔAUROC = +0.0362), remaining within the **Good** category.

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
