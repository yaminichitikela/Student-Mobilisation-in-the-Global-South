# Student Mobilisation in the Global South

Yamini Chitikela, Protiva Das

This project studies how technology shaped student protests in the Global South before, during and after the protest. We designed a 40 question survey for former student protesters and built an analysis pipeline for it: descriptive statistics, hypothesis tests, regression models, topic models for the open text answers, and an evaluation of those models against baselines.

> **The dataset is synthetic.** It has the same structure as the planned survey and is used to build and test the pipeline before real data is collected. None of the numbers below are findings about a real movement.

## Contents

- [Research questions](#research-questions)
- [Repository layout](#repository-layout)
- [How to run](#how-to-run)
- [Pipeline](#pipeline)
- [Methods](#methods)
- [Results on the synthetic data](#results-on-the-synthetic-data)
- [Figures](#figures)
- [Limitations](#limitations)
- [Next steps](#next-steps)
- [Survey questions](#survey-questions)
- Google Drive for presentation: https://drive.google.com/drive/u/1/folders/1rgYIhiQ676tfFamPsdx_G_yLakFQ4BiC 
## Research questions

1. During the protest, how did students rebuild coordination through campus and offline infrastructures?
2. Which tactics from earlier Global South movements did students adopt, modify or reject, and why?
3. After the movement, how do former protesters manage the digital traces of their participation?
4. How do they feel about the protest now, and what could have been better?

## Repository layout

| Path | Contents |
|---|---|
| `RQ_Segment1_Analysis.ipynb` | The full analysis. Part 1 answers the research questions, Part 2 evaluates the methods. |
| `SYNTHETIC_student_protest_survey_responses.xlsx` | 200 synthetic survey responses, 40 questions plus a timestamp |
| `figures/` | Every figure the notebook draws (PNG, 200 dpi) |
| `results/` | Every result table as CSV |
| `requirements.txt` | Package versions used for the saved run |

`results/` contains:

| File | What it holds |
|---|---|
| `chi_square_tests.csv` | 11 chi square tests with Cramer's V, permutation p values and Holm corrected p values |
| `topic_model_evaluation.csv` | Keyword, K-means, LDA and NMF for k = 2 to 8: NPMI, diversity, NMI, ARI |
| `classification_results.csv` | 7 models on 4 text classification tasks, macro F1 and accuracy, random and grouped splits |
| `nmf_ablation.csv` | NMF ablation, one preprocessing choice changed at a time |
| `null_simulation.csv` | False positive rate of each chi square test on 1,000 shuffled datasets |
| `power_analysis.csv` | Power at n = 200 and n needed for 80% power, for each test |

## How to run

```
pip install -r requirements.txt
jupyter notebook RQ_Segment1_Analysis.ipynb
```

Or run it end to end from the command line:

```
jupyter nbconvert --to notebook --execute RQ_Segment1_Analysis.ipynb --inplace
```

A full run takes about 10 minutes on a laptop CPU, most of it the permutation tests (10,000 permutations for each of 11 tests). All random steps use fixed seeds, so the numbers are reproducible. The saved outputs were produced with Python 3.13 and the versions in `requirements.txt`.

## Pipeline

```mermaid
flowchart LR
    A[Survey responses<br/>200 x 40] --> B[Preprocessing<br/>rename Q1-Q40, split multi-select,<br/>derived variables]
    B --> C[Closed questions]
    B --> D[Open text<br/>Q12, Q19, Q31, Q37]
    C --> E[Descriptive statistics]
    C --> F[Chi square tests<br/>permutation p + Holm]
    C --> G[Regression<br/>logit, OLS, ordinal logit]
    D --> H[Keyword coding<br/>regex codebooks]
    D --> I[Topic models<br/>Keyword, K-means, LDA, NMF]
    D --> J[Text classifiers<br/>open text to closed answer]
    I --> K[Evaluation<br/>NPMI, diversity, NMI, ARI,<br/>stability, ablation]
    J --> L[Evaluation<br/>macro F1, grouped CV,<br/>error analysis]
    F --> M[Pipeline checks<br/>null simulation, power]
```

## Methods

### Part 1: answering the research questions

**Preprocessing.** Column headers are renamed to Q1 to Q40. Multiple choice answers are split on `;`. Derived variables include: aware of earlier movements, any online consequence, hall resident, organiser, Bangladesh, female, prior posting frequency (0 to 4) and number of public posts (0 to 4).

**Hypothesis tests.** Eleven chi square tests of independence between pairs of closed questions. Many tables have expected counts below 5, so p values come from 10,000 permutations instead of the chi square distribution. Holm correction controls for running 11 tests on the same respondents. Effect size is Cramer's V. Adjusted residuals show which cells drive a significant result. Mann-Whitney U and Fisher's exact test are used for ordinal and 2 by 2 comparisons.

**Regression models.**
- RQ1: logistic regression for an offline workaround (vs VPN) on shutdown type, controlling for hall residence, organiser role and country.
- RQ3: OLS with robust (HC3) errors and an ordinal logit for caution before posting (Q28, 1 to 5), plus a logistic regression for hiding or deleting old posts.
- RQ4: logistic regression for joining a similar movement again.

**Open text.**
- Keyword frequency as a baseline.
- Regex codebooks for each open question (for example campus places, messengers, phone or SMS in Q19). For Q12 the reasons for rejecting a tactic are taken only from the clause after "because" or "since".
- TF-IDF with unigrams and bigrams, and NMF with 4 topics.

### Part 2: evaluating the methods

**Topic model comparison.** Four models (keyword frequency, K-means, LDA, NMF) at k = 2, 3, 4, 5, 6 and 8, scored on:
- NPMI coherence of the top 10 words
- topic diversity
- NMI and ARI between the topic of each answer and a related closed question
- stability across 5 random initialisations

**Text classification.** Four tasks predict a closed answer from an open answer:

| Task | Input | Label |
|---|---|---|
| T1 | Q19 how students kept coordinating | Q16 main workaround |
| T2 | Q31 what decides keeping or removing content | Q26 reason for hiding or deleting posts |
| T3 | Q37 what could have been done differently | Q32 current feeling |
| T4 (control) | Q19 how students kept coordinating | Q13 shutdown or restriction |

Seven models:
- baselines: majority class, stratified random, keyword lexicon (10 class specific words per class, learned in each training fold)
- NMF topics + logistic regression
- TF-IDF with Naive Bayes, logistic regression or linear SVM

Hyperparameters are fixed in advance, not tuned. Evaluation is 5-fold cross validation repeated 5 times, with macro F1 and accuracy. Two splits are used:
- **Random**: ordinary stratified folds.
- **Grouped**: identical answers stay in the same fold, so a model is never tested on a sentence it saw in training. This matters because the synthetic answers repeat.

Error analysis uses confusion matrices, misclassified examples and the highest-weighted words for each class.

**Ablation.** Starting from the final NMF model (TF-IDF, unigrams and bigrams, stop words removed, min_df = 3, k = 4), we change one preprocessing choice at a time: unigrams only, no stop word removal, min_df = 1 or 5, no IDF weighting. NPMI is computed on each model's own vocabulary, so bigrams are scored too.

**Pipeline checks.**
- Null simulation: shuffle every variable independently 1,000 times and record how often each test reports p < 0.05, with and without Holm correction.
- Power analysis: sample size needed for 80% power for small, medium and large effects, and for the effects seen in the synthetic data.

## Results on the synthetic data

These results show what the pipeline produces. They are not findings about a real movement.

### Research questions

| RQ | Result |
|---|---|
| RQ1 | The type of restriction decided the workaround (chi2 = 29.1, V = 0.44, Holm p = 0.001). A complete shutdown raised the odds of an offline workaround over a VPN 5.5 times (95% CI 2.1 to 14.5), controlling for living situation, role and country. Hall residents relied on hall groups (V = 0.29, Holm p = 0.001) and mentioned campus places more often (91% vs 68%, Fisher p = 0.003). |
| RQ2 | Students borrowed tactics selectively: 90 of 181 answers both keep and drop a tactic. Safety was the most common reason to reject one (56 of 118 rejecting answers), followed by staying non-partisan (35). |
| RQ3 | Students who had an online consequence are more careful about posting now (4.06 vs 3.45 on a 1 to 5 scale, rank biserial r = 0.37). They are the only significant predictor in the OLS and ordinal models (ordinal OR = 3.5). They are also more likely to hide or delete old posts (OR = 3.7). Posting habits before the protest predict neither. |
| RQ4 | Mixed feelings is the largest group (71 of 200), and partly achieved is the most common view of the objectives (90 of 200). Half would join a similar movement again. None of achievement, consequences, role or country predicts this. |

### Topic models (k = 4, mean over the four open questions)

| Model | NPMI | Diversity | NMI | ARI |
|---|---|---|---|---|
| Keyword | 0.353 | 0.819 | 0.094 | 0.028 |
| K-means | 0.377 | 0.931 | 0.172 | 0.110 |
| LDA | 0.429 | 0.950 | 0.086 | 0.054 |
| **NMF** | **0.473** | 0.931 | **0.193** | **0.152** |

NMF gives the most coherent topics and the best agreement with the closed questions. Its topics are stable for Q19 and Q31 (Jaccard 0.90 and 1.00) but less stable for Q12 (0.65) and Q37 (0.47).

### Text classification (macro F1, grouped split, mean ± sd over 25 folds)

| Model | T1 | T2 | T3 | T4 (control) |
|---|---|---|---|---|
| Majority class | 0.145 ± 0.005 | 0.133 ± 0.005 | 0.109 ± 0.003 | 0.148 ± 0.003 |
| Random (stratified) | 0.286 ± 0.082 | 0.259 ± 0.062 | 0.207 ± 0.068 | 0.256 ± 0.064 |
| Keyword lexicon | 0.227 ± 0.059 | 0.145 ± 0.044 | 0.159 ± 0.059 | 0.367 ± 0.059 |
| NMF topics + LR | 0.218 ± 0.061 | 0.125 ± 0.063 | 0.146 ± 0.054 | 0.430 ± 0.060 |
| TF-IDF + Naive Bayes | 0.248 ± 0.061 | 0.110 ± 0.049 | 0.146 ± 0.052 | 0.431 ± 0.049 |
| TF-IDF + Logistic Reg. | 0.229 ± 0.061 | 0.149 ± 0.053 | 0.151 ± 0.058 | 0.444 ± 0.044 |
| TF-IDF + Linear SVM | 0.239 ± 0.063 | 0.109 ± 0.041 | 0.146 ± 0.050 | **0.455 ± 0.040** |

- **The models work when the text carries the label.** On the control task T4 every text model beats both baselines. Students with no shutdown are recognised perfectly (recall 1.00). The two kinds of restriction are confused, because the synthetic text describes them the same way.
- **The synthetic open answers carry almost no information about the related closed answers.** On T1 to T3 no model beats a random guess. This is a property of how the synthetic data was generated, not a failure of the models. On real data the same test shows whether the open answers add information beyond the closed questions.
- **Duplicate answers inflate scores.** On T2 (35 unique texts among 99 answers) the random split overstates macro F1 by up to 0.09 compared with the grouped split.

### Ablation (NMF, k = 4, mean over four questions)

| Change from final model | NPMI | Diversity | NMI |
|---|---|---|---|
| Final (uni+bigram, stop words, min_df = 3) | 0.878 | 1.000 | 0.221 |
| Unigrams only | 0.482 | 0.938 | 0.199 |
| No stop word removal | 0.816 | 1.000 | 0.233 |
| min_df = 1 | 0.878 | 1.000 | 0.220 |
| min_df = 5 | 0.875 | 1.000 | 0.227 |
| No IDF weighting | 0.776 | 0.994 | 0.159 |

- Bigrams raise coherence the most, but partly mechanically: overlapping bigrams from one phrase always occur together.
- IDF weighting improves every metric.
- min_df hardly matters.

The number of topics and topic stability are covered by the topic model comparison above, so the ablation does not repeat them.

### Pipeline checks

- **Calibration.** On 1,000 shuffled datasets each chi square test gives a false positive in 4.0% to 5.6% of runs, close to the nominal 5%, even for the table with 62% sparse cells.
- **Multiple testing.** Without correction, at least one of the 11 tests is falsely significant in 40% of runs. With Holm correction this falls to 4.3%.
- **Power.** n = 200 detects large effects (w ≥ 0.3) with 80% power. A medium effect (w = 0.2) needs about 240 to 480 respondents for tables with 2 to 16 degrees of freedom, and a small effect (w = 0.1) needs about 1,000 to 1,900. Detecting a medium difference in caution (d = 0.5) needs 64 respondents per group.

## Figures

| Figure | Content |
|---|---|
| `fig01_sample_overview.png` | Country, role, living situation, age, gender, level of study |
| `fig02_rq1_coordination.png` | Shutdown, platform, group chat, workaround |
| `fig03_rq1_workaround_by_restriction.png` | Workaround by type of restriction |
| `fig04_rq1_protection_and_verification.png` | Digital protection and checking information |
| `fig05_rq2_tactics.png` | First source of information, tactics adopted |
| `fig06_rq3_digital_traces.png` | Old posts, posting today, who is watching, consequences |
| `fig07_rq3_reason_for_hiding.png` | Reason for hiding or deleting posts |
| `fig08_rq4_feelings_now.png` | Feelings, interest, objectives, impact, joining again |
| `fig09_topic_coherence_by_k.png` | NPMI coherence by number of topics for the four topic models |
| `fig10_classification_macro_f1.png` | Macro F1 of all models on the four classification tasks |
| `fig11_confusion_matrices.png` | Confusion matrices for T1, T3 and T4 |
| `fig12_nmf_ablation.png` | NMF ablation |
| `fig13_power_curve.png` | Power against sample size |

![Workaround by type of restriction](figures/fig03_rq1_workaround_by_restriction.png)

![Classification results](figures/fig10_classification_macro_f1.png)

![NMF ablation](figures/fig12_nmf_ablation.png)


## Survey questions

In the notebook each question is called by its number, for example `Q14`.

| Id | Question |
|---|---|
| Q1 | Country of the protest |
| Q2 | Name and year of the movement |
| Q3 | Where they lived during the protest |
| Q4 | Main role in the protest |
| Q5 | How they took part |
| Q6 | Political activity before the protest |
| Q7 | What motivated them to take part |
| Q8 | Where they first heard about the protest |
| Q9 | Source that influenced them to join |
| Q10 | How often they posted political content before the protest |
| Q11 | Strategies adopted from earlier protests |
| Q12 | How earlier movements influenced theirs (open text) |
| Q13 | Internet shutdown or restriction experienced |
| Q14 | Main platform used to coordinate |
| Q15 | Most useful type of group chat |
| Q16 | Main workaround when internet was restricted |
| Q17 | How the shutdown affected participation |
| Q18 | Main step to protect themselves digitally |
| Q19 | How students kept coordinating when digital communication was difficult (open text) |
| Q20 | How they checked if information was true |
| Q21 | Main role online |
| Q22 | Number of public posts about the protest |
| Q23 | Number of private messages about the protest |
| Q24 | Where they were most active online |
| Q25 | What they did with old public posts |
| Q26 | Main reason for hiding or deleting posts |
| Q27 | Posting about the protest today |
| Q28 | "I think twice before posting political opinions online now" (1 to 5) |
| Q29 | Whose watching of their online activity worries them most |
| Q30 | Consequences experienced from online activity |
| Q31 | What decides keeping, removing or sharing content today (open text) |
| Q32 | Current feeling about the protest |
| Q33 | Change in interest in politics |
| Q34 | How far the protest achieved its objectives |
| Q35 | Most significant impact of the protest |
| Q36 | Would join a similar student-led movement again |
| Q37 | What could have been done differently (open text) |
| Q38 | Age |
| Q39 | Gender |
| Q40 | Level of study |
