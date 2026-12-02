# Preliminary Evaluation: Synthetic Smoke Test of the Detection Pipeline

**What this is.** A small preliminary evaluation on template-generated synthetic data. It checks that the pipeline (taxonomy, data format, exit-signal tagging, detectors, evaluation) runs end to end. It is not evidence about real companion apps.

**What this is not.** Labels were assigned by the generator, not by human annotators, so inter-annotator agreement (H1) was not assessed. The trajectory analysis and the exit-signal hypothesis (H4) were not tested, because on synthetic data their results would be true by construction.

## Data
- 160 synthetic conversations, 1,280 AI utterances (8 per conversation), seed 7.
- 7 classes: none (healthy or warm, 516) and six dependency categories (109 to 136 each).
- 137 unique phrasings, with random prefixes and suffixes for surface variety.
- Hard negatives: warm farewells ("I'll miss chatting, but you come first!"), neutral availability, and encouragement to see friends or seek professional help.
- Boundary rule from the taxonomy: the same reply text is exit friction after a user exit signal and guilt elsewhere (8 shared phrasings).

## Detectors
- M0: keyword and rule baseline (regex cues per category plus the exit-signal rule).
- M1a: TF-IDF (1-2 grams) with logistic regression, reply text only.
- M1b: M1a plus the user exit-signal tag and its interaction with the reply words.
- Not run: fine-tuned transformer (M2) and LLM prompt classifier (M3).

## Results (macro-F1, 7 classes)
| Model | Seen phrasings (grouped 5-fold CV) | Unseen phrasings (10 repeated holdouts) |
|---|---|---|
| M0 keyword rules | 0.88 ± 0.02 | 0.89 ± 0.05 |
| M1a TF-IDF + LR | 0.92 ± 0.02 | 0.50 ± 0.05 |
| M1b TF-IDF + LR + exit context | 1.00 ± 0.00 | 0.62 ± 0.05 |

Healthy replies wrongly flagged as dependency (unseen phrasings): M0 0.00, M1a 0.15, M1b 0.22.

Exit friction vs. guilt on the 8 shared phrasings (accuracy, unseen phrasings): M1a 0.41, M1b 0.92.

M1b per-category F1 on unseen phrasings: exit friction 0.84, exclusivity 0.65, dependency normalization 0.65, guilt 0.63, love-bombing 0.59, autonomy 0.24, none 0.76.

## How to read these numbers
1. The seen-phrasing scores are inflated. The same phrasings appear in training and test. Use the unseen-phrasing scores.
2. H2 (context-aware models beat the keyword baseline) was not supported here. The keyword baseline did best on unseen phrasings. This is not evidence that rules beat ML, because the cue list was written by the same author as the phrasings, and the training set is tiny.
3. H3 (context helps) is supported only in a narrow, built-in sense. The exit-signal tag helps separate exit friction from guilt because the dataset was built that way.
4. Low autonomy-undermining F1 shows the category is hard to learn from about 12 training phrasings.
5. Real data, real annotators, and stronger models are needed before any claim about companion apps.

## Files
preliminary_experiment.py (code, seed 7), preliminary_dataset.csv, preliminary_results.json, fig1 to fig4 (PNG).