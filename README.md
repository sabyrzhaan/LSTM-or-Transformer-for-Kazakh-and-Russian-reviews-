# Kazakh/Russian Review Classification Dataset (2GIS)

A small hand-checked dataset of Kazakh, Russian and mixed-language customer reviews of places in Almaty and Shymkent, labelled by the main complaint. Built for the CSCI1409 Deep Learning final project (Option C): an LSTM trained from scratch vs. a fine-tuned multilingual Transformer.

## Files

| File | Rows | Purpose |
|---|---|---|
| `train.csv` | 414 | training |
| `val.csv` | 80 | model selection, early stopping, hyperparameters |
| `test.csv` | 176 | **final evaluation only. Frozen: never edited after the first commit.** |
| `check_leakage.py` | | checks for author and text overlap between splits |

Columns: `id`, `text`, `language` (`kk` / `ru` / `mixed`), `label`, `place_type`, `city`, `split`.

## Labels (one label per review: the main complaint)

| Label | Rule |
|---|---|
| `positive` | The customer is satisfied; no complaint. |
| `staff` | Rudeness, ignoring the customer, incompetence, deception by staff. |
| `quality` | Quality of the product, service or facility; equipment, failed treatments, missing assortment, unfinished facilities. |
| `price` | Price complaints, bonus or discount problems, no discounts for disabled people or large families. |
| `wait_org` | Queues, delays, dirt, noise, rules, opening hours, cash-only payment, closed paths or toilets, booking problems, traffic or parking. |

The rules were fixed before labelling. Reviews with several complaints get the main one. Reviews with no stated reason, emoji-only, English-only, unclear, duplicated or written by staff were skipped.

Language rule: `kk` = Kazakh (isolated Russian loanwords allowed); `mixed` = Kazakh with whole Russian phrases; `ru` = Russian (including Russian with a Kazakh phrase or quote).

## Statistics

| split | positive | staff | quality | price | wait_org | kk | mixed | ru |
|---|---|---|---|---|---|---|---|---|
| train | 151 | 58 | 90 | 75 | 40 | 86 | 27 | 301 |
| val | 12 | 20 | 21 | 10 | 17 | 19 | 9 | 52 |
| test | 23 | 52 | 59 | 20 | 22 | 26 | 8 | 142 |

Total: 670 reviews. Places: entertainment, clothing, cafes, clinics, shops, hotels, a bank, pharmacies and others. Cities: Almaty (537), Shymkent (133).

## How the splits were made

- **Split by place, not by review.** Whole establishments go to one split (the test set contains Zara, Kaspi, Demokrat, DOSTYQ, Platinum cyber, a computer club, a photo studio and Mountain View hotel), so the model is tested on places it never saw.
- **Same author, same split.** Reviews by one author are never spread across splits (`check_leakage.py` verifies this; author ids are not published).
- **No duplicates.** Reviews with identical text were removed (3 removed), and none appears in two splits.
- Test classes were chosen to have at least 20 examples each and at least 20 Kazakh reviews.

## Known limitations

- Small dataset; the test set is class-imbalanced and differs from train (only 13% `positive` vs. 37% in train, and `positive` examples in test come from a single place, Kaspi).
- Only 8 `mixed` reviews in test (fewer than 20), so `mixed` results should be read through error analysis, not as a reliable score.
- Labels were drafted with the help of Claude (Anthropic) and then reviewed and corrected by the author. Some borderline cases (e.g. `wait_org` vs `staff`) are subjective.
- Other places have strong label skew (e.g. Kok-Tobe is mostly `price`).

## Sources, privacy and ethics

- Reviews were collected manually from public pages on [2GIS](https://2gis.kz) (source of all texts). Collection followed the site's robots.txt and terms of use; the reviews are used for educational purposes only.
- Personal data removed: author names are replaced by anonymous ids (never published), staff and doctor names by `[NAME]`, phones by `[PHONE]`, addresses by `[ADDRESS]`. Official replies from businesses were not collected.
- No synthetic data. No text from the training sources appears in the test set.

## Results (test set, mean ± std over seeds 0, 1, 2)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| LSTM (from scratch) | 0.417 ± 0.031 | 0.385 ± 0.024 |
| mBERT (fine-tuned, max length 64) | 0.472 ± 0.029 | 0.436 ± 0.019 |

Per language (accuracy): kk (n=26) LSTM 0.295 / BERT 0.538; ru (n=142) LSTM 0.432 / BERT 0.465. `mixed` has only 8 test examples, so it is analysed through examples in `errors_bert.csv` / `errors_lstm.csv`, not scored.
Max sequence length (val macro-F1, seed 0): 64 → 0.516, 128 → 0.488, 256 → 0.494 (no benefit from longer input).

## Reproducibility

1. Open `final_project.ipynb` in Google Colab, select a T4 GPU, Runtime → Run all. The notebook clones this repository for the data.
2. Seeds: 0, 1, 2. Versions in the reported run: Python 3.13, torch 2.14.1+cu130, transformers 5.24.1, scikit-learn 1.6.1.
3. Outputs: `experiment_log.csv`, `main_results.csv`, `loss_curves.png`, `confusion_matrices.png`, `errors_*.csv`.
4. Leakage check (needs the full private table with author ids): `python check_leakage.py`.

## AI-use statement

Claude (Anthropic) helped with parsing and cleaning the raw review text, masking personal data, drafting `language` and `label` values, and building the split. All labels, especially in the test set, were reviewed by the author.
