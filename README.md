# Does Self-Translation Help Urdu and Roman Urdu?

CS 5316 (Natural Language Processing), LUMS, Fall 2026 — Group 27: Hamza Kamran, Mutaal Muhammed Khan, Arsal Bilal.

This project reproduces part of Etxaniz et al. (NAACL 2024), *Do Multilingual Language Models Think Better in English?* ([paper code](https://github.com/juletx/self-translate)), on the XNLI Urdu test set with XGLM 2.9B. It then extends the study to **Roman Urdu** (Urdu written in Latin script), which the paper did not test.

## What is compared

All settings use the authors' zero-shot log-likelihood scoring: each item is written three times (`premise, right? Yes/Also/No, hypothesis`), and the most likely sentence gives the label.

| Setting | Input to the model |
| --- | --- |
| direct | Urdu text, Urdu prompt words |
| self-translate | XGLM's own English translation (authors' released translations) |
| MT | NLLB-200 3.3B English translation (authors' released translations) |
| English | original English XNLI (upper bound) |
| direct Roman / self-translate Roman | 1,000-example subset (seed 42) transliterated to Roman Urdu by Qwen2.5-7B-Instruct |

## Files

| File | What it does |
| --- | --- |
| `xnli_ur_selftranslate.ipynb` (`.py`) | **Run 1.** Downloads the data and the authors' translations, scores all settings with XGLM 2.9B (fp32), builds the Roman Urdu subset, and writes per-example predictions and a summary. |
| `xnli_ur_finish.ipynb` (`.py`) | **Run 2.** Reads Run 1's results (sanity check first), then: statistics (confusion matrices, exact McNemar tests, bootstrap CIs), chrF translation-quality analysis, manual-check scorer, error-analysis sheet, Qwen2.5-7B-Instruct comparison, and XGLM ablations (number of translation shots, prompt words). Writes `final_results/` (RESULTS.md, tables, predictions, PDF figures). |
| `verification/check_vs_harness.py` | Checks that our scoring matches the authors' lm-evaluation-harness fork (same prompts and log-likelihoods). |
| `verification/check_selftranslate.py` | Checks that our self-translation code regenerates the authors' released translations. |
| `requirements.txt` | Python packages. Exact versions of each run are saved in `final_results/versions.txt`. |

## How to run

1. Open `xnli_ur_selftranslate.ipynb` in Google Colab, select a **T4 GPU** (Runtime → Change runtime type) and choose **Run all**. Allow the Google Drive prompt. Results go to `MyDrive/xnli_ur_repro/`.
2. Open `xnli_ur_finish.ipynb` the same way and **Run all**. It never overwrites Run 1's files; new outputs go to `analysis/`, `errors/`, `instruct/`, `ablations/` and `final_results/`.
3. Both notebooks are resumable: if Colab disconnects, reconnect and Run all again.
4. Two steps need people: fill the `ok_*` columns in `roman/roman_manual_check_200.csv` and the `category` column in `errors/error_sheet.csv`, then rerun `xnli_ur_finish.ipynb`.

The verification scripts were run on CPU with XGLM-564M and expect a local clone of [juletx/lm-evaluation-harness](https://github.com/juletx/lm-evaluation-harness) (branch `translation`) and the data files named in each script.

## Credits

- Etxaniz et al. 2024 for the method, harness and released translations ([juletxara/xnli_mt](https://huggingface.co/datasets/juletxara/xnli_mt)).
- XNLI (Conneau et al. 2018), XGLM (Lin et al. 2022), NLLB-200 (NLLB Team 2022), Qwen2.5 (Qwen Team 2024).
