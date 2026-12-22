# MCL-WiC: Word-in-Context in English and Arabic (Group 12)

NLP (03007401) project, Al-Ahliyya Amman University, Phase II.
Task: SemEval-2021 Task 2, Multilingual and Cross-lingual Word-in-Context (MCL-WiC).

Given a target word and two sentences that contain it, predict **True** if the word has the same meaning in both sentences, otherwise **False**. We train on English only and test on English-English, Arabic-Arabic and English-Arabic pairs (zero-shot for Arabic). The official metric is accuracy.

## Models
| Model | Notebook | Owner |
| --- | --- | --- |
| Data loading, checks, EDA, preprocessing | `notebooks/01_data_and_preprocessing.ipynb` | Leen |
| Baseline: TF-IDF features + Logistic Regression | `notebooks/02_baseline.ipynb` | Maya |
| Advanced: fine-tuned XLM-RoBERTa-base | `notebooks/03_xlmr.ipynb` | Lujain |

## Repository structure
```
mcl-wic-group12/
├── src/preprocessing.py   shared data loading and preprocessing (used by all notebooks)
├── notebooks/             one notebook per step, run in order 01 → 02 → 03
├── figures/               charts saved by the notebooks (used in the report)
├── data/                  created by the code: raw/ (official files), processed/ (CSV)
├── requirements.txt
└── README.md
```

## How to reproduce
1. Open the notebooks in Google Colab (GPU runtime for notebook 03) or locally with Python 3.10+.
2. Install the libraries: `pip install -r requirements.txt`
3. Run `notebooks/01_data_and_preprocessing.ipynb`. It downloads the official data from Zenodo and writes `data/processed/`.
4. Run `02_baseline.ipynb`, then `03_xlmr.ipynb`.

The random seed is fixed to **42** in `src/preprocessing.py` (`set_seed`).

## Using the processed data in your notebook
```python
import os, sys
sys.path.insert(0, os.path.abspath('..'))
from src.preprocessing import prepare_data, set_seed

set_seed()
data = prepare_data()                       # name -> DataFrame
train = data['training.en-en']              # 16,000 pairs (with sentence swapping)
dev = data['dev.en-en']
tests = {n: data[n] for n in ['test.en-en', 'test.ar-ar', 'test.en-ar']}
train_noswap = prepare_data(augment=False)['training.en-en']   # 8,000 pairs, for the ablation
```
Model input: `s1_marked`, `s2_marked` (target word inside `<t> ... </t>`). Answer: `label` (1 = True, 0 = False).

## Data and licence
F. Martelli, N. Kalach, G. Tola and R. Navigli, "SemEval-2021 Task 2: Multilingual and Cross-lingual Word-in-Context Disambiguation (MCL-WiC)", SemEval-2021. Data: Zenodo, doi:10.5281/zenodo.5144515, CC BY 4.0. The data is downloaded by the code and is not stored in this repository.

## AI-tool use
AI tools (ChatGPT and Claude) helped with explaining concepts, drafting and debugging parts of the code, and checking the writing. All code was reviewed, run and tested by the team. See Appendix D of the report.
