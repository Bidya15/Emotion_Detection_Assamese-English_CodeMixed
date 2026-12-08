# 🧠 Emotion Detection Dashboard
### Assamese–English Code-Mixed Text — Final Year CSE Project

A complete, multi-page Streamlit dashboard for exploring emotion detection research on Assamese–English code-mixed social media text.

---

## Dashboard pages

| Page | What it does |
|---|---|
| Home | Profiles the selected dataset and compares original versus cleaned data. |
| Predict an Emotion | Runs one saved trained model on a sentence. |
| Compare Model Predictions | Runs every available saved model for the selected original or cleaned model set. |
| Explore Text Features | Compares the saved text-only and text-plus-tags models. |
| Model Scores | Shows exported original and cleaned results without retraining. |
| Error Analysis | Shows saved BiLSTM test errors, confusion patterns, and cleaning comparisons. |

## Run the dashboard

From the dashboard folder, install the listed packages and start Streamlit:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Datasets

The default training-data profile is `Data/assamese_cleaned_only.csv`, using
`cleaned_sentence`. It has 5,643 rows across all nine emotion labels. The
sidebar also offers `Data/assamese_corrected_dataset.csv` and the 10,000-row
`Data/Assamese_Emotion_Detection.csv`. The Overview page compares the original
and cleaned files, including row totals and per-emotion counts and shares.

## Predictions use trained model files

Prediction pages load registered artifacts from `saved_models/` using
`model_registry.json`. The single-model page lets you choose one trained model;
the comparison page runs the available original or cleaned model set; the text
features page compares the saved POS experiment models. Models are cached after
they are first loaded, and no model is retrained when a sentence is submitted.
The first request can take longer while a model loads. TensorFlow must be
installed to use the RNN, LSTM, and BiLSTM artifacts. Missing or unloadable
artifacts are reported in the dashboard.

The saved models include Multinomial Naive Bayes, Logistic Regression, Random
Forest, Linear SVM, RNN, LSTM, and BiLSTM variants for the original and cleaned
datasets. SVM outputs decision scores, not probabilities.

## Saved model scores and error analysis

Model Scores reads the notebook-exported original and cleaned result CSVs and
shows their metrics side by side. The cleaned results file repeats some model
names without a run description; the dashboard preserves those rows and uses
the per-model maximum aggregation recorded in `result.ipynb` for the summary.
Its saved BiLSTM test-prediction CSVs also support per-emotion scores and
confusion matrices. The saved prediction files and metric summaries report
different BiLSTM accuracies, so the dashboard flags the discrepancy.

Error Analysis reads the saved `Analysis/Error_Analysis/` files. It shows where
cleaning helped or hurt, frequent emotion confusions, and example sentences.
`error_overlap_all.csv` contains 292 examples matched by sentence and actual
label in the analysis notebook. `original_vs_cleaned_error_comparison.csv`
contains 365 rows with different outcome counts; the dashboard treats these as
separate cohorts rather than combining them.

The error page also explains the score drop and recommends comparable
stratified test examples, class-aware training, and careful review of text
cleanup rules. The current original and cleaned test sets differ in size and
class support, so their accuracy difference does not isolate cleaning alone.
---

## 🔬 Training Pipeline Reference

| Model | Text column | TF-IDF params | Tokenizer params |
|---|---|---|---|
| MNB/LR/RF (Original) | `sentence` | max_features=20000, ngram=(1,2) | — |
| SVM (Original) | `sentence` | max_features=30000, ngram=(1,2) | — |
| MNB/LR/RF (Cleaned) | `corrected_sentences` | max_features=20000, ngram=(1,2) | — |
| SVM (Cleaned) | `cleaned_sentence` | max_features=30000, ngram=(1,2) | — |
| RNN (Original) | `sentence` | — | num_words=20000, max_len=100 |
| LSTM/BiLSTM (Original) | `sentence` | — | num_words=2000, max_len=100 |
| POS Exp | `sentence` | max_features=10000, token_pattern=`(?u)\b\w+\b` | — |

**Label classes** (alphabetical, from `LabelEncoder`):
`anger, anticipation, disgust, fear, joy, neutral, sadness, surprise, trust`

The saved prediction models use the nine configured label classes shown above. Inference applies each model's saved vectorizer or tokenizer and returns scores for those emotions.

---

## ⚙️ Configuration

Edit `model_registry.json` to update artifact paths or add new models.
The dashboard reads this file at startup and checks file existence before enabling inference.

---

## 📌 Notes

- The SVM model uses `LinearSVC` which does not support `predict_proba()`.
  Decision function scores are displayed separately and clearly labeled as **not probabilities**.
- The POS tagger (`nltk.pos_tag`) is an English tagger — it assigns Penn Treebank tags
  to Assamese tokens, which may be semantically incorrect but was used consistently
  in both training and inference.
- Model caching uses `st.cache_resource` — models are loaded once and reused across sessions.