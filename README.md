# Emotion Detection in Assamese-English Code-Mixed Text

Final Year Computer Science & Engineering project on multi-class emotion classification for Assamese-English code-mixed text across nine emotion categories (`anger`, `anticipation`, `disgust`, `fear`, `joy`, `neutral`, `sadness`, `surprise`, `trust`).

The repository covers dataset auditing and text cleaning, part-of-speech (POS) feature ablation, classical machine learning and deep learning model training, controlled evaluation, error analysis, and an interactive Streamlit dashboard for live inference and inspection.

---

## Project Objectives & Findings

1. **Corpus comparison (Original vs. Cleaned/Corrected):**
   - `Data/Assamese_Emotion_Detection.csv` contains **10,000 rows** balanced across 9 emotions (~1,111 rows per class), but **4,367 rows are exact `(sentence, emotion)` duplicates** (5,630 unique sentences).
   - `Data/assamese_cleaned_only.csv` and `Data/assamese_corrected_dataset.csv` contain **5,643 rows** with cleaned/corrected text and audited POS tags, though class support becomes imbalanced (`joy`: 1,112; `anger`: 1,111; `sadness`: 1,110; `neutral`: 686; `trust`: 594; `anticipation`: 343; `fear`: 273; `disgust`: 244; `surprise`: 170).
   - Roughly 93–96% of sentences mix Assamese Unicode script (`\u0980–\u09FF`) with English tokens.

2. **Controlled Paired BiLSTM Evaluation (`Models/BiLSTM.ipynb`):**
   - When evaluated on the **exact same stratified 80/20 split** (`4,514` train / `1,129` test rows from `assamese_corrected_dataset.csv`, `seed=42`), text correction improves BiLSTM across every metric:
     - **Original text BiLSTM:** Accuracy `0.7245`, Macro Precision `0.8151`, Macro Recall `0.7920`, Macro F1 `0.7916`
     - **Corrected text BiLSTM:** Accuracy `0.7635`, Macro Precision `0.8638`, Macro Recall `0.8255`, Macro F1 `0.8394`

3. **Notebook Benchmarks Across 7 Model Families:**
   - Evaluated `Multinomial Naive Bayes`, `Logistic Regression`, `Random Forest`, `LinearSVC (SVM)`, `SimpleRNN`, `LSTM`, and `BiLSTM` across `Emotion_Detection_Ass-Eng_Original_dataset/` and `Emotion_Detection_Ass-Eng_Cleaned_dataset/`.
   - *Methodological caveat:* In the original 10k notebooks, splitting prior to deduplication allowed duplicate sentences to appear in both train and test splits (inflating Original BiLSTM to `0.8840` accuracy). On the cleaned dataset, `BiLSTM` achieved `0.7721` accuracy and `0.8093` Macro F1, while `LSTM` underperformed (`0.1476`) due to small vocabulary (`num_words=2000`) and class imbalance.

4. **POS Feature Ablation (`Analysis/POS-features_Exp/Exp1.ipynb`):**
   - Adding normalized NLTK POS tag proportions (`TweetTokenizer` + `nltk.pos_tag`) to TF-IDF Logistic Regression (`4,514` train / `1,129` test) yielded `0.7475` Macro F1 vs. `0.7455` for TF-IDF alone (`0.6572` vs. `0.6616` accuracy), showing limited gain from English-only POS tagging on Assamese morphology.

---

## Repository Structure

```text
Emotion_Detection-As-En/
├── Data/
│   ├── Assamese_Emotion_Detection.csv          # Original 10,000-row dataset
│   ├── assamese_cleaned_only.csv               # Cleaned 5,643-row dataset
│   └── assamese_corrected_dataset.csv          # Combined original + corrected columns (5,643 rows)
├── Pre_Processing/                             # Null checks, duplicate audits, POS alignment notebooks
├── Emotion_Detection_Ass-Eng_Original_dataset/ # 7 baseline notebooks + original exports
├── Emotion_Detection_Ass-Eng_Cleaned_dataset/  # 7 baseline notebooks + cleaned exports
├── Models/
│   ├── BiLSTM.ipynb                            # Controlled same-split BiLSTM comparison
│   ├── bilstm_original_vs_corrected_results.csv
│   └── bilstm_prediction_error_analysis.csv
├── Analysis/
│   ├── FindUnique_Sentence.ipynb
│   ├── Error_Analysis/                         # Confusion overlap & error CSVs
│   └── POS-features_Exp/Exp1.ipynb             # TF-IDF vs TF-IDF + POS ablation
├── Results/                                    # Cross-model summary CSVs and comparison notebook
├── emotion_detection_dashboard/                # Interactive Streamlit application
│   ├── app.py
│   ├── model_registry.json
│   ├── requirements.txt
│   ├── train_sklearn_and_pos.py
│   ├── train_keras_models.py
│   ├── results/
│   ├── saved_models/
│   ├── _legacy_pages/
│   └── utils/
└── comparison_dashboard.html                   # Static HTML summary report
```

---

## Running the Streamlit Dashboard

This source-only repository does not include datasets, generated CSV results, or trained model files. To use the dashboard with project data, place the required CSV datasets in `Data/` and run the training scripts below to generate local inference artifacts.

### 1. Create an environment and install dependencies

```powershell
cd emotion_detection_dashboard
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. (Optional) Generate saved model artifacts

Model artifacts are not tracked in this repository. Generate them locally from `Data/` with:

```powershell
python train_sklearn_and_pos.py
python train_keras_models.py
```

### 3. Launch the app

```powershell
streamlit run app.py
```

Open `http://localhost:8501` in your browser. The dashboard provides six views:
- **Home:** Dataset profiling, class distribution, sentence length stats, and original-vs-cleaned comparison.
- **Predict an Emotion:** Single-model prediction with full 9-class probability or SVM decision score breakdown.
- **Compare Model Predictions:** Side-by-side predictions and vote counts across all saved models.
- **Explore Text Features:** Live lexical/script clue inspection and TF-IDF vs. TF-IDF + POS model comparison.
- **Model Scores:** Historical notebook summaries, per-class BiLSTM F1 scores, and confusion matrices.
- **Error Analysis:** Saved BiLSTM confusion matrix, misclassified sentences, and paired cleaning outcomes.

---

## Known Limitations & Future Work

- **Deduplicate before splitting:** All future training splits should deduplicate `(text, emotion)` pairs prior to `train_test_split` to eliminate train-test leakage.
- **Class imbalance handling:** Applying `class_weight="balanced"` or focal loss consistently helps minority classes (`surprise`, `disgust`, `fear`) on the cleaned corpus.
- **Language-specific POS / subword models:** Replacing the English NLTK POS tagger with an Assamese/Indic tagger or fine-tuning multilingual transformers (e.g., XLM-RoBERTa, MuRIL, IndicBERT) would better handle code-mixed morphology and Romanized variants.
- **Standardized preprocessing:** Retaining negations, intensifiers, and Assamese punctuation rules only when paired validation confirms gains.

