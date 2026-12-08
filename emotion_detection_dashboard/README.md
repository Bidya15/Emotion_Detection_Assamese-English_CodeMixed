# Emotion Detection Dashboard

Streamlit dashboard for exploring the Assamese-English code-mixed emotion detection datasets, running inference with saved classical and sequence models, and reviewing evaluation benchmarks and error patterns.

## Pages

| Page | Purpose |
|---|---|
| Home | Profiles the selected dataset and compares the original and cleaned corpora. |
| Try a Sentence | Runs one saved model on custom or sample text and charts all 9 emotion scores. |
| Compare Models | Runs every available original or cleaned model on one sentence and tallies votes. |
| POS Features | Shows the `Exp1.ipynb` ablation results and compares saved TF-IDF vs. TF-IDF + POS models. |
| Model Benchmarks | Displays the controlled paired BiLSTM benchmark alongside notebook summary CSVs and confusion matrices. |
| Error Analysis | Explores confusion pairs, filterable misclassified sentences, and paired cleaning outcomes. |

## Setup and Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`.

## Retraining Saved Inference Artifacts

Dataset CSVs and generated model artifacts are not included in this source-only repository. Place the required datasets in the project-level `Data/` directory before training.

To rebuild all scikit-learn, LinearSVC, POS-experiment, and TensorFlow/Keras artifacts in `saved_models/` from `../Data/`:

```powershell
python train_sklearn_and_pos.py
python train_keras_models.py
```

## Notes

- `LinearSVC` outputs decision margins (`decision_function`) rather than calibrated probabilities; the UI labels these separately.
- The POS experiment uses NLTK's `averaged_perceptron_tagger` consistently at both training and inference time.
- Model paths and metadata are configured in `model_registry.json`.
