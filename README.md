# SymptomAI

ML-Based Symptom Pattern Classification System for primary health screening. It takes free-text symptom descriptions along with optional patient context (age, biological sex, and medical history) and returns ranked differential diagnoses across 46 conditions in 11 clinical categories.

The project runs in two modes:

1. **Flask backend (`app.py` and `model.py`)**: preprocesses text with NLTK and TF-IDF, trains a calibrated soft-voting ensemble (Random Forest, RBF SVM, and Gradient Boosting), and exposes JSON endpoints.
2. **Static browser fallback (`ml-engine.js` and `data.json`)**: when `/api/predict` is unreachable (for example on GitHub Pages), `script.js` loads `data.json` and runs TF-IDF cosine similarity directly in the browser.

> Medical disclaimer: This software is for educational and research purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment.

## How the classification pipeline works

1. **Input and EHR context**: Accepts a free-text symptom description (minimum 3 characters) plus optional `age`, `sex`, and `medical_history` tags (`diabetes`, `hypertension`, `heart disease`, `asthma`, `obesity`, `smoker`, `immunocompromised`, `pregnancy`).
2. **Text preprocessing (`model.py`)**: Prepends age-bracket tokens (`pediatric child`, `young adult`, `middle aged`, `elderly geriatric`), sex, and medical history terms to the symptom text, lowercases it, strips numbers and punctuation, and applies NLTK word tokenization, stopword removal, and WordNet lemmatization. If NLTK corpora cannot be downloaded or loaded, it falls back to whitespace splitting with a built-in stopword list.
3. **Feature extraction and ensemble (`model.py`)**: Converts text using `TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)` and classifies with a weighted soft-voting ensemble (`weights=[2, 3, 2]`):
   - `RandomForestClassifier` (300 trees)
   - `SVC` (RBF kernel, `C=10`, `gamma="scale"`, probability enabled)
   - `GradientBoostingClassifier` (200 estimators, learning rate `0.1`, max depth `5`)
   Probability outputs are calibrated with `CalibratedClassifierCV` using sigmoid (Platt) scaling (`FrozenEstimator` on scikit-learn 1.8+, `cv="prefit"` on earlier versions).
4. **Browser fallback (`ml-engine.js`)**: Tokenizes input with a built-in stopword list, computes sublinear TF-IDF vectors over terms appearing in at least two samples in `data.json`, averages the top 3 cosine similarities per disease, and applies softmax normalization (`exp((score - maxScore) * 5)`).

## Dataset and coverage

Both `dataset.py` and `data.json` contain the same 262 labeled symptom vignettes across 46 diseases and 11 categories:

| Category | Count | Conditions |
|---|---|---|
| Cardiovascular | 4 | Myocardial Infarction, Atrial Fibrillation, Congestive Heart Failure, Hypertension |
| Respiratory | 6 | Chronic Obstructive Pulmonary Disease, Asthma, Pneumonia, Pulmonary Embolism, Influenza, Common Cold |
| Neurological | 5 | Meningitis, Migraine, Stroke, Epilepsy, Alzheimer's Disease |
| Gastrointestinal | 6 | Appendicitis, Gastroesophageal Reflux Disease, Acute Pancreatitis, Gastroenteritis, Cholelithiasis, Irritable Bowel Syndrome |
| Endocrine | 4 | Type 2 Diabetes, Type 1 Diabetes, Hypothyroidism, Hyperthyroidism |
| Infectious Disease | 6 | Dengue Fever, Malaria, Tuberculosis, COVID-19, Strep Throat, Urinary Tract Infection |
| Dermatological | 4 | Psoriasis, Eczema, Melanoma, Dermatophytosis |
| Musculoskeletal | 5 | Rheumatoid Arthritis, Osteoarthritis, Gout, Lumbar Disc Herniation, Fibromyalgia |
| Mental Health | 3 | Major Depressive Disorder, Generalized Anxiety Disorder, Panic Disorder |
| Renal | 2 | Kidney Stones, Chronic Kidney Disease |
| Hepatic | 1 | Hepatitis |

Note on metrics in the UI: `app.py` and `index.html` report two sets of numbers. The benchmark charts and comparison table show fixed paper reference results from a 400-vignette evaluation (`91.7%` M1 accuracy, `0.87` F1-score, `0.93` NDCG vs. `88.2%` / `0.89` / `0.82` for physicians and `32.4%` / `0.41` / `0.45` for the lowest rule-based checker). The live model metrics and per-category bias breakdown come from an 80/20 stratified split of the 262-vignette dataset in `dataset.py`, with static fallback snapshots in `script.js` when no backend is running.

## Repository layout

```text
.
├── app.py              Flask server, API endpoints, and static file serving
├── model.py            Preprocessing, ensemble training, calibration, and NDCG/bias metrics
├── dataset.py          262 training vignettes and metadata for 46 diseases
├── data.json           JSON export of training_data and disease_info for client-side inference
├── index.html          Web interface (symptom checker, Chart.js plots, NDCG and bias panels)
├── script.js           Frontend controller, API calls, and static fallbacks
├── ml-engine.js        Client-side TF-IDF + cosine similarity classifier
├── style.css           Application styles
├── requirements.txt    Python dependencies
├── LICENSE             MIT license
└── README.md           Project documentation
```

## Setup and usage

Requires Python 3 and `pip`.

```bash
git clone https://github.com/sonstellar969/ml.git
cd ml
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run the Flask app

```bash
python3 app.py
```

By default, the server listens on `http://localhost:5050` (or the `PORT` environment variable if set). On first startup, if `trained_model.joblib` and `tfidf_vectorizer.joblib` do not exist in the project root, `SymptomClassifier` trains the ensemble automatically and writes those `.joblib` files plus `training_metrics.joblib` (all gitignored).

To force a fresh retrain and print evaluation metrics and sample predictions to stdout:

```bash
python3 model.py
```

### Run with Gunicorn

For production or Render deployments:

```bash
gunicorn app:app --bind 0.0.0.0:${PORT:-5050}
```

### Run static frontend only

Because `ml-engine.js` loads `data.json` with `fetch()`, serve the directory over HTTP rather than opening `index.html` via `file://`:

```bash
python3 -m http.server 8000
```

Then open `http://localhost:8000` in a browser.

## API reference

### `POST /api/predict`

Returns up to `top_k` ranked predictions enriched with category, description, severity, and care guidance.

Request body:

```json
{
  "symptoms": "severe chest pain radiating to left arm sweating",
  "age": 64,
  "sex": "male",
  "medical_history": ["hypertension", "smoker"],
  "top_k": 5
}
```

`symptoms` is required (at least 3 characters after trimming). `age`, `sex`, `medical_history`, and `top_k` (default `5`) are optional.

Example:

```bash
curl -X POST http://localhost:5050/api/predict \
  -H "Content-Type: application/json" \
  -d '{"symptoms": "high fever stiff neck headache sensitivity to light", "age": 20, "sex": "female"}'
```

### Other endpoints

- `GET /api/diseases` returns the total number of diseases and a map grouped by category with severity labels.
- `GET /api/stats` returns `paper_results`, `live_model` test metrics (`m1_accuracy`, `f1_score`, `precision`, `recall`, `ndcg`, `train_size`, `test_size`), and `model_info`.
- `GET /api/bias` returns per-category accuracy and sample counts on the held-out test split.
- `GET /api/ndcg` returns the live `ndcg_score`, the `DCG / IDCG` formula, comparison scores, and score interpretation bands.

## Research team

Symbiosis Institute of Technology, Hyderabad Campus (Symbiosis International University):

- Adnan Mohammed (Researcher)
- Narala Lakshman Reddy (Researcher)
- Pulegari Shashi Kiran Reddy (Researcher)
- Kiran Siripuri (Faculty Advisor)
- Sai Prashanth Mallellu (Corresponding Author)
- Rajanikanth Aluvalu (Faculty Advisor)

## License

Released under the [MIT License](LICENSE).
