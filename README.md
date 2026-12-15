# UPI Shield AI — Streamlit deployment package

This package contains the hybrid Passive-Aggressive + Extra Trees UPI scam detector, the scam-type and urgency classifiers, the Streamlit interface, and the saved model files.

## Project structure

```text
.
├── app.py
├── requirements.txt
├── model_config.json
└── models/
    ├── word_tfidf_final.joblib
    ├── passive_aggressive_final.joblib
    ├── extra_trees_final.joblib
    ├── scam_type_tfidf_final.joblib
    ├── scam_type_passive_aggressive_final.joblib
    ├── scam_type_extra_trees_final.joblib
    ├── urgency_tfidf_final.joblib
    ├── urgency_passive_aggressive_final.joblib
    └── urgency_extra_trees_final.joblib
```

## Run locally

1. Create a Python environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Run: `streamlit run app.py`

## Deploy on Streamlit Community Cloud

1. Upload the contents of this folder to a GitHub repository (keep `app.py`, `requirements.txt`, `model_config.json`, and the complete `models/` folder at the repository root).
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Choose **Create app**, select the repository and branch, and set the main file path to `app.py`.
4. Deploy. Streamlit Community Cloud will install `requirements.txt` and start the app.

## Gemini explanations (optional)

The application works without Gemini. To enable Gemini explanations, provide a Gemini API key in the app's sidebar. Do not commit API keys to GitHub.

## Model notes

- Binary detection: Passive-Aggressive + Extra Trees with OR decision logic.
- Scam type and urgency: calibrated Passive-Aggressive + Extra Trees, averaging the two probability vectors equally.
- Text representation: word-level TF-IDF.
- Saved estimators were serialized with scikit-learn 1.9.1; the dependency is pinned to that version to avoid pickle-version mismatch.
