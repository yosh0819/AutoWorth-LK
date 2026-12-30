# AutoWorth LK - Used Vehicle Fair Price Checker

Applied Machine Learning individual assignment project predicting Sri Lankan used vehicle prices using listings scraped from `riyasewana.com` (February 2026 snapshot).

## Model & Performance
- **Core Model:** Tuned `ExtraTreesRegressor` wrapped with `log1p` / `expm1` target transformation (`TransformedTargetRegressor`) and `GridSearchCV`.
- **Best Hyperparameters:** `n_estimators=200`, `max_depth=None`, `min_samples_leaf=1`, `max_features=1.0`.
- **5-Fold CV MAE:** Rs. 647,123.55 (outperforming Linear Regression, Decision Tree, XGBoost, CatBoost, and ANN baselines).
- **Test Evaluation:** `R² = 0.8138`, `MAE = Rs. 705,197.29`, `RMSE = Rs. 1,574,203.91`.

## Repository Contents
- `app.py` - Streamlit web application (`Fair Price Checker`).
- `requirements.txt` - Dependencies (`scikit-learn==1.6.1` pinned to match serialized model).
- `AutoWorth_LK.ipynb` - End-to-end Google Colab notebook (EDA, preprocessing, 5-fold CV, tuning, evaluation, Gradio UI).
- `autoworth_model.pkl` - Serialized trained scikit-learn pipeline.
- `vehicle_options.csv` - Dropdown/input reference options derived from training data.
- `riyasewana_search_20260220_174117.csv` - Raw scraped Sri Lankan vehicle dataset.

## Run Locally / Streamlit Cloud
```bash
pip install -r requirements.txt
streamlit run app.py
```
