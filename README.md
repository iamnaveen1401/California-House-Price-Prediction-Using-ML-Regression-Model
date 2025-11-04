# California House Price Prediction Using ML Regression

Notebook: `California House Price Prediction Using ML Regression.ipynb`

---

## Project overview
This notebook implements a supervised regression workflow to predict the median house value in California using the built-in California Housing dataset (from scikit-learn). It demonstrates data exploration, preprocessing (scaling), training multiple regression models, evaluating them with multiple metrics, and hyperparameter tuning (GridSearchCV).

This README explains the dataset, the notebook flow, how to run it on Windows PowerShell, and how to reproduce results.

## Data source
The notebook uses scikit-learn's California Housing dataset (loaded with `fetch_california_housing(as_frame=True)`). The notebook creates a DataFrame `df` and uses the provided features and target.

Columns used:
- MedInc — median income in block group (in tens of thousands of US Dollars)
- HouseAge — median house age in the block group
- AveRooms — average number of rooms per household
- AveBedrms — average number of bedrooms per household
- Population — block group population
- AveOccup — average household occupancy
- Latitude — block group latitude
- Longitude — block group longitude
- MedHouseVal — median house value (target variable)

## High-level notebook workflow
1. Load the California housing dataset and convert it to a pandas DataFrame.
2. Inspect data with `df.head()`, `df.info()`, `df.describe()` and visualize distributions / correlations (histograms, scatter, heatmap).
3. Split features and target: `X = df.drop(['MedHouseVal'], axis=1)` and `y = df['MedHouseVal']`.
4. Train/test split: `train_test_split(X, y, test_size=0.2, random_state=42)`.
5. Feature scaling: `StandardScaler()` is fit on `X_train` and applied to `X_train` and `X_test`.
6. Models trained and compared (each fit on training data and evaluated on test data):
   - Linear Regression
   - Decision Tree Regressor
   - Random Forest Regressor
   - Support Vector Regressor (SVR)
   - K-Neighbors Regressor
7. Evaluation metrics recorded per model: R², MAE, MSE, RMSE, MAPE.
8. Hyperparameter tuning example using `GridSearchCV` (SVR example provided). The notebook evaluates tuned models on the test set and compares against originals.

## Key results (from the notebook)
- The notebook reports Random Forest Regressor as the best performer with R² ≈ 0.8037 and low error (example RMSE ≈ 0.3286). Exact numbers may vary based on package versions and randomness.
- A hypertuned SVR is provided as an example; in this notebook the original Random Forest outperformed the tuned SVR.

## How to run (Windows PowerShell)
1. Open PowerShell and change to the project folder:

```powershell
Set-Location -Path "C:\Users\iamna\Desktop\My Projects"
```

2. Create and activate a Python virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If activation fails with Exit Code 1, you may need to relax PowerShell execution policy (run only if you understand the security implications):

```powershell
# Run PowerShell as Administrator if required
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
# Then try activation again
.\.venv\Scripts\Activate.ps1
```

3. Install required packages (example minimal set):

```powershell
python -m pip install --upgrade pip
pip install pandas numpy matplotlib seaborn scikit-learn jupyterlab notebook
```

If you plan to use `xgboost` or `lightgbm` for advanced ensembles, install them too:

```powershell
pip install xgboost lightgbm
```

4. Launch Jupyter and open the notebook:

```powershell
jupyter lab
# or
jupyter notebook
```

Open `California House Price Prediction Using ML Regression.ipynb` and run cells from the top.

## Reproducibility and tips
- Use `random_state=42` (already used in the notebook for `train_test_split`) to get repeatable splits.
- For full reproducibility, set seeds across libraries (numpy, random, scikit-learn) where applicable.
- Save the final model to disk for reuse: `joblib.dump(model, 'models/rf_regressor.joblib')` and load with `joblib.load(...)`.
- Package versions can change results slightly; if you want exact reproducibility, pin package versions in a `requirements.txt` (I can create one for you).

## Inputs / outputs contract
- Input: California housing dataset (loaded in the notebook via scikit-learn). No external CSV required.
- Outputs: evaluation DataFrame (`results_df`) comparing models, plots (histograms, scatter, heatmap), and optionally a saved trained model after you add saving code.

## Suggested improvements / next steps
- Feature engineering: create polynomial features or interaction terms, or use geospatial clustering based on lat/long.
- Try target transformation (e.g., log transform) if errors are heteroscedastic.
- Use cross-validation (e.g., `cross_val_score` or `KFold`) for more robust model selection.
- Try ensembling (stacking regressors) or gradient boosting implementations (XGBoost / LightGBM / CatBoost).
- Add model persistence (`joblib`) and a small `predict.py` or `predict.ipynb` that loads the saved model and predicts on new samples.
- Add SHAP or permutation importance to explain model predictions.

## Typical commands summary (PowerShell)
```powershell
Set-Location -Path "C:\Users\iamna\Desktop\My Projects"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r .\requirements.txt  # if you create this file
jupyter lab
```

## Dependencies (suggested)
A minimal set of packages used by the notebook:
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- jupyterlab / notebook

If you want, I can create a `requirements.txt` with loose or pinned versions. Loose example (no versions):
```
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyterlab
```
Or I can pin to known stable versions and add it to the project.

## Contact & license
Add your preferred author name and license (for example MIT) if you plan to publish this repository.

---
If you want, I can now:
- Create a `requirements.txt` (loose or pinned versions), or
- Add example model saving/loading cells to the notebook, or
- Produce a concise one-page summary file suitable for sharing.

Tell me which option you'd like next and I'll implement it.
