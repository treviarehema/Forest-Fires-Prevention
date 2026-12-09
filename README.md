# Forest Fires: Regression and Classification of Wildfire Behaviour

Independent Project (Module 3), built with the **CRISP-DM** methodology on the UCI *Forest Fires* dataset
(Montesinho Natural Park, Portugal; 517 fires; [UCI id 162](https://archive.ics.uci.edu/dataset/162/forest+fires)).

The notebook investigates which weather and fire-danger variables are associated with burned area, and compares
linear, nonlinear, interaction, Ridge and Lasso regression with logistic-regression classification.

## Repository contents
| File | Description |
|---|---|
| `forest_fires_crisp_dm.ipynb` | The full analysis (code, outputs, plots and written interpretations; already executed) |
| `data/forestfires.csv`, `data/forestfires.names` | Local copy of the dataset and its description (used only if the UCI download is unavailable) |
| `requirements.txt` | Python packages needed to rerun the notebook |

## How the notebook follows CRISP-DM and the nine project steps
| CRISP-DM phase | Project step(s) |
|---|---|
| 1. Business Understanding | Objectives, success criteria, assumptions |
| 2. Data Understanding | Step 1 (load data with `ucimlrepo`), Step 2 (EDA, scatterplots, residual plots) |
| 3. Data Preparation | Step 2.6 (log transforms, indicators, train/test split), Step 6 (binary target, `StandardScaler`) |
| 4. Modeling | Step 3 (baseline, quadratic, interactions, indicators, log), Step 5 (Ridge and Lasso), Step 7 (logistic regression) |
| 5. Evaluation | Step 4 (R², adj. R², AIC, BIC, residuals, Q-Q, Cook's Distance), Step 8 (VIF), Step 9 (findings) |
| 6. Deployment | Deployment plan and a scoring function |

## Key findings
* The target `area` is extremely skewed and 48% of fires burn less than 1 ha, so regression is done on `log(1 + area)`.
* **All predictors are only weakly related to fire size** (|r| < 0.07 with log-area). The baseline regression has adjusted R² about 0.002.
* Adding a **quadratic temperature term** is the only extension that helps consistently (F-test p = 0.042). The parsimonious model M4 has the lowest cross-validated error, but only marginally better than predicting the mean.
* **Cook's Distance** shows no single dominating observation (max 0.035); 21 points exceed 4/n and are real, large fires.
* **Ridge and Lasso**: cross-validation selects the strongest penalty and both collapse to the mean-only model, confirming there is little signal to retain.
* **Logistic regression** (burned area above the median): test accuracy 0.59 and AUC 0.58, but 10-fold CV accuracy 0.52 and AUC 0.54 against a 50% baseline. Wind is the only significant predictor (p = 0.029).
* **VIF**: all below 5. The highest (summer, temperature, drought code) reflect seasonality.
* **Recommendation:** use logistic regression only as a screening and ranking aid; use M4 if a size estimate is needed. Collect elevation, fuel type, ignition cause, response time and multi-day weather to improve prediction.

## Run it
```bash
git clone https://github.com/treviarehema/Forest-Fires-Prevention.git
cd Forest-Fires-Prevention
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook forest_fires_crisp_dm.ipynb
```
Or open the notebook in **Google Colab** (File > Open notebook > GitHub, paste the repository URL). The first code cell installs `ucimlrepo`;
if it cannot reach the UCI server, the notebook uses `data/forestfires.csv` automatically, so keep the `data/` folder next to the notebook.

## Data citation
P. Cortez and A. Morais. *A Data Mining Approach to Predict Forest Fires using Meteorological Data.* In J. Neves, M. F. Santos and J. Machado (Eds.), New Trends in Artificial Intelligence, Proceedings of the 13th EPIA 2007, Guimaraes, Portugal, December 2007, pp. 512-523. APPIA. ISBN 13 978-989-95618-0-9.
