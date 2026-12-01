# Predicting Sales from Influencer Campaign Data

A regression case study that estimates product units sold from influencer-campaign attributes
(Followers, Engagement Rate, Ad Spend, Content Quality), starting from deliberately messy data.

**Submitted by:** Mahesh Maddina

## Contents

| File | What it is |
|---|---|
| `Sales_Prediction_Case_Study.ipynb` | Full analysis: cleaning, EDA, feature engineering, modelling, tuning, insights |
| `Predicting_Sales_Campaign_Case_Study.pdf` | The executed notebook as a PDF report |
| `sales_pipeline.py` | Standalone pipeline: messy CSV in, predictions out |
| `test_predictions.csv` | Predicted sales for the 2,000 test campaigns |
| `data/` | Raw training (8,000 rows) and test (2,000 rows) data |

## Data problems fixed

- Currency and percent text (`£5480`, `3.2%`)
- 200 follower counts recorded in thousands (rescaled ×1,000)
- Impossible outliers: billions of followers, hundreds of millions in spend (set to missing)
- Negative spend and engagement values (sign errors, made positive)
- About 2% missing values per feature (median imputation inside the model pipeline)

## Results

| Model | CV R² | CV RMSE (units) |
|---|---|---|
| Baseline (predict the mean) | 0.00 | 2,808 |
| **Ridge regression (final)** | **0.49** | **2,000** |
| Polynomial (degree 2) + Ridge | 0.49 | 2,002 |
| Random Forest | 0.46 | 2,069 |
| Gradient Boosting | 0.45 | 2,078 |

5-fold cross-validation repeated 3 times; a 20% hold-out set gives R² 0.48. Every model family reaches the
same ~2,000-unit error, which points to noise that these four inputs cannot explain rather than a modelling limit.

## What drives sales

Followers > Ad Spend > Content Quality > Engagement Rate. All effects are linear and additive:

- +10,000 followers ≈ +500 units
- +£1,000 ad spend ≈ +790 units
- +1 content quality point ≈ +190 units
- +1 percentage point engagement ≈ +180 units

Campaign date and the Notes column carry no signal.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook Sales_Prediction_Case_Study.ipynb
```

Or score a new messy file directly:

```bash
python sales_pipeline.py data/messy_train_data.csv data/messy_test_data.csv predictions.csv
```
