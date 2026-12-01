"""Reusable pipeline: clean messy influencer-campaign data and predict sales.

Usage:
    python sales_pipeline.py data/messy_train_data.csv new_campaigns.csv predictions.csv
"""
import re
import numpy as np
import pandas as pd

FEATURES = ["Followers", "EngagementRate", "AdSpend", "ContentQuality"]
TARGET = "Sales"

RENAME = {
    "Followers": "Followers",
    "EngagementRate (%)": "EngagementRate",
    "AdSpend (GBP)": "AdSpend",
    "ContentQuality": "ContentQuality",
    "Sales (Units)": "Sales",
}

# Plausibility limits, set from the clean bulk of the training data + domain sense
FOLLOWER_THOUSANDS_CUTOFF = 1_000      # values < 1,000 were recorded in thousands
FOLLOWER_MAX = 10_000_000              # > 10M (e.g. 1.6 billion) is impossible here
SPEND_MAX = 1_000_000                  # campaign spend > £1M is a data-entry error
ENGAGEMENT_MAX = 100                   # a percentage cannot exceed 100


def _to_number(series):
    """Parse messy numeric text: '£5,000', '3.2%', ' 45k ', '1.2M', 'N/A' -> float."""
    s = series.astype("string").str.strip().str.lower()
    s = s.replace({"": pd.NA, "n/a": pd.NA, "na": pd.NA, "nan": pd.NA,
                   "none": pd.NA, "null": pd.NA, "-": pd.NA})
    mult = pd.Series(1.0, index=s.index)
    mult[s.str.endswith("k", na=False)] = 1e3
    mult[s.str.endswith("m", na=False)] = 1e6
    s = s.str.replace(r"[£$€,%\s]|gbp", "", regex=True).str.rstrip("km")
    return pd.to_numeric(s, errors="coerce") * mult


def clean_campaign_data(raw, verbose=False):
    """Clean one raw campaign table (train or new data). Returns (clean_df, audit_dict).

    Rules (each one counted in the audit):
      1. Standardise column names; parse currency/percent/text formats to numbers.
      2. Followers < 1,000 are in thousands -> multiply by 1,000.
      3. Followers > 10M are impossible -> missing.
      4. Negative spend / engagement are sign errors -> absolute value.
      5. Spend > £1M, engagement > 100%, quality outside 1-10 -> missing.
      6. Engagement given as a fraction (0 < x < 0.1, e.g. 0.032) -> x 100.
    Missing values are left as NaN; they are imputed inside the model pipeline
    using medians learned from training data only (no leakage).
    """
    df = raw.rename(columns=RENAME).copy()
    audit = {}
    for col in FEATURES + ([TARGET] if TARGET in df else []):
        if col not in df:
            df[col] = np.nan
        before_missing = df[col].isna() | (df[col].astype("string").str.strip() == "")
        audit[f"{col}: missing in raw"] = int(before_missing.sum())
        df[col] = _to_number(df[col])

    f = df["Followers"]
    m = f < FOLLOWER_THOUSANDS_CUTOFF
    audit["Followers: rescaled from thousands"] = int(m.sum())
    df.loc[m, "Followers"] = f[m] * 1_000
    m = df["Followers"] > FOLLOWER_MAX
    audit["Followers: impossible (>10M) -> NaN"] = int(m.sum())
    df.loc[m, "Followers"] = np.nan

    for col in ["AdSpend", "EngagementRate"]:
        m = df[col] < 0
        audit[f"{col}: negative -> abs"] = int(m.sum())
        df.loc[m, col] = df.loc[m, col].abs()

    m = df["AdSpend"] > SPEND_MAX
    audit["AdSpend: impossible (>£1M) -> NaN"] = int(m.sum())
    df.loc[m, "AdSpend"] = np.nan

    m = (df["EngagementRate"] > 0) & (df["EngagementRate"] < 0.1)
    audit["EngagementRate: fraction -> %"] = int(m.sum())
    df.loc[m, "EngagementRate"] *= 100
    m = df["EngagementRate"] > ENGAGEMENT_MAX
    audit["EngagementRate: >100% -> NaN"] = int(m.sum())
    df.loc[m, "EngagementRate"] = np.nan

    m = ~df["ContentQuality"].between(1, 10) & df["ContentQuality"].notna()
    audit["ContentQuality: outside 1-10 -> NaN"] = int(m.sum())
    df.loc[m, "ContentQuality"] = np.nan

    if "Timestamp" in df:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    if "Notes" in df:
        df["Notes"] = df["Notes"].fillna("N/A").astype(str).str.strip()

    if verbose:
        for k, v in audit.items():
            print(f"{k:45s}{v:>6}")
    return df, audit

from sklearn.base import BaseEstimator, TransformerMixin


class CampaignFeatures(BaseEstimator, TransformerMixin):
    """Adds marketing features to the 4 cleaned inputs (applied after imputation).

    EngagedAudience   = Followers x EngagementRate / 100  (people who actually interact)
    log_Followers     = diminishing-returns form of reach
    log_AdSpend       = diminishing-returns form of spend
    SpendPerKFollower = £ paid per 1,000 followers (price of reach)
    Quality_x_Spend   = does good content make spend work harder?
    """
    def __init__(self, extra=True):
        self.extra = extra

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=FEATURES)
        if not self.extra:
            return X
        X = X.copy()
        X["EngagedAudience"] = X.Followers * X.EngagementRate / 100
        X["log_Followers"] = np.log1p(X.Followers)
        X["log_AdSpend"] = np.log1p(X.AdSpend)
        X["SpendPerKFollower"] = X.AdSpend / (X.Followers / 1000)
        X["Quality_x_Spend"] = X.ContentQuality * X.AdSpend
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(self.transform(pd.DataFrame([[1e5, 3, 5e3, 5]], columns=FEATURES)).columns)

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge


def build_model(alpha=1.0, extra_features=False):
    """Impute (train medians) -> optional feature engineering -> scale -> Ridge."""
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("features", CampaignFeatures(extra=extra_features)),
        ("scale", StandardScaler()),
        ("model", Ridge(alpha=alpha)),
    ])


def predict_sales(raw_df, model):
    """End-to-end: messy campaign rows in -> cleaned inputs + predicted units out."""
    clean, audit = clean_campaign_data(raw_df)
    out = clean[[c for c in ["ID"] if c in clean] + FEATURES].copy()
    out["PredictedSales"] = np.clip(model.predict(clean[FEATURES]), 0, None).round().astype(int)
    return out, audit


def train_model(train_csv, alpha=10.0):  # alpha chosen by GridSearchCV
    raw = pd.read_csv(train_csv, dtype=str, keep_default_na=False)
    clean, _ = clean_campaign_data(raw)
    return build_model(alpha=alpha).fit(clean[FEATURES], clean[TARGET])


if __name__ == "__main__":
    import sys
    train_csv, new_csv, out_csv = sys.argv[1:4]
    model = train_model(train_csv)
    preds, audit = predict_sales(pd.read_csv(new_csv, dtype=str, keep_default_na=False), model)
    preds.to_csv(out_csv, index=False)
    print(f"Wrote {len(preds)} predictions to {out_csv}")
    print({k: v for k, v in audit.items() if v})
