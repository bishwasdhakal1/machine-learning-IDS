import numpy as np
import pandas as pd

class Preprocessor:
    """Train-fitted numeric cleaning, imputation, clipping, scaling and feature ranking."""
    def __init__(self, top_k=None):
        self.top_k = top_k
        self.columns_ = None
        self.medians_ = None
        self.lower_ = None
        self.upper_ = None
        self.means_ = None
        self.stds_ = None
        self.selected_ = None
        self.importance_ = None

    @staticmethod
    def _numeric_frame(df):
        x = df.drop(columns=["Label", "__source_file"], errors="ignore").copy()
        x.columns = [str(c).strip() for c in x.columns]
        # Convert all candidate features to numeric; malformed values become NaN.
        for col in x.columns:
            x[col] = pd.to_numeric(x[col], errors="coerce")
        x = x.replace([np.inf, -np.inf], np.nan)
        # Drop columns that are entirely missing or constant in the training data later.
        return x

    def fit(self, train_df, y):
        x = self._numeric_frame(train_df)
        self.columns_ = [c for c in x.columns if x[c].notna().any()]
        x = x[self.columns_]
        self.medians_ = x.median().fillna(0.0)
        x = x.fillna(self.medians_)
        self.lower_ = x.quantile(0.001)
        self.upper_ = x.quantile(0.999)
        x = x.clip(self.lower_, self.upper_, axis=1)
        self.means_ = x.mean()
        self.stds_ = x.std().replace(0, 1).fillna(1)
        z = ((x - self.means_) / self.stds_).replace([np.inf, -np.inf], 0).fillna(0)
        variances = z.var()
        usable = variances[variances > 1e-12].index.tolist()
        if not usable:
            raise ValueError("No varying numeric feature columns remain after cleaning.")
        self.columns_ = usable
        z = z[self.columns_]
        # Rank features using one-vs-rest correlations. CICIDS labels are strings
        # BENIGN, DoS Hulk, PortScan, so they must not be cast to float
        # For each feature, use its strongest absolute correlation with any class
        # indicator. this avoids imposing an arbitrary numeric ordering on labels
        labels = np.asarray(y).astype(str)
        if len(labels) != len(z):
            raise ValueError(
                f"Number of labels ({len(labels)}) does not match training rows ({len(z)})."
            )

        classes = np.unique(labels)
        scores = {}
        for col in z.columns:
            values = z[col].to_numpy(dtype=np.float64)
            if not np.isfinite(values).all() or np.std(values) <= 1e-12:
                scores[col] = 0.0
                continue

            best_score = 0.0
            for class_name in classes:
                indicator = (labels == class_name).astype(np.float64)
                if np.std(indicator) <= 1e-12:
                    continue
                corr = np.corrcoef(values, indicator)[0, 1]
                if np.isfinite(corr):
                    best_score = max(best_score, abs(float(corr)))
            scores[col] = best_score

        ranked = sorted(scores, key=scores.get, reverse=True)
        k = len(ranked) if self.top_k is None else max(1, min(int(self.top_k), len(ranked)))
        self.selected_ = ranked[:k]
        self.importance_ = pd.DataFrame({
            "feature": ranked,
            "one_vs_rest_correlation_score": [scores[c] for c in ranked]
        })
        return self

    def transform(self, df):
        x = self._numeric_frame(df)
        # Reindex handles columns missing from a particular daily CSV
        x = x.reindex(columns=self.columns_, fill_value=np.nan)
        x = x.replace([np.inf, -np.inf], np.nan).fillna(self.medians_[self.columns_])
        x = x.clip(self.lower_[self.columns_], self.upper_[self.columns_], axis=1)
        z = ((x - self.means_[self.columns_]) / self.stds_[self.columns_])
        z = z.replace([np.inf, -np.inf], 0).fillna(0)
        return z[self.selected_].to_numpy(dtype=np.float64)

def clean_labels(labels, binary=False):
    values = pd.Series(labels).astype(str).str.strip()
    values = values.replace({"": "UNKNOWN", "nan": "UNKNOWN", "NaN": "UNKNOWN"})
    if binary:
        return np.where(values.str.upper().eq("BENIGN"), "BENIGN", "ATTACK")
    return values.to_numpy()
