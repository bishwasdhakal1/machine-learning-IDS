
import argparse
import pandas as pd
from .data_loader import load_cicids
from .preprocessing import Preprocessor, clean_labels
from .models import RandomForestScratch
from .config import DATA_DIR, RANDOM_SEED, TOP_K_FEATURES, TREE_MAX_DEPTH, TREE_MIN_SAMPLES_SPLIT, TREE_MIN_SAMPLES_LEAF, TREE_MAX_FEATURES, FOREST_N_ESTIMATORS
from .train import stratified_split

def main():
    parser = argparse.ArgumentParser(description="Inference demo using a freshly trained Random Forest")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--rows", type=int, default=20000)
    args = parser.parse_args()
    df, _ = load_cicids(args.data_dir, max_rows_per_file=args.rows, max_total_rows=args.rows)
    y = clean_labels(df["Label"])
    df["Label"] = y
    tr, te = stratified_split(y, 0.25, RANDOM_SEED)
    train, test = df.iloc[tr], df.iloc[te]
    prep = Preprocessor(TOP_K_FEATURES).fit(train, y[tr])
    Xtr, Xte = prep.transform(train), prep.transform(test)
    model = RandomForestScratch(n_estimators=FOREST_N_ESTIMATORS, max_depth=TREE_MAX_DEPTH,
        min_samples_split=TREE_MIN_SAMPLES_SPLIT, min_samples_leaf=TREE_MIN_SAMPLES_LEAF,
        max_features=TREE_MAX_FEATURES, seed=RANDOM_SEED).fit(Xtr, y[tr])
    pred = model.predict(Xte)
    output = pd.DataFrame({"actual": y[te], "predicted": pred})
    print(output.head(30).to_string(index=False))
    output.to_csv("results/prediction_demo.csv", index=False)
    print("Saved results/prediction_demo.csv")

if __name__ == "__main__":
    main()
