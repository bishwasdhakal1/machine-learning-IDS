import argparse, json, time, platform
from pathlib import Path
import numpy as np
import pandas as pd

from .config import (DATA_DIR, RESULTS_DIR, RANDOM_SEED, TEST_SIZE, TOP_K_FEATURES,
                     TREE_MAX_DEPTH, TREE_MIN_SAMPLES_SPLIT, TREE_MIN_SAMPLES_LEAF,
                     TREE_MAX_FEATURES, FOREST_N_ESTIMATORS, LOGISTIC_EPOCHS,
                     LOGISTIC_LEARNING_RATE, MAX_ROWS_PER_FILE, MAX_TOTAL_ROWS,
                     NN_HIDDEN_LAYERS, NN_EPOCHS, NN_LEARNING_RATE, NN_BATCH_SIZE)
from .data_loader import load_cicids
from .preprocessing import Preprocessor, clean_labels
from .models import (GaussianNaiveBayes, LogisticRegressionScratch,
                     DecisionTreeScratch, RandomForestScratch, NeuralNetworkScratch)
from .metrics import classification_metrics
from .plots import plot_confusion, plot_comparison, plot_feature_importance

def stratified_split(y, test_size=0.25, seed=42):
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        if len(idx) == 1:
            train_idx.extend(idx)
            continue
        n_test = max(1, int(round(len(idx)*test_size)))
        n_test = min(n_test, len(idx)-1)
        test_idx.extend(idx[:n_test]); train_idx.extend(idx[n_test:])
    rng.shuffle(train_idx); rng.shuffle(test_idx)
    return np.asarray(train_idx), np.asarray(test_idx)

def main():
    parser = argparse.ArgumentParser(description="CICIDS2017 intrusion detection using ML from scratch")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--max-rows-per-file", type=int, default=MAX_ROWS_PER_FILE)
    parser.add_argument("--max-total-rows", type=int, default=MAX_TOTAL_ROWS)
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--binary", action="store_true", help="Map BENIGN vs all ATTACK labels")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/6] Loading CICIDS2017 data...")
    df, file_stats = load_cicids(args.data_dir, args.max_rows_per_file, args.max_total_rows)
    labels = clean_labels(df["Label"], binary=args.binary)
    df["Label"] = labels

    # Remove exact duplicate flows before splitting.
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    labels = df["Label"].to_numpy()
    print(f"[DATA] Removed {before-len(df):,} duplicate rows; usable rows: {len(df):,}")
    print("[DATA] Class distribution:")
    print(pd.Series(labels).value_counts().to_string())

    print("[2/6] Creating stratified train/test split...")
    train_idx, test_idx = stratified_split(labels, args.test_size, RANDOM_SEED)
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    y_train, y_test = labels[train_idx], labels[test_idx]

    print("[3/6] Fitting preprocessing on training data only...")
    prep = Preprocessor(top_k=TOP_K_FEATURES)
    prep.fit(train_df, y_train)
    X_train = prep.transform(train_df)
    X_test = prep.transform(test_df)
    print(f"[DATA] Train={X_train.shape}, test={X_test.shape}, classes={len(np.unique(y_train))}")
    prep.importance_.to_csv(RESULTS_DIR/"feature_selection_ranking.csv", index=False)

    models = {
        "GaussianNB": GaussianNaiveBayes(),
        "LogisticRegression": LogisticRegressionScratch(
            epochs=LOGISTIC_EPOCHS, learning_rate=LOGISTIC_LEARNING_RATE, seed=RANDOM_SEED),
        "DecisionTree": DecisionTreeScratch(
            max_depth=TREE_MAX_DEPTH, min_samples_split=TREE_MIN_SAMPLES_SPLIT,
            min_samples_leaf=TREE_MIN_SAMPLES_LEAF, max_features=None, seed=RANDOM_SEED),
        "RandomForest": RandomForestScratch(
            n_estimators=FOREST_N_ESTIMATORS, max_depth=TREE_MAX_DEPTH,
            min_samples_split=TREE_MIN_SAMPLES_SPLIT, min_samples_leaf=TREE_MIN_SAMPLES_LEAF,
            max_features=TREE_MAX_FEATURES, seed=RANDOM_SEED),
        "NeuralNetwork": NeuralNetworkScratch(
            hidden_layers=NN_HIDDEN_LAYERS, epochs=NN_EPOCHS,
            learning_rate=NN_LEARNING_RATE, batch_size=NN_BATCH_SIZE,
            seed=RANDOM_SEED)
    }

    print("[4/6] Training and evaluating models...")
    summary, forest_features = [], None
    for name, model in models.items():
        print(f"\n[MODEL] {name}")
        start = time.perf_counter()
        model.fit(X_train, y_train)
        train_seconds = time.perf_counter() - start
        start = time.perf_counter()
        pred = model.predict(X_test)
        predict_seconds = time.perf_counter() - start

        result = classification_metrics(y_test, pred)
        row = {
            "model": name, "accuracy": result["accuracy"], "macro_f1": result["macro_f1"],
            "weighted_f1": result["weighted_f1"], "attack_recall": result["attack_recall"],
            "false_positive_rate": result["false_positive_rate"],
            "training_seconds": train_seconds, "prediction_seconds": predict_seconds
        }
        summary.append(row)
        safe_name = name.lower()
        result["report"].to_csv(RESULTS_DIR/f"classification_report_{safe_name}.csv", index=False)
        plot_confusion(result["confusion_matrix"], result["confusion_labels"],
                       RESULTS_DIR/f"confusion_matrix_{safe_name}.png",
                       f"{name} confusion matrix")
        print("  " + " | ".join(f"{k}={v:.4f}" for k,v in row.items() if k not in ("model",)))

        if name == "RandomForest":
            importances = model.feature_importances_
            forest_features = pd.DataFrame({"feature": prep.selected_, "importance": importances})
            forest_features.sort_values("importance", ascending=False).to_csv(
                RESULTS_DIR/"feature_importance.csv", index=False)
            plot_feature_importance(forest_features, RESULTS_DIR/"feature_importance.png")

    print("\n[5/6] Saving comparison...")
    pd.DataFrame(summary).to_csv(RESULTS_DIR/"model_comparison.csv", index=False)
    plot_comparison(summary, RESULTS_DIR/"model_comparison.png")

    run_info = {
        "dataset": "CICIDS2017", "binary_mode": args.binary,
        "total_rows_after_deduplication": int(len(df)),
        "train_rows": int(len(train_idx)), "test_rows": int(len(test_idx)),
        "features_before_selection": int(len(prep.columns_)),
        "features_used": int(len(prep.selected_)),
        "selected_features": prep.selected_,
        "class_distribution": {str(k): int(v) for k,v in pd.Series(labels).value_counts().items()},
        "files": file_stats, "seed": RANDOM_SEED, "test_size": args.test_size,
        "max_rows_per_file": args.max_rows_per_file, "max_total_rows": args.max_total_rows,
        "python_version": platform.python_version(), "results": summary
    }
    with open(RESULTS_DIR/"run_summary.json", "w") as f:
        json.dump(run_info, f, indent=2)
    print("[6/6] Finished. Results saved to:", RESULTS_DIR)
    print(pd.DataFrame(summary).sort_values("macro_f1", ascending=False).to_string(index=False))

if __name__ == "__main__":
    main()
