import numpy as np
import pandas as pd

def classification_metrics(y_true, y_pred, positive_label="ATTACK"):
    labels = np.unique(np.concatenate([y_true, y_pred]))

    rows = []
    for label in labels:
        tp = np.sum((y_true == label) & (y_pred == label))
        fp = np.sum((y_true != label) & (y_pred == label))
        fn = np.sum((y_true == label) & (y_pred != label))
        support = np.sum(y_true == label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
        rows.append({"class": label, "precision": precision, "recall": recall,
                     "f1_score": f1, "support": int(support)})


    report = pd.DataFrame(rows)
    accuracy = float(np.mean(y_true == y_pred))

    macro_f1 = float(report["f1_score"].mean()) if len(report) else 0.0
    total = report["support"].sum()
    weighted_f1 = float((report["f1_score"] * report["support"]).sum()/total) if total else 0.0

    # Binary attack metrics: BENIGN is the negative class, all other labels are attacks.
    true_attack = y_true != "BENIGN"
    pred_attack = y_pred != "BENIGN"
    
    tp = int(np.sum(true_attack & pred_attack))
    fp = int(np.sum(~true_attack & pred_attack))
    fn = int(np.sum(true_attack & ~pred_attack))
    tn = int(np.sum(~true_attack & ~pred_attack))
    attack_recall = tp/(tp+fn) if tp+fn else 0.0
    false_positive_rate = fp/(fp+tn) if fp+tn else 0.0
    return {
        "accuracy": accuracy, "macro_f1": macro_f1, "weighted_f1": weighted_f1,
        "attack_recall": attack_recall, "false_positive_rate": false_positive_rate,
        "confusion_labels": labels, "confusion_matrix": _confusion(y_true, y_pred, labels),
        "report": report
    }

def _confusion(y_true, y_pred, labels):
    lookup = {v:i for i,v in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for a,b in zip(y_true, y_pred):
        matrix[lookup[a], lookup[b]] += 1
    return matrix
