# Network Intrusion Detection with Machine Learning

This project trains and compares five classifiers on CICIDS2017 network-flow CSV files:

- Gaussian Naive Bayes
- Multiclass Logistic Regression (softmax, gradient descent)
- Decision Tree (CART-style Gini splitting)
- Random Forest (bagging + randomized feature subsets)
- Five-layer Neural Network (four ReLU hidden layers + softmax output; NumPy backpropagation and Adam)

Pandas is used for CSV loading, preprocessing and Matplotlib for plots.

## 1. Project layout

```text
Network-Intrusion-Detection/
├── dataset/CICIDS2017/ 
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── metrics.py
│   ├── plots.py
│   ├── train.py
│   └── predict.py
├── results/
├── requirements.txt
└── README.md
```

## 3. Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 4. Run

From the project root:

```bash
python -m src.train
```
Wih --binary it will only have two category attack and benign.
```bash
python -m src.train --binary
```

