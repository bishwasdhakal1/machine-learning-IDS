from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "dataset" / "CICIDS2017"
RESULTS_DIR = PROJECT_ROOT / "results"

RANDOM_SEED = 42
CHUNK_SIZE = 100_000
MAX_ROWS_PER_FILE = 50_000
MAX_TOTAL_ROWS = 150_000
TEST_SIZE = 0.25

#  integer to select top-k features using training data only
# None keeps all usable numeric features
TOP_K_FEATURES = 40

# Training limits
TREE_MAX_DEPTH = 12
TREE_MIN_SAMPLES_SPLIT = 20
TREE_MIN_SAMPLES_LEAF = 10
TREE_MAX_FEATURES = "sqrt"
FOREST_N_ESTIMATORS = 20
LOGISTIC_EPOCHS = 250
LOGISTIC_LEARNING_RATE = 0.08

# Neural network four hidden layers plus one softmax output layer
NN_HIDDEN_LAYERS = (128, 64, 32, 16)
NN_EPOCHS = 30
NN_LEARNING_RATE = 0.001
NN_BATCH_SIZE = 1024
