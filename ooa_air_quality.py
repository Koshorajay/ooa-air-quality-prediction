"""
=============================================================================
  Osprey Optimization Algorithm (OOA) + Bi-LSTM for Air Quality Prediction
=============================================================================

  Based on:
    [1] Dehghani & Trojovský (2023) — Original OOA paper
        doi: 10.3389/fmech.2022.1126450
    [2] Saminathan & Malathy (2024) — OOA + Bi-LSTM for PM2.5
        doi: 10.46488/NEPT.2024.v23i03.033

  Blog post: "How I Used Osprey Optimization to Build a Better Air Quality
              Prediction Model" — Towards Data Science

  Usage:
    1. Place your dataset CSV in the same folder (see DATA LOADING section)
    2. Adjust SEARCH_SPACE bounds if needed
    3. Run:  python ooa_air_quality.py

=============================================================================
"""

# ─── Imports ─────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# TensorFlow / Keras
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Bidirectional, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping


# ─── Configuration ───────────────────────────────────────────────────────────
SEQUENCE_LEN   = 24        # Hours of look-back window
TARGET_COL     = 'pm25'    # Column name for PM2.5 in your CSV
FEATURE_COLS   = ['temperature', 'humidity', 'wind_speed', 'pressure']
TEST_SIZE      = 0.2
VAL_SIZE       = 0.15
RANDOM_SEED    = 42
EPOCHS_PER_FIT = 25        # Epochs per fitness evaluation (keep low for speed)
BATCH_SIZE     = 32

# OOA settings
N_OSPREYS = 20
MAX_ITER  = 50

# Hyperparameter search space: [units, layers, dropout, learning_rate]
SEARCH_SPACE = {
    'lb': [32,  1,  0.00, 0.0001],
    'ub': [256, 4,  0.50, 0.0100],
}


# ─── 1. DATA LOADING & PREPROCESSING ─────────────────────────────────────────
def load_dataset(filepath: str):
    """
    Load and preprocess the air quality dataset.

    Expected CSV columns:
        datetime, temperature, humidity, wind_speed, pressure, pm25
        (column names can be adjusted in the Configuration section above)

    Public datasets you can use:
        - Beijing PM2.5: https://www.kaggle.com/datasets/rupakroy/lstm-datasets-multivariate-univariate
        - India AQI:     https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india
        - US EPA AQI:    https://aqs.epa.gov/aqsweb/airdata/download_files.html
    """
    df = pd.read_csv(filepath, parse_dates=['datetime'])
    df = df.sort_values('datetime').reset_index(drop=True)
    df = df[[TARGET_COL] + FEATURE_COLS].dropna()
    return df


def create_sequences(data: np.ndarray, seq_len: int):
    """Slide a window over the time series to create (X, y) pairs."""
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i : i + seq_len, 1:])  # features
        y.append(data[i + seq_len, 0])        # target: PM2.5
    return np.array(X), np.array(y)


def prepare_data(filepath: str):
    df = load_dataset(filepath)

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    features_scaled = scaler_X.fit_transform(df[FEATURE_COLS].values)
    target_scaled   = scaler_y.fit_transform(df[[TARGET_COL]].values)

    data = np.hstack([target_scaled, features_scaled])
    X, y = create_sequences(data, SEQUENCE_LEN)

    # Train / val / test split (preserves temporal order)
    n         = len(X)
    n_test    = int(n * TEST_SIZE)
    n_val     = int(n * VAL_SIZE)
    n_train   = n - n_test - n_val

    X_train, y_train = X[:n_train],          y[:n_train]
    X_val,   y_val   = X[n_train:n_train+n_val], y[n_train:n_train+n_val]
    X_test,  y_test  = X[n_train+n_val:],    y[n_train+n_val:]

    print(f"Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")
    return X_train, y_train, X_val, y_val, X_test, y_test, scaler_y


# ─── 2. BI-LSTM MODEL BUILDER ─────────────────────────────────────────────────
def build_bilstm(input_shape, units=64, layers=2, dropout=0.2, lr=0.001):
    """
    Build a Bidirectional LSTM model.

    Args:
        input_shape : (sequence_len, n_features)
        units       : LSTM hidden units per layer
        layers      : Number of Bi-LSTM layers
        dropout     : Dropout rate for regularisation
        lr          : Adam learning rate

    Returns:
        Compiled Keras model
    """
    model = Sequential()
    for i in range(int(layers)):
        return_seq = (i < int(layers) - 1)
        if i == 0:
            model.add(Bidirectional(
                LSTM(int(units), return_sequences=return_seq),
                input_shape=input_shape))
        else:
            model.add(Bidirectional(
                LSTM(int(units), return_sequences=return_seq)))
        model.add(Dropout(float(dropout)))
    model.add(Dense(1))
    model.compile(optimizer=Adam(learning_rate=float(lr)), loss='mse')
    return model


# ─── 3. OSPREY OPTIMIZATION ALGORITHM ────────────────────────────────────────
class OspreyOptimizer:
    """
    Osprey Optimization Algorithm — two-phase bio-inspired metaheuristic.

    Phase 1 (Exploration): Agent dives toward global best (best fish seen).
    Phase 2 (Exploitation): Agent refines position around current best.

    Reference: Dehghani & Trojovský (2023), doi:10.3389/fmech.2022.1126450
    """

    def __init__(self, n_ospreys: int, max_iter: int,
                 lb: list, ub: list, seed: int = 42):
        self.n   = n_ospreys
        self.T   = max_iter
        self.lb  = np.array(lb, dtype=float)
        self.ub  = np.array(ub, dtype=float)
        self.dim = len(lb)
        np.random.seed(seed)

    def _clip(self, pos):
        return np.clip(pos, self.lb, self.ub)

    def optimize(self, fitness_fn, verbose: bool = True):
        """
        Run the OOA optimization loop.

        Args:
            fitness_fn : Callable(params) -> float  (lower is better)
            verbose    : Print progress each iteration

        Returns:
            best_params : np.ndarray of optimal hyperparameters
            best_score  : float, best fitness achieved
            history     : list of best scores per iteration
        """
        # ── Initialise population randomly within bounds ──────────────────
        pop    = self.lb + np.random.rand(self.n, self.dim) * (self.ub - self.lb)
        scores = np.array([fitness_fn(p) for p in pop])

        best_idx   = np.argmin(scores)
        best_pos   = pop[best_idx].copy()
        best_score = scores[best_idx]
        history    = [best_score]

        if verbose:
            print(f"  Init  | Best MSE = {best_score:.6f}")

        for t in range(1, self.T + 1):
            for i in range(self.n):

                # ── Phase 1: Exploration (osprey dives toward best fish) ───
                r  = np.random.rand(self.dim)
                I  = np.random.randint(1, 3, size=self.dim).astype(float)
                X1 = self._clip(pop[i] + r * (best_pos - I * pop[i]))
                s1 = fitness_fn(X1)
                if s1 < scores[i]:
                    pop[i], scores[i] = X1, s1

                # ── Phase 2: Exploitation (osprey refines grip) ───────────
                # Lévy-style local step
                lf = 0.01 * (np.random.randn(self.dim) /
                             (np.abs(np.random.randn(self.dim)) + 1e-9))
                X2 = self._clip(
                    pop[i] + lf * (self.lb + np.random.rand(self.dim)
                                   * (self.ub - self.lb)))
                s2 = fitness_fn(X2)
                if s2 < scores[i]:
                    pop[i], scores[i] = X2, s2

            # ── Update global best ────────────────────────────────────────
            idx = np.argmin(scores)
            if scores[idx] < best_score:
                best_score = scores[idx]
                best_pos   = pop[idx].copy()

            history.append(best_score)
            if verbose:
                print(f"  Iter {t:3d}/{self.T} | Best MSE = {best_score:.6f} "
                      f"| Units={int(best_pos[0])} Layers={int(best_pos[1])} "
                      f"Dropout={best_pos[2]:.3f} LR={best_pos[3]:.5f}")

        return best_pos, best_score, history


# ─── 4. FITNESS FUNCTION ──────────────────────────────────────────────────────
# These globals are set before optimization runs (avoids passing data around)
_X_train = _y_train = _X_val = _y_val = _input_shape = None

def fitness(params: np.ndarray) -> float:
    """
    Train a Bi-LSTM with candidate hyperparameters and return validation MSE.
    Each 'osprey' in the population is one call to this function.
    """
    units, layers, dropout, lr = params
    model = build_bilstm(
        input_shape=_input_shape,
        units=units, layers=layers, dropout=dropout, lr=lr)
    es = EarlyStopping(patience=3, restore_best_weights=True, verbose=0)
    model.fit(_X_train, _y_train,
              epochs=EPOCHS_PER_FIT, batch_size=BATCH_SIZE,
              validation_data=(_X_val, _y_val),
              callbacks=[es], verbose=0)
    y_pred = model.predict(_X_val, verbose=0).flatten()
    return mean_squared_error(_y_val, y_pred)


# ─── 5. TRAINING & EVALUATION ─────────────────────────────────────────────────
def train_final_model(best_params, X_train, y_train, X_val, y_val):
    units, layers, dropout, lr = best_params
    print(f"\nTraining final model with optimised hyperparameters:")
    print(f"  Units={int(units)} | Layers={int(layers)} "
          f"| Dropout={dropout:.3f} | LR={lr:.5f}")

    model = build_bilstm(
        input_shape=(X_train.shape[1], X_train.shape[2]),
        units=units, layers=layers, dropout=dropout, lr=lr)

    es = EarlyStopping(patience=10, restore_best_weights=True, verbose=1)
    history = model.fit(
        np.vstack([X_train, X_val]),
        np.hstack([y_train, y_val]),
        epochs=100, batch_size=BATCH_SIZE,
        validation_split=0.1, callbacks=[es], verbose=1)
    return model, history


def evaluate(model, X_test, y_test, scaler_y):
    y_pred_scaled = model.predict(X_test, verbose=0).flatten()
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    y_true = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()

    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_true, y_pred)

    print(f"\n{'='*45}")
    print(f"  Test MSE  : {mse:.4f}")
    print(f"  Test RMSE : {rmse:.4f}")
    print(f"  Test R²   : {r2:.4f}")
    print(f"{'='*45}")
    return y_true, y_pred, {'mse': mse, 'rmse': rmse, 'r2': r2}


# ─── 6. PLOTTING ──────────────────────────────────────────────────────────────
def plot_results(y_true, y_pred, history, save_dir='.'):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('OOA + Bi-LSTM — Air Quality Prediction Results',
                 fontsize=14, fontweight='bold', color='#1a5c36')

    # Plot 1: Predicted vs Actual
    axes[0].plot(y_true[:200], label='Actual PM2.5',  color='#1a5c36', linewidth=1.5)
    axes[0].plot(y_pred[:200], label='Predicted',     color='#f59e0b', linewidth=1.5, linestyle='--')
    axes[0].set_title('Predicted vs Actual PM2.5 (first 200 test points)')
    axes[0].set_xlabel('Time step'); axes[0].set_ylabel('PM2.5 (μg/m³)')
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[0].spines['top'].set_visible(False)
    axes[0].spines['right'].set_visible(False)

    # Plot 2: OOA convergence curve
    axes[1].plot(history, color='#1a5c36', linewidth=2)
    axes[1].fill_between(range(len(history)), history, alpha=0.15, color='#1a5c36')
    axes[1].set_title('OOA Convergence — Validation MSE vs Iteration')
    axes[1].set_xlabel('Iteration'); axes[1].set_ylabel('Best MSE')
    axes[1].grid(alpha=0.3)
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/ooa_results.png', dpi=150, bbox_inches='tight')
    print(f"Plot saved → {save_dir}/ooa_results.png")
    plt.close()


# ─── 7. MAIN ──────────────────────────────────────────────────────────────────
def main(data_filepath: str = 'air_quality.csv'):
    global _X_train, _y_train, _X_val, _y_val, _input_shape

    print("=" * 55)
    print("  OOA + Bi-LSTM — PM2.5 Prediction Pipeline")
    print("=" * 55)

    # ── Load data ────────────────────────────────────────────────────────────
    print("\n[1/4] Loading and preprocessing data...")
    X_train, y_train, X_val, y_val, X_test, y_test, scaler_y = \
        prepare_data(data_filepath)

    # ── Bind globals for fitness function ────────────────────────────────────
    _X_train, _y_train = X_train, y_train
    _X_val,   _y_val   = X_val,   y_val
    _input_shape       = (X_train.shape[1], X_train.shape[2])

    # ── Run OOA hyperparameter optimisation ──────────────────────────────────
    print("\n[2/4] Running Osprey Optimization Algorithm...")
    print(f"  Population: {N_OSPREYS} ospreys  |  Max iterations: {MAX_ITER}")
    print(f"  Total fitness evaluations: ~{N_OSPREYS * MAX_ITER}\n")

    ooa = OspreyOptimizer(
        n_ospreys=N_OSPREYS,
        max_iter=MAX_ITER,
        lb=SEARCH_SPACE['lb'],
        ub=SEARCH_SPACE['ub'],
    )
    best_params, best_mse, conv_history = ooa.optimize(fitness, verbose=True)

    print(f"\n  Optimization complete. Best validation MSE: {best_mse:.6f}")

    # ── Train final model ────────────────────────────────────────────────────
    print("\n[3/4] Training final model with optimised hyperparameters...")
    final_model, train_history = train_final_model(
        best_params, X_train, y_train, X_val, y_val)

    # ── Evaluate on held-out test set ────────────────────────────────────────
    print("\n[4/4] Evaluating on test set...")
    y_true, y_pred, metrics = evaluate(final_model, X_test, y_test, scaler_y)

    # ── Save outputs ─────────────────────────────────────────────────────────
    final_model.save('ooa_bilstm_model.h5')
    print("Model saved → ooa_bilstm_model.h5")

    plot_results(y_true, y_pred, conv_history)

    return final_model, best_params, metrics


# ─── DEMO MODE (no CSV required) ──────────────────────────────────────────────
def run_demo():
    """
    Quick demo using synthetic data — no CSV needed.
    Runs 5 iterations / 10 ospreys to verify everything works.
    """
    global _X_train, _y_train, _X_val, _y_val, _input_shape

    print("=" * 55)
    print("  DEMO MODE — Synthetic Data (5 iter, 10 ospreys)")
    print("=" * 55)

    np.random.seed(42)
    tf.random.set_seed(42)

    N, S, F = 500, SEQUENCE_LEN, len(FEATURE_COLS)
    X = np.random.randn(N, S, F).astype(np.float32)
    y = np.random.rand(N).astype(np.float32)

    _X_train, _y_train = X[:350], y[:350]
    _X_val,   _y_val   = X[350:425], y[350:425]
    _input_shape = (S, F)

    ooa = OspreyOptimizer(n_ospreys=10, max_iter=5,
                          lb=SEARCH_SPACE['lb'], ub=SEARCH_SPACE['ub'])
    best_params, best_mse, history = ooa.optimize(fitness, verbose=True)

    print(f"\nDemo complete.")
    print(f"Best params  → Units={int(best_params[0])}, "
          f"Layers={int(best_params[1])}, "
          f"Dropout={best_params[2]:.3f}, "
          f"LR={best_params[3]:.5f}")
    print(f"Best val MSE → {best_mse:.6f}")
    print("\nTo use real data: python ooa_air_quality.py --data your_file.csv")


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import sys

    if '--demo' in sys.argv or len(sys.argv) == 1:
        run_demo()
    else:
        # Usage: python ooa_air_quality.py --data path/to/air_quality.csv
        idx = sys.argv.index('--data') if '--data' in sys.argv else None
        filepath = sys.argv[idx + 1] if idx else 'air_quality.csv'
        main(filepath)
