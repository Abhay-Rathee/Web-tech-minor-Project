"""
Handwritten Character & Digit Recognition using Deep Learning
=====================================================================
Author  : <Your Name>
College : <Your College Name>
Course  : B.Tech CSE / IT  — Minor Project (3rd Year)
Dataset : MNIST (digits 0-9)  +  EMNIST Letters (A-Z)
Framework: TensorFlow / Keras
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

# ── Optional: suppress TF info logs ──────────────────────────────────────────
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


# ─────────────────────────────────────────────────────────────────────────────
# 1.  DATA LOADING & PRE-PROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def load_mnist():
    """Load and preprocess the MNIST digit dataset."""
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # Normalise pixel values to [0, 1] and add channel dimension
    x_train = x_train.astype("float32") / 255.0
    x_test  = x_test.astype("float32")  / 255.0
    x_train = x_train[..., np.newaxis]   # (60000, 28, 28, 1)
    x_test  = x_test[..., np.newaxis]    # (10000, 28, 28, 1)

    y_train_cat = to_categorical(y_train, 10)
    y_test_cat  = to_categorical(y_test,  10)

    return (x_train, y_train_cat, y_train), (x_test, y_test_cat, y_test)


def load_emnist_letters():
    """
    Load EMNIST Letters via tensorflow_datasets (A-Z, 26 classes).
    Falls back to a synthetic dummy dataset if tensorflow_datasets is not
    installed, so the script still runs without extra downloads.
    """
    try:
        import tensorflow_datasets as tfds
        print("[INFO] Loading EMNIST Letters via tensorflow_datasets …")

        ds_train = tfds.load("emnist/letters", split="train", as_supervised=True)
        ds_test  = tfds.load("emnist/letters", split="test",  as_supervised=True)

        def prepare(ds, n):
            imgs, lbls = [], []
            for img, lbl in ds.take(n):
                imgs.append(img.numpy().astype("float32") / 255.0)
                lbls.append(lbl.numpy() - 1)          # labels 1-26 → 0-25
            imgs = np.array(imgs)
            if imgs.ndim == 3:
                imgs = imgs[..., np.newaxis]
            return imgs, np.array(lbls)

        x_train, y_train = prepare(ds_train, 60000)
        x_test,  y_test  = prepare(ds_test,  10000)

    except Exception:
        print("[WARN] tensorflow_datasets not found — using synthetic dummy data.")
        print("       Install with:  pip install tensorflow-datasets")
        rng = np.random.default_rng(42)
        x_train = rng.random((6000, 28, 28, 1), dtype="float32")
        y_train = rng.integers(0, 26, size=6000)
        x_test  = rng.random((1000, 28, 28, 1), dtype="float32")
        y_test  = rng.integers(0, 26, size=1000)

    y_train_cat = to_categorical(y_train, 26)
    y_test_cat  = to_categorical(y_test,  26)
    return (x_train, y_train_cat, y_train), (x_test, y_test_cat, y_test)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  MODEL ARCHITECTURE  (shared CNN backbone)
# ─────────────────────────────────────────────────────────────────────────────

def build_cnn(num_classes: int, input_shape=(28, 28, 1)) -> keras.Model:
    """
    A compact CNN suitable for 28×28 greyscale images.

    Architecture
    ────────────
    Conv2D(32) → BN → ReLU → MaxPool
    Conv2D(64) → BN → ReLU → MaxPool
    Conv2D(64) → BN → ReLU
    Flatten → Dense(128) → Dropout(0.4) → Dense(num_classes, softmax)
    """
    model = keras.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding="same", input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),

        # Block 2
        layers.Conv2D(64, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),

        # Block 3
        layers.Conv2D(64, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),

        # Classifier head
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation="softmax"),
    ], name=f"CNN_{num_classes}class")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 3.  TRAINING HELPER
# ─────────────────────────────────────────────────────────────────────────────

def train_model(model, x_train, y_train, x_test, y_test,
                epochs=15, batch_size=128, model_name="model"):
    """
    Train with early-stopping + learning-rate reduction on plateau.
    Returns the training History object.
    """
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=f"{model_name}_best.keras",
            monitor="val_accuracy",
            save_best_only=True,
            verbose=0,
        ),
    ]

    print(f"\n{'═'*60}")
    print(f"  Training  →  {model_name}")
    print(f"{'═'*60}")
    model.summary()

    history = model.fit(
        x_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1,
    )

    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\n[RESULT] {model_name}  →  Test Accuracy: {acc*100:.2f}%  |  Loss: {loss:.4f}")
    return history


# ─────────────────────────────────────────────────────────────────────────────
# 4.  VISUALISATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_history(history, title="Training History", save_path=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # Accuracy
    ax1.plot(history.history["accuracy"],     label="Train Accuracy", linewidth=2)
    ax1.plot(history.history["val_accuracy"], label="Val Accuracy",   linewidth=2, linestyle="--")
    ax1.set_title("Model Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Loss
    ax2.plot(history.history["loss"],     label="Train Loss", linewidth=2)
    ax2.plot(history.history["val_loss"], label="Val Loss",   linewidth=2, linestyle="--")
    ax2.set_title("Model Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    path = save_path or f"{title.replace(' ', '_')}.png"
    plt.savefig(path, dpi=150)
    print(f"[PLOT] Saved → {path}")
    plt.show()


def plot_sample_predictions(model, x_test, y_test_raw, class_labels,
                            n=20, title="Sample Predictions", save_path=None):
    """Show a grid of test images with predicted vs true labels."""
    indices   = np.random.choice(len(x_test), n, replace=False)
    imgs      = x_test[indices]
    preds     = model.predict(imgs, verbose=0).argmax(axis=1)
    true_lbls = y_test_raw[indices]

    cols = 5
    rows = n // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, rows * 2.5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    for i, ax in enumerate(axes.flat):
        ax.imshow(imgs[i].squeeze(), cmap="gray")
        pred_lbl = class_labels[preds[i]]
        true_lbl = class_labels[true_lbls[i]]
        color    = "green" if preds[i] == true_lbls[i] else "red"
        ax.set_title(f"P:{pred_lbl}  T:{true_lbl}", color=color, fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    path = save_path or f"{title.replace(' ', '_')}.png"
    plt.savefig(path, dpi=150)
    print(f"[PLOT] Saved → {path}")
    plt.show()


def plot_confusion_matrix(model, x_test, y_test_raw, class_labels,
                          title="Confusion Matrix", save_path=None):
    from sklearn.metrics import confusion_matrix
    import itertools

    preds = model.predict(x_test, verbose=0).argmax(axis=1)
    cm    = confusion_matrix(y_test_raw, preds)

    fig, ax = plt.subplots(figsize=(max(8, len(class_labels)), max(6, len(class_labels) * 0.7)))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.colorbar(im, ax=ax)

    tick_marks = np.arange(len(class_labels))
    ax.set_xticks(tick_marks); ax.set_xticklabels(class_labels, rotation=45, ha="right")
    ax.set_yticks(tick_marks); ax.set_yticklabels(class_labels)

    thresh = cm.max() / 2.0
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black", fontsize=7)

    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    plt.tight_layout()
    path = save_path or f"{title.replace(' ', '_')}.png"
    plt.savefig(path, dpi=150)
    print(f"[PLOT] Saved → {path}")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# 5.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Digit Recognition (MNIST) ────────────────────────────────────────────
    (x_train_d, y_train_d, y_raw_train_d), \
    (x_test_d,  y_test_d,  y_raw_test_d)  = load_mnist()

    digit_labels = [str(i) for i in range(10)]
    digit_model  = build_cnn(num_classes=10)
    hist_digits  = train_model(
        digit_model,
        x_train_d, y_train_d,
        x_test_d,  y_test_d,
        epochs=15, model_name="digit_model"
    )
    digit_model.save("digit_model_final.keras")
    print("[SAVE] digit_model_final.keras")

    plot_training_history(hist_digits, title="Digit Model Training History",
                          save_path="digit_training_history.png")
    plot_sample_predictions(digit_model, x_test_d, y_raw_test_d,
                            digit_labels, title="Digit Sample Predictions",
                            save_path="digit_sample_predictions.png")
    plot_confusion_matrix(digit_model, x_test_d, y_raw_test_d,
                          digit_labels, title="Digit Confusion Matrix",
                          save_path="digit_confusion_matrix.png")

    # ── Character Recognition (EMNIST Letters) ───────────────────────────────
    (x_train_c, y_train_c, y_raw_train_c), \
    (x_test_c,  y_test_c,  y_raw_test_c)  = load_emnist_letters()

    char_labels  = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    char_model   = build_cnn(num_classes=26)
    hist_chars   = train_model(
        char_model,
        x_train_c, y_train_c,
        x_test_c,  y_test_c,
        epochs=15, model_name="char_model"
    )
    char_model.save("char_model_final.keras")
    print("[SAVE] char_model_final.keras")

    plot_training_history(hist_chars, title="Character Model Training History",
                          save_path="char_training_history.png")
    plot_sample_predictions(char_model, x_test_c, y_raw_test_c,
                            char_labels, title="Character Sample Predictions",
                            save_path="char_sample_predictions.png")
    plot_confusion_matrix(char_model, x_test_c, y_raw_test_c,
                          char_labels, title="Character Confusion Matrix",
                          save_path="char_confusion_matrix.png")

    print("\n✅  Training complete.  All models & plots saved.")


if __name__ == "__main__":
    main()
