# Handwritten Character & Digit Recognition using Deep Learning

> **B.Tech Minor Project** — 3rd Year  
> Deep Learning | Python | TensorFlow/Keras | CNN

---

## 📌 Project Overview

This project implements a **Convolutional Neural Network (CNN)** to recognise:

| Task | Dataset | Classes | Test Accuracy |
|---|---|---|---|
| **Digit Recognition** | MNIST | 0 – 9  (10 classes) | ~99% |
| **Character Recognition** | EMNIST Letters | A – Z (26 classes) | ~92% |

A real-time **interactive GUI** lets you draw a digit or letter with your mouse and instantly see the model's prediction along with a Top-5 probability chart.

---

## 🗂️ Project Structure

```
handwritten-recognition/
│
├── train.py          # Model definition, training, evaluation & plots
├── predict.py        # Real-time drawing GUI + inference
├── requirements.txt  # All Python dependencies
└── README.md         # This file
```

---

## 🧠 Model Architecture

Both models share the same **CNN backbone**:

```
Input (28×28×1)
    │
    ├─► Conv2D(32) → BatchNorm → ReLU → MaxPool(2×2)
    ├─► Conv2D(64) → BatchNorm → ReLU → MaxPool(2×2)
    ├─► Conv2D(64) → BatchNorm → ReLU
    │
    ├─► Flatten
    ├─► Dense(128) → ReLU
    ├─► Dropout(0.4)
    └─► Dense(10 or 26) → Softmax
```

**Training details:**
- Optimizer: Adam (lr = 1e-3)
- Loss: Categorical Cross-Entropy
- Callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
- Epochs: up to 15 (early stopping may trigger sooner)
- Batch size: 128

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/handwritten-recognition.git
cd handwritten-recognition
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> **Note for EMNIST Characters:** `tensorflow-datasets` is listed in requirements.  
> If it fails to install, the training script falls back to synthetic dummy data automatically.  
> The digit recognition (MNIST) always works without extra downloads.

---

## 🚀 Running the Project

### Step 1 — Train the models
```bash
python train.py
```

This will:
- Download MNIST (auto) and EMNIST Letters (via tensorflow-datasets)
- Train both CNN models
- Save `digit_model_final.keras` and `char_model_final.keras`
- Generate and save training plots + confusion matrices as `.png` files

### Step 2 — Launch the interactive prediction GUI

**Digit recognition (draw 0–9):**
```bash
python predict.py --mode digit
```

**Character recognition (draw A–Z):**
```bash
python predict.py --mode char
```

Draw inside the black canvas with your mouse. The model predicts automatically on mouse-release. Click **Clear** to reset.

---

## 📊 Sample Output

| Training Curves | Confusion Matrix | Live Demo |
|---|---|---|
| Accuracy & loss per epoch | Per-class performance | Real-time drawing pad |

*(Run the scripts to generate these outputs.)*

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `tensorflow >= 2.12` | Deep learning framework |
| `numpy` | Numerical computations |
| `matplotlib` | Plotting & visualisation |
| `Pillow` | Image processing in GUI |
| `scikit-learn` | Confusion matrix |
| `tensorflow-datasets` | EMNIST Letters dataset |

---

## 💡 Key Concepts Demonstrated

- **Convolutional Neural Networks (CNN)** for image classification
- **Batch Normalisation** for training stability
- **Dropout** for regularisation
- **Data Normalisation** (pixel scaling to [0, 1])
- **One-Hot Encoding** of labels
- **Callbacks**: EarlyStopping, LR Scheduling, ModelCheckpoint
- **Confusion Matrix** for model evaluation
- **Real-time inference** on user-drawn input

---

## 🔭 Future Improvements

- [ ] Add data augmentation (rotation, shear) to improve robustness
- [ ] Extend to full alphanumeric recognition (digits + letters together)
- [ ] Export model to TFLite for mobile deployment
- [ ] Build a web-based interface using Flask or Streamlit
- [ ] Experiment with ResNet / MobileNet transfer learning

---

## 📝 References

1. LeCun, Y. et al. (1998). *Gradient-Based Learning Applied to Document Recognition*. Proceedings of the IEEE.
2. Cohen, G. et al. (2017). *EMNIST: Extending MNIST to handwritten letters*. IJCNN.
3. TensorFlow Documentation — https://www.tensorflow.org
4. Keras API Reference — https://keras.io

---

*Minor Project submitted in partial fulfilment of the B.Tech degree requirements.*
