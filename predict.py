"""
predict.py  —  Real-time Handwritten Recognition Demo
======================================================
Draw a character or digit in the pop-up canvas.
The model predicts what you wrote and shows the top-5 probabilities.

Usage
─────
    # Digit recognition  (default)
    python predict.py

    # Character recognition
    python predict.py --mode char

    # Use a custom saved model
    python predict.py --mode digit --model path/to/my_model.keras
"""

import argparse
import sys
import numpy as np

# ── Check for required packages before importing ──────────────────────────────
try:
    import tkinter as tk
    from tkinter import ttk, messagebox
except ImportError:
    print("[ERROR] tkinter not found. On Linux run:  sudo apt-get install python3-tk")
    sys.exit(1)

try:
    from PIL import Image, ImageDraw, ImageOps
except ImportError:
    print("[ERROR] Pillow not found.  Install with:  pip install Pillow")
    sys.exit(1)

try:
    import tensorflow as tf
    from tensorflow import keras
except ImportError:
    print("[ERROR] TensorFlow not found.  Install with:  pip install tensorflow")
    sys.exit(1)

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

DIGIT_LABELS = [str(i) for i in range(10)]
CHAR_LABELS  = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

CANVAS_SIZE  = 280   # drawing canvas (pixels)
IMG_SIZE     = 28    # model input size


# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────────────────────

def load_model(mode: str, custom_path: str = None) -> keras.Model:
    """Load a saved Keras model from disk."""
    if custom_path:
        path = custom_path
    else:
        path = "digit_model_final.keras" if mode == "digit" else "char_model_final.keras"

    try:
        model = keras.models.load_model(path)
        print(f"[INFO] Loaded model from '{path}'")
        return model
    except Exception as e:
        raise FileNotFoundError(
            f"Could not load model from '{path}'.\n"
            f"Run  python train.py  first to train and save the models.\n"
            f"Original error: {e}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# IMAGE PRE-PROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_canvas(pil_image: Image.Image) -> np.ndarray:
    """
    Convert the drawing canvas image into a (1, 28, 28, 1) float32 array
    that matches the format expected by the CNN.

    Steps:
        1. Convert to greyscale
        2. Resize to 28×28
        3. Invert (white drawing on black bg  →  black drawing on white bg
           to match MNIST convention)
        4. Normalise to [0, 1]
        5. Add batch + channel dimensions
    """
    gray   = pil_image.convert("L")
    resized = gray.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    inverted = ImageOps.invert(resized)
    arr    = np.array(inverted, dtype="float32") / 255.0
    arr    = arr[np.newaxis, ..., np.newaxis]    # (1, 28, 28, 1)
    return arr


# ─────────────────────────────────────────────────────────────────────────────
# MAIN GUI APPLICATION
# ─────────────────────────────────────────────────────────────────────────────

class RecognitionApp:
    """Tkinter-based drawing pad with real-time CNN predictions."""

    def __init__(self, root: tk.Tk, model: keras.Model, labels: list, mode: str):
        self.root   = root
        self.model  = model
        self.labels = labels
        self.mode   = mode

        self.root.title(f"Handwritten {'Digit' if mode == 'digit' else 'Character'} Recognition")
        self.root.resizable(False, False)

        # PIL image for off-screen drawing
        self.pil_image = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), "black")
        self.draw      = ImageDraw.Draw(self.pil_image)

        self._build_ui()
        self._bind_events()

    # ── UI Construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        PAD = 10

        # ─ Left panel: drawing canvas ─
        left_frame = tk.Frame(self.root, bg="#1e1e2e")
        left_frame.grid(row=0, column=0, padx=PAD, pady=PAD)

        tk.Label(left_frame, text="✏  Draw Here",
                 bg="#1e1e2e", fg="#cdd6f4",
                 font=("Helvetica", 12, "bold")).pack(pady=(0, 6))

        self.canvas = tk.Canvas(left_frame, width=CANVAS_SIZE, height=CANVAS_SIZE,
                                bg="black", cursor="pencil",
                                highlightthickness=2, highlightbackground="#89b4fa")
        self.canvas.pack()

        btn_frame = tk.Frame(left_frame, bg="#1e1e2e")
        btn_frame.pack(pady=8, fill="x")

        tk.Button(btn_frame, text="⟳  Clear", command=self.clear_canvas,
                  bg="#313244", fg="#cdd6f4", activebackground="#45475a",
                  font=("Helvetica", 10), relief="flat", padx=14, pady=6
                  ).pack(side="left", expand=True, fill="x", padx=(0, 4))

        tk.Button(btn_frame, text="🔍 Predict", command=self.predict,
                  bg="#89b4fa", fg="#1e1e2e", activebackground="#b4befe",
                  font=("Helvetica", 10, "bold"), relief="flat", padx=14, pady=6
                  ).pack(side="left", expand=True, fill="x", padx=(4, 0))

        # ─ Right panel: prediction result + bar chart ─
        right_frame = tk.Frame(self.root, bg="#1e1e2e")
        right_frame.grid(row=0, column=1, padx=PAD, pady=PAD, sticky="nsew")

        # Big prediction label
        pred_frame = tk.Frame(right_frame, bg="#313244", bd=0)
        pred_frame.pack(fill="x", pady=(0, 8))

        tk.Label(pred_frame, text="Prediction", bg="#313244", fg="#a6adc8",
                 font=("Helvetica", 10)).pack(pady=(8, 2))

        self.pred_var  = tk.StringVar(value="?")
        self.conf_var  = tk.StringVar(value="—")

        tk.Label(pred_frame, textvariable=self.pred_var, bg="#313244", fg="#cba6f7",
                 font=("Helvetica", 56, "bold")).pack()

        tk.Label(pred_frame, textvariable=self.conf_var, bg="#313244", fg="#a6e3a1",
                 font=("Helvetica", 13)).pack(pady=(0, 10))

        # Matplotlib bar chart inside tkinter
        self.fig, self.ax = plt.subplots(figsize=(4.2, 3.0))
        self.fig.patch.set_facecolor("#1e1e2e")
        self.ax.set_facecolor("#1e1e2e")
        self.ax.tick_params(colors="#cdd6f4", labelsize=8)
        for spine in self.ax.spines.values():
            spine.set_edgecolor("#45475a")
        self.ax.set_xlabel("Class", color="#a6adc8", fontsize=9)
        self.ax.set_ylabel("Probability", color="#a6adc8", fontsize=9)
        self.ax.set_title("Top-5 Probabilities", color="#cdd6f4", fontsize=10)

        self.chart_canvas = FigureCanvasTkAgg(self.fig, master=right_frame)
        self.chart_canvas.get_tk_widget().pack(fill="both", expand=True)

        # Instructions
        tk.Label(right_frame,
                 text="Draw something, then press Predict\nor just release the mouse.",
                 bg="#1e1e2e", fg="#585b70",
                 font=("Helvetica", 9), justify="center").pack(pady=6)

    # ── Event Binding ─────────────────────────────────────────────────────────

    def _bind_events(self):
        self.canvas.bind("<B1-Motion>",        self._on_draw)
        self.canvas.bind("<ButtonRelease-1>",  self._on_release)
        self.prev_x = self.prev_y = None

    def _on_draw(self, event):
        r = 10   # brush radius
        x, y = event.x, event.y
        if self.prev_x and self.prev_y:
            self.canvas.create_line(self.prev_x, self.prev_y, x, y,
                                    fill="white", width=r*2, capstyle=tk.ROUND,
                                    smooth=True)
            self.draw.line([self.prev_x, self.prev_y, x, y],
                           fill="white", width=r*2)
        self.prev_x, self.prev_y = x, y

    def _on_release(self, _event):
        self.prev_x = self.prev_y = None
        self.predict()   # auto-predict on mouse-up

    # ── Actions ───────────────────────────────────────────────────────────────

    def clear_canvas(self):
        self.canvas.delete("all")
        self.pil_image = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), "black")
        self.draw      = ImageDraw.Draw(self.pil_image)
        self.pred_var.set("?")
        self.conf_var.set("—")
        self.ax.cla()
        self.ax.set_facecolor("#1e1e2e")
        self.chart_canvas.draw()

    def predict(self):
        arr   = preprocess_canvas(self.pil_image)
        probs = self.model.predict(arr, verbose=0)[0]

        top_idx  = probs.argsort()[-5:][::-1]
        top_lbls = [self.labels[i] for i in top_idx]
        top_prob = [probs[i]       for i in top_idx]

        best_lbl  = self.labels[probs.argmax()]
        best_conf = probs.max()

        self.pred_var.set(best_lbl)
        self.conf_var.set(f"{best_conf*100:.1f}% confidence")

        # Update chart
        self.ax.cla()
        self.ax.set_facecolor("#1e1e2e")
        colors = ["#cba6f7" if i == 0 else "#89b4fa" for i in range(len(top_lbls))]
        bars   = self.ax.barh(top_lbls[::-1], top_prob[::-1], color=colors[::-1])
        self.ax.set_xlim(0, 1)
        self.ax.tick_params(colors="#cdd6f4", labelsize=9)
        for spine in self.ax.spines.values():
            spine.set_edgecolor("#45475a")
        self.ax.set_xlabel("Probability", color="#a6adc8", fontsize=9)
        self.ax.set_title("Top-5 Probabilities", color="#cdd6f4", fontsize=10)
        for bar, prob in zip(bars, top_prob[::-1]):
            self.ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                         f"{prob*100:.1f}%", va="center", color="#cdd6f4", fontsize=8)
        self.fig.tight_layout()
        self.chart_canvas.draw()


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Handwritten Recognition Demo")
    parser.add_argument("--mode",  choices=["digit", "char"], default="digit",
                        help="Recognition mode: 'digit' (0-9) or 'char' (A-Z)")
    parser.add_argument("--model", default=None,
                        help="Path to a custom .keras model file")
    args = parser.parse_args()

    # ── Load model ────────────────────────────────────────────────────────────
    try:
        model = load_model(args.mode, args.model)
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)

    labels = DIGIT_LABELS if args.mode == "digit" else CHAR_LABELS

    # ── Launch GUI ────────────────────────────────────────────────────────────
    root = tk.Tk()
    root.configure(bg="#1e1e2e")
    app  = RecognitionApp(root, model, labels, args.mode)
    root.mainloop()


if __name__ == "__main__":
    main()
