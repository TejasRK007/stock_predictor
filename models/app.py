import tkinter as tk
from tkinter import filedialog, scrolledtext
import threading
# Assuming stock_predictor.py and its functions are available
from stock_predictor import (
    load_custom_stock_data,
    add_technical_features,
    clean_data,
    prepare_model_data,
    train_and_predict_rf
)

# --- COLOR PALETTE ---
BG_COLOR = "#1c1f26"        # Deep charcoal
CARD_COLOR = "#23272e"      # Slightly lighter card background
ACCENT_COLOR = "#4a86e8"    # Vibrant blue for accents
SUCCESS_COLOR = "#34b27a"   # Calming green
ERROR_COLOR = "#e74c3c"     # Red for errors
TEXT_COLOR = "#e0e0e0"      # Off-white for general text
SUBTLE_TEXT_COLOR = "#a0a0a0" # Lighter gray for hints
LOG_BG = "#2a2e37"          # Darker log background

# ---------------------------
# Helper Functions
# ---------------------------
def log_message(msg):
    """Inserts a message into the log box."""
    log_box.insert(tk.END, msg + "\n")
    log_box.see(tk.END)

def run_prediction(file_path):
    """Handles the full prediction workflow in a separate thread."""
    try:
        log_message(f"📁 Selected file: {file_path}")
        log_message("📊 Loading data...")
        
        df = load_custom_stock_data(file_path)

        log_message("⚙️ Adding technical features...")
        df = add_technical_features(df)
        df = clean_data(df)

        log_message("🔎 Preparing training data...")
        X, y = prepare_model_data(df)

        log_message("🤖 Training RandomForest model...")
        prediction = train_and_predict_rf(X, y)

        log_message("✅ Prediction complete!")

        # Update UI in the main thread
        root.after(0, lambda: prediction_value.config(
            text=f"₹{prediction:.2f}",
            fg=SUCCESS_COLOR
        ))
        root.after(0, lambda: prediction_label.config(
            text="Predicted Next Close Price",
            fg=TEXT_COLOR
        ))

    except Exception as e:
        log_message(f"❌ Error: {str(e)}")
        root.after(0, lambda: prediction_label.config(text="Prediction Error", fg=ERROR_COLOR))
        root.after(0, lambda: prediction_value.config(text="--", fg=ERROR_COLOR))
    finally:
        root.after(0, lambda: loading_label.config(text=""))
        root.after(0, lambda: upload_btn.config(state=tk.NORMAL, bg=ACCENT_COLOR, fg=BG_COLOR))


def upload_and_predict():
    """Opens file dialog and starts the prediction process."""
    file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
    if not file_path:
        return

    # Reset UI and disable button
    log_box.delete(1.0, tk.END)
    prediction_label.config(text="")
    prediction_value.config(text="")
    loading_label.config(text="⏳ Processing... please wait")
    upload_btn.config(state=tk.DISABLED, bg=SUBTLE_TEXT_COLOR, fg=BG_COLOR) # Visual feedback

    # Run background task
    threading.Thread(target=run_prediction, args=(file_path,), daemon=True).start()


# ---------------------------
# Tkinter UI
# ---------------------------
root = tk.Tk()
root.title("📈 Stock Price Predictor")
root.geometry("750x550")
root.configure(bg=BG_COLOR)
# Use a custom font if available, otherwise fallback to Helvetica
try:
    from tkinter.font import Font
    custom_font = Font(family="Fira Code", size=10)
except ImportError:
    custom_font = "Helvetica"

# --- Header Frame (Title and Button) ---
header_frame = tk.Frame(root, bg=BG_COLOR)
header_frame.pack(fill=tk.X, expand=False, padx=20, pady=(20, 10))

title_label = tk.Label(
    header_frame,
    text="📈 Stock Price Predictor",
    font=("Helvetica", 22, "bold"),
    fg=TEXT_COLOR,
    bg=BG_COLOR
)
title_label.pack(side=tk.LEFT)

upload_btn = tk.Button(
    header_frame,
    text="📁 Upload CSV & Predict",
    font=("Helvetica", 11, "bold"),
    bg=ACCENT_COLOR,
    fg=BG_COLOR,
    activebackground=TEXT_COLOR,
    activeforeground=BG_COLOR,
    padx=15, pady=8,
    relief="flat",
    cursor="hand2",
    command=upload_and_predict
)
upload_btn.pack(side=tk.RIGHT)

# --- Loading Indicator ---
loading_label = tk.Label(
    root,
    text="",
    font=("Helvetica", 10, "italic"),
    fg="#f1c40f",
    bg=BG_COLOR
)
loading_label.pack(pady=(0, 10))

# --- Main Content Frame (Prediction Card + Logs) ---
content_frame = tk.Frame(root, bg=BG_COLOR)
content_frame.pack(fill="both", expand=True, padx=20, pady=10)

# Prediction Card (No LabelFrame, use a simple Frame for compactness)
card_frame = tk.Frame(
    content_frame, 
    bg=CARD_COLOR, 
    bd=0,
    padx=30, pady=20,
    relief="flat"
)
card_frame.pack(fill=tk.X, expand=False, pady=(0, 15))

prediction_label = tk.Label(
    card_frame,
    text="Upload a file to get started.",
    font=("Helvetica", 14, "bold"),
    fg=SUBTLE_TEXT_COLOR,
    bg=CARD_COLOR
)
prediction_label.pack(pady=5)

prediction_value = tk.Label(
    card_frame,
    text="--",
    font=("Helvetica", 32, "bold"),
    fg=SUCCESS_COLOR,
    bg=CARD_COLOR
)
prediction_value.pack()

# --- Logs section ---
log_frame = tk.LabelFrame(
    content_frame,
    text="📜 Process Log",
    font=("Helvetica", 11, "bold"),
    bg=BG_COLOR,
    fg=SUBTLE_TEXT_COLOR,
    labelanchor="n",
    padx=10, pady=5
)
log_frame.pack(fill="both", expand=True, pady=(5, 10))

log_box = scrolledtext.ScrolledText(
    log_frame,
    wrap=tk.WORD,
    width=60,
    height=8,
    font=("Consolas", 10),
    bg=LOG_BG,
    fg=TEXT_COLOR,
    insertbackground=TEXT_COLOR,
    selectbackground=ACCENT_COLOR,
    bd=0,
    relief=tk.FLAT
)
log_box.pack(fill="both", expand=True, padx=10, pady=10)

root.mainloop()