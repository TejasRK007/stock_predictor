import tkinter as tk
from tkinter import filedialog
import threading
import customtkinter as ctk
import os

# Assuming stock_predictor.py and its functions are available
from stock_predictor import (
    load_custom_stock_data,
    add_technical_features,
    clean_data,
    prepare_model_data,
    train_and_predict_rf
)

# --- CUSTOMTKINTER THEME SETUP ---
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

# --- REFINED COLOR PALETTE ---
# A modern, professional dark theme
BG_COLOR = "#121212"        # Dark charcoal, almost black
CARD_COLOR = "#1e1e1e"      # Slightly lighter than BG for cards
ACCENT_COLOR = "#9e9e9e"    # Soft, elegant purple for accents
SUCCESS_COLOR = "#03dac6"   # A cool, vibrant green-blue
ERROR_COLOR = "#cf6679"     # A subtle red for errors
TEXT_COLOR = "#ffffff"      # Pure white for main text
SUBTLE_TEXT_COLOR = "#b0b0b0" # Lighter gray for hints
LOG_BG = "#2a2a2a"          # A different dark gray for the log

# ---------------------------
# CustomTkinter UI
# ---------------------------
root = ctk.CTk()
root.title("📈 Stock Price Predictor")
root.geometry("800x600")
root.grid_columnconfigure(0, weight=1)
# Grid configuration for the three main rows
root.grid_rowconfigure(0, weight=0) # Header
root.grid_rowconfigure(1, weight=0) # Progress bar
root.grid_rowconfigure(2, weight=1) # Main content
root.configure(fg_color=BG_COLOR)

# --- FONT DEFINITIONS ---
# Define fonts AFTER the root window is created
HEADER_FONT = ctk.CTkFont(family="Roboto", size=24, weight="bold")
STOCK_NAME_FONT = ctk.CTkFont(family="Roboto", size=20, weight="bold")
LABEL_FONT = ctk.CTkFont(family="Roboto", size=14)
VALUE_FONT = ctk.CTkFont(family="Roboto", size=48, weight="bold")
BUTTON_FONT = ctk.CTkFont(family="Roboto", size=14, weight="bold")
LOG_FONT = ctk.CTkFont(family="Consolas", size=11)

# ---------------------------
# Helper Functions
# ---------------------------
def log_message(msg, color="general"):
    """Inserts a color-coded message into the log box."""
    tag_name = ""
    if color == "success":
        tag_name = "success_tag"
    elif color == "error":
        tag_name = "error_tag"
    elif color == "info":
        tag_name = "info_tag"
    else:
        tag_name = "general_tag"

    log_box.insert(ctk.END, msg + "\n", tag_name)
    log_box.see(ctk.END)

def run_prediction(file_path):
    """Handles the full prediction workflow in a separate thread."""
    try:
        # Extract stock name from file path
        stock_name = os.path.splitext(os.path.basename(file_path))[0]

        log_message(f"📁 Selected file: {file_path}", "info")
        log_message("📊 Loading data...", "general")

        df = load_custom_stock_data(file_path)
        last_close = df['Close'].iloc[-1]

        log_message(f"📈 Stock: {stock_name}", "info")
        log_message(f"💰 Last Close Price: ₹{last_close:.2f}", "info")

        log_message("⚙️ Adding technical features...", "general")
        df = add_technical_features(df)
        df = clean_data(df)

        log_message("🔎 Preparing training data...", "general")
        X, y = prepare_model_data(df)

        log_message("🤖 Training RandomForest model...", "general")
        prediction = train_and_predict_rf(X, y)

        # Calculate profit/loss and set color and text
        profit_loss = prediction - last_close
        pl_color = SUCCESS_COLOR if profit_loss >= 0 else ERROR_COLOR
        pl_text = "Profit" if profit_loss >= 0 else "Loss"

        log_message("✅ Prediction complete!", "success")

        # Update UI in the main thread
        root.after(0, lambda: stock_name_label.configure(text=stock_name))
        root.after(0, lambda: last_close_label.configure(text=f"Last Close: ₹{last_close:.2f}"))
        root.after(0, lambda: prediction_label.configure(text="Predicted Next Close Price"))
        root.after(0, lambda: prediction_value.configure(
            text=f"₹{prediction:.2f}",
            text_color=SUCCESS_COLOR
        ))
        root.after(0, lambda: profit_loss_label.configure(
            text=f"{pl_text}: ₹{abs(profit_loss):.2f}",
            text_color=pl_color
        ))

    except Exception as e:
        log_message(f"❌ Error: {str(e)}", "error")
        root.after(0, lambda: stock_name_label.configure(text="---", text_color=SUBTLE_TEXT_COLOR))
        root.after(0, lambda: last_close_label.configure(text="---", text_color=SUBTLE_TEXT_COLOR))
        root.after(0, lambda: prediction_label.configure(text="Prediction Error", text_color=ERROR_COLOR))
        root.after(0, lambda: prediction_value.configure(text="--", text_color=ERROR_COLOR))
        root.after(0, lambda: profit_loss_label.configure(text="--", text_color=ERROR_COLOR))
    finally:
        # Hide progress bar and re-enable button
        root.after(0, lambda: progress_bar.stop())
        # Use grid_forget instead of pack_forget
        root.after(0, lambda: progress_bar.grid_forget())
        root.after(0, lambda: upload_btn.configure(state=ctk.NORMAL, fg_color=ACCENT_COLOR))

def upload_and_predict():
    """Opens file dialog and starts the prediction process."""
    file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
    if not file_path:
        return

    # Reset UI and disable button
    log_box.delete("1.0", ctk.END)
    stock_name_label.configure(text="", text_color=TEXT_COLOR)
    last_close_label.configure(text="", text_color=SUBTLE_TEXT_COLOR)
    prediction_label.configure(text="Processing...", text_color=SUBTLE_TEXT_COLOR)
    prediction_value.configure(text="--", text_color=SUCCESS_COLOR)
    profit_loss_label.configure(text="", text_color=SUBTLE_TEXT_COLOR)

    # Show and start progress bar using grid
    progress_bar.grid(row=1, column=0, padx=40, pady=(10, 0), sticky="ew")
    progress_bar.start()

    upload_btn.configure(state=ctk.DISABLED, fg_color="#302d33") # Disabled color

    # Run background task
    threading.Thread(target=run_prediction, args=(file_path,), daemon=True).start()


# --- Header Frame (Title and Button) ---
header_frame = ctk.CTkFrame(root, fg_color="transparent")
header_frame.grid(row=0, column=0, padx=40, pady=(40, 20), sticky="ew")
header_frame.grid_columnconfigure(0, weight=1)
header_frame.grid_columnconfigure(1, weight=0)

title_label = ctk.CTkLabel(
    header_frame,
    text="Stock Price Predictor",
    font=HEADER_FONT,
    text_color=TEXT_COLOR
)
title_label.grid(row=0, column=0, sticky="w")

upload_btn = ctk.CTkButton(
    header_frame,
    text="📁 Upload CSV & Predict",
    font=BUTTON_FONT,
    fg_color=ACCENT_COLOR,
    text_color=BG_COLOR,
    hover_color=ACCENT_COLOR, # Hover to be the same color for modern flat look
    command=upload_and_predict
)
upload_btn.grid(row=0, column=1, sticky="e")

# --- Loading Indicator (Progress Bar) ---
progress_bar = ctk.CTkProgressBar(
    master=root,
    mode="indeterminate",
    fg_color=CARD_COLOR,
    progress_color=ACCENT_COLOR
)

# --- Main Content Frame (Prediction Card + Logs) ---
content_frame = ctk.CTkFrame(root, fg_color="transparent")
content_frame.grid(row=2, column=0, padx=40, pady=(0, 40), sticky="nsew")
content_frame.grid_columnconfigure(0, weight=1, minsize=350)
content_frame.grid_columnconfigure(1, weight=2)
content_frame.grid_rowconfigure(0, weight=1)

# Prediction Card (Left)
card_frame = ctk.CTkFrame(
    content_frame,
    fg_color=CARD_COLOR,
    corner_radius=12,
    border_width=1,
    border_color="#3a3a3a"
)
card_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 20))
card_frame.grid_columnconfigure(0, weight=1)
card_frame.grid_rowconfigure(0, weight=1)

# Main prediction content within the card
prediction_content_frame = ctk.CTkFrame(card_frame, fg_color="transparent")
prediction_content_frame.grid(row=0, column=0, padx=20, pady=20, sticky="nsew")
prediction_content_frame.grid_columnconfigure(0, weight=1)
prediction_content_frame.grid_rowconfigure(5, weight=1) # Makes the card fill vertically

stock_name_label = ctk.CTkLabel(
    prediction_content_frame,
    text="",
    font=STOCK_NAME_FONT,
    text_color=TEXT_COLOR
)
stock_name_label.grid(row=0, column=0, pady=(0, 0), sticky="n")

last_close_label = ctk.CTkLabel(
    prediction_content_frame,
    text="",
    font=LABEL_FONT,
    text_color=SUBTLE_TEXT_COLOR
)
last_close_label.grid(row=1, column=0, pady=(0, 20), sticky="n")

prediction_label = ctk.CTkLabel(
    prediction_content_frame,
    text="Upload a file to get started.",
    font=LABEL_FONT,
    text_color=SUBTLE_TEXT_COLOR
)
prediction_label.grid(row=2, column=0, pady=(0, 5), sticky="n")

prediction_value = ctk.CTkLabel(
    prediction_content_frame,
    text="--",
    font=VALUE_FONT,
    text_color=SUCCESS_COLOR
)
prediction_value.grid(row=3, column=0, pady=(0, 5), sticky="n")

profit_loss_label = ctk.CTkLabel(
    prediction_content_frame,
    text="",
    font=LABEL_FONT,
    text_color=SUBTLE_TEXT_COLOR
)
profit_loss_label.grid(row=4, column=0, pady=(0, 0), sticky="n")


# Logs section (Right)
log_frame = ctk.CTkFrame(
    content_frame,
    fg_color=LOG_BG,
    corner_radius=12
)
log_frame.grid(row=0, column=1, sticky="nsew")

log_label = ctk.CTkLabel(
    log_frame,
    text="📜 Process Log",
    font=LABEL_FONT,
    text_color=SUBTLE_TEXT_COLOR
)
log_label.pack(pady=(10, 0))

log_box = ctk.CTkTextbox(
    log_frame,
    wrap="word",
    font=LOG_FONT,
    fg_color=LOG_BG,
    text_color=TEXT_COLOR,
    border_width=0,
    corner_radius=10
)
log_box.pack(fill="both", expand=True, padx=10, pady=10)

# Configure text tags for colored logging
log_box.tag_config("success_tag", foreground=SUCCESS_COLOR)
log_box.tag_config("error_tag", foreground=ERROR_COLOR)
log_box.tag_config("info_tag", foreground=ACCENT_COLOR)
log_box.tag_config("general_tag", foreground=SUBTLE_TEXT_COLOR)

root.mainloop()

