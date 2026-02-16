# ============================================================
# AI-Based Fake News & Misinformation Detector
# Final Year Major Project - Ultimate Single File Version
# ============================================================

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
from PIL import Image, ImageTk
import pandas as pd
import requests
from bs4 import BeautifulSoup
import shap
import torch
import torch.nn.functional as F
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os

# ============================================================
# GLOBAL VARIABLES
# ============================================================

MODEL_PATH = "bert_fake_news.pt"
model = None
tokenizer = None
trained = False
admin_logs = []

# ============================================================
# DATASET LOADING
# ============================================================

def load_dataset():
    if not os.path.exists("Fake.csv") or not os.path.exists("True.csv"):
        messagebox.showerror("Error", "Fake.csv or True.csv not found!")
        return None

    fake = pd.read_csv("Fake.csv")
    real = pd.read_csv("True.csv")

    fake["label"] = 0
    real["label"] = 1

    df = pd.concat([fake, real])
    df = df[["text", "label"]]
    df = df.dropna().sample(frac=1).reset_index(drop=True)

    admin_logs.append("Dataset loaded and merged.")
    return df

# ============================================================
# TRAIN MODEL
# ============================================================

def train_model():
    global model, tokenizer, trained

    df = load_dataset()
    if df is None:
        return

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42
    )

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BertForSequenceClassification.from_pretrained(
        "bert-base-uncased", num_labels=2
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)

    model.train()

    for text, label in zip(X_train[:1000], y_train[:1000]):
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        labels = torch.tensor([label])
        outputs = model(**inputs, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    model.eval()

    predictions = []
    for text in X_test[:300]:
        inputs = tokenizer(text, return_tensors="pt", truncation=True)
        outputs = model(**inputs)
        pred = torch.argmax(outputs.logits).item()
        predictions.append(pred)

    acc = accuracy_score(y_test[:300], predictions)

    torch.save(model.state_dict(), MODEL_PATH)

    trained = True
    status_label.config(text="🟢 Status: Trained", fg="lightgreen")
    admin_logs.append(f"Model trained. Accuracy: {acc:.2f}")

    messagebox.showinfo("Training Complete", f"Accuracy: {acc:.2f}")

# ============================================================
# LOAD SAVED MODEL
# ============================================================

def load_saved_model():
    global model, tokenizer, trained

    if not os.path.exists(MODEL_PATH):
        messagebox.showerror("Error", "No saved model found.")
        return

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BertForSequenceClassification.from_pretrained(
        "bert-base-uncased", num_labels=2
    )

    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()

    trained = True
    status_label.config(text="🔵 Status: Loaded", fg="cyan")
    admin_logs.append("Saved model loaded.")
    messagebox.showinfo("Success", "Model loaded successfully.")

# ============================================================
# PREDICTION
# ============================================================

def predict_news(text):
    if not trained:
        messagebox.showerror("Error", "Train or load model first.")
        return None

    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    outputs = model(**inputs)
    prediction = torch.argmax(outputs.logits).item()

    result = "REAL NEWS" if prediction == 1 else "FAKE NEWS"
    admin_logs.append(f"Prediction: {result}")
    return result

# ============================================================
# URL EXTRACTOR
# ============================================================

def extract_from_url():
    url = url_entry.get().strip()
    if not url:
        messagebox.showwarning("Warning", "Enter URL.")
        return

    try:
        response = requests.get(url)
        soup = BeautifulSoup(response.text, "html.parser")
        paragraphs = soup.find_all("p")
        text = " ".join([p.text for p in paragraphs])
        text_input.delete("1.0", tk.END)
        text_input.insert(tk.END, text[:3000])
        admin_logs.append("URL extracted successfully.")
    except:
        messagebox.showerror("Error", "Failed to extract URL.")

# ============================================================
# SHAP EXPLAINABILITY
# ============================================================

def explain_prediction():
    if not trained:
        messagebox.showerror("Error", "Train model first.")
        return

    text = text_input.get("1.0", tk.END)

    def predict_fn(texts):
        inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
        outputs = model(**inputs)
        return F.softmax(outputs.logits, dim=1).detach().numpy()

    explainer = shap.Explainer(predict_fn, shap.maskers.Text(tokenizer))
    shap_values = explainer([text])
    shap.plots.text(shap_values[0])

# ============================================================
# ADMIN DASHBOARD
# ============================================================

def open_dashboard():
    dashboard = tk.Toplevel(root)
    dashboard.title("📊 Admin Dashboard")
    dashboard.geometry("600x400")
    dashboard.configure(bg="#1e1e2f")

    tk.Label(dashboard,
             text="📜 System Logs",
             bg="#1e1e2f",
             fg="cyan",
             font=("Segoe UI", 16)).pack(pady=10)

    log_box = scrolledtext.ScrolledText(dashboard,
                                        width=70,
                                        height=18,
                                        bg="#2e2e3e",
                                        fg="white")
    log_box.pack(pady=10)

    for log in admin_logs:
        log_box.insert(tk.END, log + "\n")

# ============================================================
# GUI SETUP WITH IMAGES + EMOJIS
# ============================================================

root = tk.Tk()
root.title("🧠 AI Fake News Detector - Final Year Project")
root.geometry("1150x780")
root.configure(bg="#1e1e2f")

def load_image(path, size):
    img = Image.open(path)
    img = img.resize(size)
    return ImageTk.PhotoImage(img)

banner_img = load_image("banner.png", (128, 128))
real_img = load_image("real.png", (100, 100))
fake_img = load_image("fake.png", (100, 100))
ai_icon = load_image("ai_icon.png", (80, 80))

# Layout
sidebar = tk.Frame(root, bg="#141423", width=260)
sidebar.pack(side="left", fill="y")

main_area = tk.Frame(root, bg="#1e1e2f")
main_area.pack(side="right", expand=True, fill="both")

# Sidebar
tk.Label(sidebar, image=ai_icon, bg="#141423").pack(pady=15)

tk.Label(sidebar,
         text="🛠 Control Panel",
         bg="#141423",
         fg="cyan",
         font=("Segoe UI", 18, "bold")).pack(pady=10)

ttk.Button(sidebar, text="🚀 Train Model", command=train_model).pack(pady=8, padx=20, fill="x")
ttk.Button(sidebar, text="📂 Load Model", command=load_saved_model).pack(pady=8, padx=20, fill="x")
ttk.Button(sidebar, text="📊 Admin Dashboard", command=open_dashboard).pack(pady=8, padx=20, fill="x")
ttk.Button(sidebar, text="🧠 Explain Prediction", command=explain_prediction).pack(pady=8, padx=20, fill="x")

status_label = tk.Label(sidebar,
                        text="🔴 Status: Not Trained",
                        bg="#141423",
                        fg="red",
                        font=("Segoe UI", 11))
status_label.pack(side="bottom", pady=25)

# Main Header
tk.Label(main_area, image=banner_img, bg="#1e1e2f").pack(pady=10)

tk.Label(main_area,
         text="🌐 AI-Based Fake News & Misinformation Detector",
         bg="#1e1e2f",
         fg="cyan",
         font=("Segoe UI", 22, "bold")).pack(pady=10)

tk.Label(main_area, text="🔗 Enter News URL:",
         bg="#1e1e2f", fg="white").pack()

url_entry = tk.Entry(main_area, width=110,
                     bg="#2e2e3e", fg="white")
url_entry.pack(pady=5)

ttk.Button(main_area, text="📥 Extract From URL",
           command=extract_from_url).pack(pady=5)

tk.Label(main_area, text="📄 Or Paste News Content:",
         bg="#1e1e2f", fg="white").pack()

text_input = scrolledtext.ScrolledText(main_area,
                                       width=120,
                                       height=14,
                                       bg="#2e2e3e",
                                       fg="white")
text_input.pack(pady=10)

def analyze_news():
    text = text_input.get("1.0", tk.END).strip()
    if not text:
        messagebox.showwarning("Warning", "Enter text.")
        return

    result = predict_news(text)

    if result == "REAL NEWS":
        result_label.config(text="✅ REAL NEWS", fg="lightgreen")
        result_icon.config(image=real_img)
    else:
        result_label.config(text="❌ FAKE NEWS", fg="red")
        result_icon.config(image=fake_img)

ttk.Button(main_area, text="🔎 Analyze News",
           command=analyze_news).pack(pady=10)

result_label = tk.Label(main_area,
                        text="",
                        bg="#1e1e2f",
                        fg="yellow",
                        font=("Segoe UI", 18, "bold"))
result_label.pack()

result_icon = tk.Label(main_area, bg="#1e1e2f")
result_icon.pack(pady=5)

root.mainloop()
