import tkinter as tk
from tkinter import messagebox
import pandas as pd
import os

PREDICTIONS_FILE = "realtime_fraud_detection_results.csv"
FEEDBACK_FILE = "feedback/fraud_feedback.csv"

os.makedirs("feedback", exist_ok=True)

# Load predictions
preds = pd.read_csv(PREDICTIONS_FILE)
if os.path.exists(FEEDBACK_FILE):
    reviewed = pd.read_csv(FEEDBACK_FILE)['transaction_id'].tolist()
    preds = preds[~preds['transaction_id'].isin(reviewed)]
preds = preds.reset_index(drop=True)

class FeedbackApp:
    def __init__(self, master, data):
        self.master = master
        self.data = data
        self.idx = 0

        master.title("Fraud Feedback Review")
        self.frame = tk.Frame(master)
        self.frame.pack(padx=10, pady=10)

        self.text = tk.Text(self.frame, width=60, height=15, wrap=tk.WORD, font=("Arial", 10))
        self.text.grid(row=0, column=0, columnspan=3, pady=5)

        self.label = tk.Label(self.frame, text="Is this actually fraud?")
        self.label.grid(row=1, column=0, sticky="w")

        self.var = tk.StringVar(value="skip")
        tk.Radiobutton(self.frame, text="Fraud", variable=self.var, value="1").grid(row=1, column=1)
        tk.Radiobutton(self.frame, text="Not Fraud", variable=self.var, value="0").grid(row=1, column=2)
        tk.Radiobutton(self.frame, text="Skip", variable=self.var, value="skip").grid(row=1, column=3)

        tk.Label(self.frame, text="Reviewer:").grid(row=2, column=0, sticky="w")
        self.reviewer_entry = tk.Entry(self.frame)
        self.reviewer_entry.grid(row=2, column=1, columnspan=2, sticky="we")

        tk.Label(self.frame, text="Comments:").grid(row=3, column=0, sticky="w")
        self.comments_entry = tk.Entry(self.frame, width=40)
        self.comments_entry.grid(row=3, column=1, columnspan=2, sticky="we")

        self.save_btn = tk.Button(self.frame, text="Save Feedback", command=self.save_feedback)
        self.save_btn.grid(row=4, column=0, pady=10)
        self.next_btn = tk.Button(self.frame, text="Next", command=self.next_record)
        self.next_btn.grid(row=4, column=1, pady=10)
        self.quit_btn = tk.Button(self.frame, text="Quit", command=master.quit)
        self.quit_btn.grid(row=4, column=2, pady=10)

        self.show_record()

    def show_record(self):
        if self.idx >= len(self.data):
            self.text.delete(1.0, tk.END)
            self.text.insert(tk.END, "No more transactions to review.")
            self.save_btn.config(state=tk.DISABLED)
            self.next_btn.config(state=tk.DISABLED)
            return
        record = self.data.iloc[self.idx]
        self.text.delete(1.0, tk.END)
        for k, v in record.items():
            self.text.insert(tk.END, f"{k}: {v}\n")
        self.var.set("skip")
        self.reviewer_entry.delete(0, tk.END)
        self.comments_entry.delete(0, tk.END)

    def save_feedback(self):
        if self.var.get() == "skip":
            messagebox.showinfo("Info", "Skipped. Click Next to continue.")
            return
        reviewer = self.reviewer_entry.get().strip()
        if not reviewer:
            messagebox.showwarning("Warning", "Please enter reviewer name.")
            return
        comments = self.comments_entry.get().strip()
        record = self.data.iloc[self.idx]
        feedback_line = f"{record['transaction_id']},{self.var.get()},{reviewer},{comments}\n"
        header = not os.path.exists(FEEDBACK_FILE)
        with open(FEEDBACK_FILE, "a") as f:
            if header:
                f.write("transaction_id,is_fraud_feedback,reviewer,comments\n")
            f.write(feedback_line)
        messagebox.showinfo("Saved", "Feedback saved!")
        self.next_record()

    def next_record(self):
        self.idx += 1
        self.show_record()

if __name__ == "__main__":
    root = tk.Tk()
    app = FeedbackApp(root, preds)
    root.mainloop()
