import tkinter as tk
from tkinter import ttk, messagebox

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


TRAIN_TEXTS = [
    "Government announces new education funding plan after official meeting",
    "Health ministry releases verified report about hospital expansion",
    "Central bank publishes official inflation statistics for this month",
    "University announces research partnership with technology company",
    "Police confirm investigation details in official press statement",
    "Scientists publish peer reviewed study about renewable energy",
    "Local council approves infrastructure project after public hearing",
    "Official weather agency warns about heavy rainfall this weekend",
    "Breaking celebrity secretly controls the world economy from hidden island",
    "Miracle pill cures all diseases overnight according to anonymous source",
    "Shocking news government gives free cars to everyone tomorrow",
    "Scientists confirm aliens built famous historical monuments last week",
    "Bank will delete all customer loans today according to viral post",
    "Anonymous insider says phones will stop working permanently tonight",
    "Secret food makes people live forever according to social media claims",
    "Unverified report says exams are cancelled across all universities"
]

TRAIN_LABELS = [
    "Real", "Real", "Real", "Real", "Real", "Real", "Real", "Real",
    "Fake", "Fake", "Fake", "Fake", "Fake", "Fake", "Fake", "Fake"
]


class FakeNewsApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Fake News Detector GUI")
        self.root.geometry("820x620")
        self.root.configure(bg="#111827")

        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        X = self.vectorizer.fit_transform(TRAIN_TEXTS)

        self.model = LogisticRegression(max_iter=1000)
        self.model.fit(X, TRAIN_LABELS)

        self.result = tk.StringVar(value="Enter a news text and click Analyze.")
        self.confidence = tk.StringVar(value="Confidence: -")

        self.build_ui()

    def build_ui(self):
        tk.Label(
            self.root,
            text="Fake News Detector",
            font=("Segoe UI", 24, "bold"),
            fg="white",
            bg="#111827"
        ).pack(pady=20)

        tk.Label(
            self.root,
            text="News Text",
            font=("Segoe UI", 13, "bold"),
            fg="white",
            bg="#111827"
        ).pack(anchor="w", padx=30)

        self.text_box = tk.Text(
            self.root,
            height=10,
            font=("Segoe UI", 12),
            bg="#1f2937",
            fg="white",
            insertbackground="white",
            wrap="word"
        )
        self.text_box.pack(fill="both", expand=True, padx=30, pady=10)

        button_frame = tk.Frame(self.root, bg="#111827")
        button_frame.pack(pady=10)

        ttk.Button(button_frame, text="Analyze", command=self.predict).pack(side="left", padx=5)
        ttk.Button(button_frame, text="Clear", command=self.clear).pack(side="left", padx=5)
        ttk.Button(button_frame, text="Load Sample", command=self.load_sample).pack(side="left", padx=5)

        tk.Label(
            self.root,
            textvariable=self.result,
            font=("Segoe UI", 17, "bold"),
            fg="#38bdf8",
            bg="#111827"
        ).pack(pady=12)

        tk.Label(
            self.root,
            textvariable=self.confidence,
            font=("Segoe UI", 12),
            fg="#e5e7eb",
            bg="#111827"
        ).pack()

    def predict(self):
        text = self.text_box.get("1.0", tk.END).strip()
        if not text:
            messagebox.showwarning("Missing Text", "Please enter news text first.")
            return

        X_test = self.vectorizer.transform([text])
        prediction = self.model.predict(X_test)[0]

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X_test)[0]
            classes = list(self.model.classes_)
            confidence = probs[classes.index(prediction)] * 100
        else:
            confidence = 0

        self.result.set(f"Prediction: {prediction}")
        self.confidence.set(f"Confidence: {confidence:.2f}%")

    def clear(self):
        self.text_box.delete("1.0", tk.END)
        self.result.set("Enter a news text and click Analyze.")
        self.confidence.set("Confidence: -")

    def load_sample(self):
        sample = "Government announces official plan to increase technology training programs in universities."
        self.text_box.delete("1.0", tk.END)
        self.text_box.insert(tk.END, sample)


if __name__ == "__main__":
    root = tk.Tk()
    app = FakeNewsApp(root)
    root.mainloop()
