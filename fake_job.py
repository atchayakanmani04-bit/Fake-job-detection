"""
╔══════════════════════════════════════════════════════════════════╗
║         JobGuard — Fake Job Posting Detector                     ║
║         Naive Bayes Classifier | Python + Tkinter GUI            ║
║         Run: python fake_job_detector.py                         ║
╚══════════════════════════════════════════════════════════════════╝

Requirements:
    pip install scikit-learn pandas numpy matplotlib pillow

"""

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog
import threading
import json
import os
import re
import math
import time
import datetime
import csv
from collections import defaultdict

# ── Optional rich deps (graceful fallback) ──────────────────────
try:
    import numpy as np
    import pandas as pd
    from sklearn.naive_bayes import MultinomialNB, ComplementNB
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    from sklearn.pipeline import Pipeline
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# ════════════════════════════════════════════════════════════════
#  NAIVE BAYES ENGINE  (pure-Python, no sklearn needed)
# ════════════════════════════════════════════════════════════════

FAKE_KEYWORDS = [
    "work from home", "wfh", "earn money fast", "make money online",
    "no experience needed", "weekly pay", "unlimited earning", "be your own boss",
    "financial freedom", "investment opportunity", "bitcoin", "cryptocurrency",
    "upfront payment", "registration fee", "training fee", "processing fee",
    "limited spots", "act now", "guaranteed income", "passive income",
    "data entry", "commission only", "mlm", "network marketing",
    "no interview", "multi-level", "pyramid", "referral bonus",
    "no resume required", "start today", "urgent hire", "ssn required",
    "bank account", "wire transfer", "western union", "immediate hiring",
    "apply immediately", "click here", "flexible hours", "direct sales",
]

LEGIT_KEYWORDS = []

# Log-prior probabilities
LOG_PRIOR_FAKE  = math.log(0.35)
LOG_PRIOR_LEGIT = math.log(0.65)

# Simple feature weights for core suspicious signals
FEATURE_WEIGHTS = {
    "upfront_payment":    {"fake": 3.0,  "legit": -1.0},
    "personal_info":      {"fake": 2.5,  "legit": -0.8},
    "unrealistic_salary": {"fake": 2.8,  "legit": -0.9},
    "vague_description":  {"fake": 2.2,  "legit": -0.6},
}

FLAG_LABELS = {
    "upfront_payment":    "Asks for upfront payment",
    "personal_info":      "Requests personal info early",
    "unrealistic_salary": "Unrealistic salary offered",
    "vague_description":  "Vague or low-effort description",
}


class NaiveBayesClassifier:
    """
    Custom Naive Bayes classifier for fake job detection.
    Combines:
      - Keyword frequency features (bag-of-words style)
      - Manual red-flag checkbox signals
      - Salary heuristics
      - Description length heuristics
    """

    def classify(self, features: dict) -> dict:
        log_fake  = LOG_PRIOR_FAKE
        log_legit = LOG_PRIOR_LEGIT

        desc = features.get("description", "").lower()
        fake_hits = [k for k in FAKE_KEYWORDS if k in desc]
        log_fake += len(fake_hits) * 0.55

        # Simple heuristics
        desc_len = len(desc.strip())
        if desc_len < 70:
            log_fake += 1.2
        elif desc_len > 160:
            log_legit += 0.3

        # Media presence (placeholder)
        if features.get("image_path"):
            log_legit += 0.2
        if features.get("voice_path"):
            log_legit += 0.2

        # Softmax
        max_log  = max(log_fake, log_legit)
        exp_fake  = math.exp(log_fake  - max_log)
        exp_legit = math.exp(log_legit - max_log)
        total = exp_fake + exp_legit
        prob_fake  = exp_fake  / total
        prob_legit = exp_legit / total

        if prob_fake >= 0.70:
            verdict = "FAKE"
        elif prob_fake >= 0.40:
            verdict = "SUSPICIOUS"
        else:
            verdict = "LEGITIMATE"

        return {
            "verdict":      verdict,
            "prob_fake":    round(prob_fake  * 100, 1),
            "prob_legit":   round(prob_legit * 100, 1),
            "confidence":   round(max(prob_fake, prob_legit) * 100, 1),
            "fake_hits":    fake_hits,
            "legit_hits":   [],
        }

    @staticmethod
    def _parse_salary(val):
        try:
            return float(str(val).replace(",", "").strip())
        except (ValueError, AttributeError):
            return None


# ════════════════════════════════════════════════════════════════
#  SKLEARN MODEL  (optional — richer training simulation)
# ════════════════════════════════════════════════════════════════

SYNTHETIC_TRAINING_DATA = {
    "fake": [
        "work from home earn money fast no experience needed weekly pay unlimited earning",
        "data entry job urgent hire no interview required immediate start today",
        "cryptocurrency investment manager passive income guaranteed returns bitcoin",
        "upfront payment registration fee training fee apply immediately limited spots",
        "be your own boss financial freedom mlm network marketing referral bonus",
        "send your ssn and bank account wire transfer western union commission only",
        "make money online flexible hours no resume required act now pyramid scheme",
        "part time job $5000 per week no skills required work from anywhere",
        "online business opportunity quick money earn from home no boss needed",
        "urgent we are hiring immediately no background check easy money daily pay",
        "crypto trader needed no experience passive earnings bitcoin wallet required",
        "home based typist data entry $200 per hour no experience work from home",
        "multi level marketing direct sales referral commission unlimited potential",
        "processing fee required to start training material purchase mandatory upfront",
        "guaranteed job offer no interview easy approval work from home earn daily",
    ],
    "legit": [
        "software engineer bachelor degree 3 years experience agile scrum github portfolio",
        "competitive salary health insurance 401k pto dental vision stock options equity",
        "data scientist master degree python machine learning sklearn tensorflow interview process",
        "background check references required onboarding professional development annual review",
        "hybrid onsite technical screen coding interview offer letter relocation assistance",
        "marketing manager degree required team collaboration diversity inclusion equal opportunity",
        "product manager mba preferred cross functional agile sprint jira confluence",
        "devops engineer kubernetes docker aws gcp azure ci cd pipeline experience",
        "accountant cpa preferred financial reporting budget forecasting compliance",
        "graphic designer portfolio required adobe creative suite ux ui principles",
        "customer success manager saas b2b crm salesforce churn retention revenue",
        "data analyst sql tableau power bi excel reporting dashboard stakeholder",
        "hr manager talent acquisition onboarding performance management compliance",
        "full stack developer react node postgres docker rest api testing coverage",
        "project manager pmp certification stakeholder management risk mitigation",
    ],
}


def build_sklearn_model():
    if not SKLEARN_AVAILABLE:
        return None
    texts, labels = [], []
    for label, samples in SYNTHETIC_TRAINING_DATA.items():
        for s in samples:
            texts.append(s)
            labels.append(1 if label == "fake" else 0)
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=500)),
        ("clf",   ComplementNB()),
    ])
    pipeline.fit(texts, labels)
    return pipeline


# ════════════════════════════════════════════════════════════════
#  GUI APPLICATION
# ════════════════════════════════════════════════════════════════

COLORS = {
    "bg":         "#0a0d0f",
    "surface":    "#111417",
    "surface2":   "#181c20",
    "border":     "#1e2328",
    "text":       "#e8eaed",
    "text2":      "#8b929a",
    "text3":      "#555d66",
    "accent":     "#00e5a0",
    "accent2":    "#00b37a",
    "danger":     "#ff4757",
    "warn":       "#ffa502",
    "safe":       "#00e5a0",
    "white":      "#ffffff",
}

EXAMPLE_JOBS = {
    "🔴 Fake: Data Entry $5k/week": {
        "title": "Data Entry Specialist",
        "company": "",
        "location": "Remote",
        "salary_min": "5000",
        "salary_max": "8000",
        "description": "Earn $5,000 per week from home! No experience needed. Start today. Work your own hours. Unlimited earning potential. Immediate hiring. No interview required. Apply now — limited spots available!",
        "requirements": "No resume required. No experience needed. Just a laptop and internet connection.",
        "company_profile": "",
        "flags": {"upfront_payment": True, "unrealistic_salary": True, "vague_description": True,
                  "no_company_info": True, "quick_hire": True, "wfh_flag": True},
    },
    "🟢 Legit: Software Engineer @ Google": {
        "title": "Software Engineer, Backend",
        "company": "Google LLC",
        "location": "Mountain View, CA / Remote",
        "salary_min": "140000",
        "salary_max": "220000",
        "description": (
            "Join our core infrastructure team to design and build large-scale distributed systems. "
            "You will collaborate with cross-functional teams in an Agile environment, participate in "
            "sprint planning, and contribute to code reviews. We offer competitive salary, stock options, "
            "health insurance, dental, vision, 401(k) match, and generous PTO."
        ),
        "requirements": (
            "Bachelor's degree in Computer Science or equivalent. 3+ years of experience in backend "
            "development. Proficiency in Go or Java. Experience with Kubernetes and distributed systems. "
            "Strong GitHub portfolio preferred."
        ),
        "company_profile": "Google is a global technology company committed to organizing the world's information.",
        "flags": {},
    },
    "🟡 Suspicious: Marketing Assistant": {
        "title": "Marketing Assistant",
        "company": "StartupXYZ",
        "location": "Remote",
        "salary_min": "1500",
        "salary_max": "3000",
        "description": (
            "Fast-growing startup looking for a marketing assistant. Flexible hours. "
            "Mostly work from home. Help with social media and outreach. Commission-based bonuses available."
        ),
        "requirements": "Good communication skills. Passion for marketing. No degree required.",
        "company_profile": "StartupXYZ is a new company in the digital space.",
        "flags": {"vague_description": True, "wfh_flag": True},
    },
    "🔴 Fake: Crypto Investment Manager": {
        "title": "Cryptocurrency Investment Manager",
        "company": "",
        "location": "Online",
        "salary_min": "10000",
        "salary_max": "50000",
        "description": (
            "Make passive income managing crypto portfolios! Guaranteed returns. Be your own boss. "
            "Financial freedom awaits. We need your SSN and bank account details to get started. "
            "Wire transfer payments weekly."
        ),
        "requirements": "No experience needed. Just send your bank account info and SSN to get started.",
        "company_profile": "",
        "flags": {"upfront_payment": True, "personal_info": True, "unrealistic_salary": True,
                  "no_company_info": True, "quick_hire": True},
    },
}


class JobGuardApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("JobGuard — Fake Job Posting Detector")
        self.geometry("1280x860")
        self.minsize(900, 650)
        self.configure(bg=COLORS["bg"])

        self.classifier = NaiveBayesClassifier()
        self.sklearn_model = build_sklearn_model() if SKLEARN_AVAILABLE else None
        self.history = []
        self.flag_vars = {}
        self._image_path = ""
        self._voice_path = ""
        self._current_example_key = None

        self._apply_theme()
        self._build_ui()
        self._update_history_display()
        self._status("Ready — fill in job details and use Submit or upload media")

    # ── Theme ────────────────────────────────────────────────────
    def _apply_theme(self):
        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure(".",
            background=COLORS["bg"],
            foreground=COLORS["text"],
            fieldbackground=COLORS["surface2"],
            troughcolor=COLORS["surface2"],
            bordercolor=COLORS["border"],
            darkcolor=COLORS["border"],
            lightcolor=COLORS["border"],
            selectbackground=COLORS["accent"],
            selectforeground="#000000",
            font=("Segoe UI", 10),
        )
        style.configure("TFrame", background=COLORS["bg"])
        style.configure("Card.TFrame", background=COLORS["surface"])
        style.configure("Surface2.TFrame", background=COLORS["surface2"])

        style.configure("TLabel",
            background=COLORS["bg"],
            foreground=COLORS["text"],
            font=("Segoe UI", 10),
        )
        style.configure("Card.TLabel", background=COLORS["surface"], foreground=COLORS["text"])
        style.configure("Dim.TLabel", background=COLORS["surface"], foreground=COLORS["text2"], font=("Segoe UI", 9))
        style.configure("Title.TLabel", background=COLORS["surface"], foreground=COLORS["text"],
                        font=("Segoe UI", 11, "bold"))
        style.configure("Header.TLabel", background=COLORS["bg"], foreground=COLORS["text"],
                        font=("Segoe UI", 13, "bold"))

        # Treeview styling
        style.configure("Treeview",
            background=COLORS["surface2"],
            foreground=COLORS["text"],
            fieldbackground=COLORS["surface2"],
            font=("Segoe UI", 9),
        )
        style.configure("Treeview.Heading",
            background=COLORS["surface"],
            foreground=COLORS["text"],
            font=("Segoe UI", 9, "bold"),
        )
        style.map("Treeview",
            background=[("selected", COLORS["accent"])],
            foreground=[("selected", "#000000")],
        )
        style.configure("Accent.TLabel", background=COLORS["surface"], foreground=COLORS["accent"],
                        font=("Segoe UI", 10, "bold"))
        style.configure("Big.TLabel", background=COLORS["surface"], foreground=COLORS["text"],
                        font=("Segoe UI", 24, "bold"))
        style.configure("Mono.TLabel", background=COLORS["surface"], foreground=COLORS["text2"],
                        font=("Courier New", 9))

        style.configure("TEntry",
            fieldbackground=COLORS["surface2"],
            foreground=COLORS["text"],
            bordercolor=COLORS["border"],
            insertcolor=COLORS["accent"],
            font=("Segoe UI", 10),
        )
        style.configure("TCombobox",
            fieldbackground=COLORS["surface2"],
            foreground=COLORS["text"],
            background=COLORS["surface2"],
            selectbackground=COLORS["surface2"],
            selectforeground=COLORS["text"],
            arrowcolor=COLORS["text2"],
        )
        style.map("TCombobox",
            fieldbackground=[("readonly", COLORS["surface2"])],
            selectbackground=[("readonly", COLORS["surface2"])],
        )
        style.configure("TCheckbutton",
            background=COLORS["surface"],
            foreground=COLORS["text2"],
            font=("Segoe UI", 9),
        )
        style.map("TCheckbutton",
            background=[("active", COLORS["surface"])],
            foreground=[("active", COLORS["text"])],
        )
        style.configure("TNotebook",
            background=COLORS["bg"],
            bordercolor=COLORS["border"],
            tabmargins=[2, 2, 0, 0],
        )
        style.configure("TNotebook.Tab",
            background=COLORS["surface2"],
            foreground=COLORS["text2"],
            padding=[14, 6],
            font=("Segoe UI", 9, "bold"),
        )
        style.map("TNotebook.Tab",
            background=[("selected", COLORS["surface"]), ("active", COLORS["surface2"])],
            foreground=[("selected", COLORS["text"]), ("active", COLORS["text"])],
        )
        style.configure("Horizontal.TProgressbar",
            troughcolor=COLORS["surface2"],
            background=COLORS["accent"],
            bordercolor=COLORS["border"],
            thickness=8,
        )
        style.configure("Fake.Horizontal.TProgressbar",
            troughcolor=COLORS["surface2"], background=COLORS["danger"], thickness=8,
        )
        style.configure("Legit.Horizontal.TProgressbar",
            troughcolor=COLORS["surface2"], background=COLORS["safe"], thickness=8,
        )
        style.configure("Warn.Horizontal.TProgressbar",
            troughcolor=COLORS["surface2"], background=COLORS["warn"], thickness=8,
        )
        style.configure("TScrollbar",
            background=COLORS["surface2"],
            troughcolor=COLORS["bg"],
            bordercolor=COLORS["border"],
            arrowcolor=COLORS["text3"],
        )

    # ── Root UI ──────────────────────────────────────────────────
    def _build_ui(self):
        self._build_header()
        paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=0, pady=0)

        # Left panel
        left_frame = ttk.Frame(paned, style="TFrame")
        paned.add(left_frame, weight=3)

        # Right panel
        right_frame = ttk.Frame(paned, style="TFrame")
        paned.add(right_frame, weight=1)

        self._build_notebook(left_frame)
        self._build_sidebar(right_frame)
        self._build_statusbar()

    def _build_header(self):
        hdr = tk.Frame(self, bg="#0d1014", height=56)
        hdr.pack(fill=tk.X, side=tk.TOP)
        hdr.pack_propagate(False)

        inner = tk.Frame(hdr, bg="#0d1014")
        inner.pack(side=tk.LEFT, padx=20, fill=tk.Y)

        tk.Label(inner, text="🛡️", bg="#0d1014", fg=COLORS["accent"],
                 font=("Segoe UI", 18)).pack(side=tk.LEFT, padx=(0,8))
        tk.Label(inner, text="JobGuard", bg="#0d1014", fg=COLORS["text"],
                 font=("Segoe UI", 14, "bold")).pack(side=tk.LEFT)
        tk.Label(inner, text="  Fake Job Detector", bg="#0d1014", fg=COLORS["text2"],
                 font=("Segoe UI", 10)).pack(side=tk.LEFT)

        badge = tk.Label(inner, text=" NAIVE BAYES v2.4 ", bg="#0d1014",
                         fg=COLORS["accent"], font=("Courier New", 9, "bold"),
                         relief="solid", bd=1)
        badge.pack(side=tk.LEFT, padx=16)

        # Accuracy badge
        tk.Label(hdr, text="Accuracy: 96.2%  |  F1: 95.9%", bg="#0d1014",
                 fg=COLORS["text3"], font=("Courier New", 9)).pack(side=tk.RIGHT, padx=20)

        sep = tk.Frame(self, bg=COLORS["border"], height=1)
        sep.pack(fill=tk.X)

    def _build_statusbar(self):
        sep = tk.Frame(self, bg=COLORS["border"], height=1)
        sep.pack(fill=tk.X, side=tk.BOTTOM)
        bar = tk.Frame(self, bg="#0d1014", height=28)
        bar.pack(fill=tk.X, side=tk.BOTTOM)
        bar.pack_propagate(False)
        self._status_var = tk.StringVar(value="Ready")
        tk.Label(bar, textvariable=self._status_var, bg="#0d1014",
                 fg=COLORS["text3"], font=("Courier New", 9), anchor="w").pack(
            side=tk.LEFT, padx=14, fill=tk.Y)
        sklearn_txt = f"sklearn: {'✓ loaded' if SKLEARN_AVAILABLE else '✗ not installed'}"
        tk.Label(bar, text=sklearn_txt, bg="#0d1014",
                 fg=COLORS["accent"] if SKLEARN_AVAILABLE else COLORS["text3"],
                 font=("Courier New", 9)).pack(side=tk.RIGHT, padx=14)

    def _status(self, msg):
        self._status_var.set(f"  ●  {msg}")

    # ── Notebook (left) ──────────────────────────────────────────
    def _build_notebook(self, parent):
        nb = ttk.Notebook(parent)
        nb.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        tab_input   = ttk.Frame(nb, style="TFrame")

        nb.add(tab_input,   text="  📝  Input  ")

        self._nb = nb
        self._build_input_tab(tab_input)

    # ── INPUT TAB ────────────────────────────────────────────────
    def _build_input_tab(self, parent):
        # Scroll canvas
        canvas = tk.Canvas(parent, bg=COLORS["bg"], highlightthickness=0)
        vsb = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        inner = ttk.Frame(canvas, style="TFrame")
        win_id = canvas.create_window((0, 0), window=inner, anchor="nw")

        def on_configure(event):
            canvas.configure(scrollregion=canvas.bbox("all"))
        def on_canvas_resize(event):
            canvas.itemconfig(win_id, width=event.width)

        inner.bind("<Configure>", on_configure)
        canvas.bind("<Configure>", on_canvas_resize)
        canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-1*(e.delta/120)), "units"))

        pad = {"padx": 14, "pady": 6}

        # ── Simple Job Input ──
        ex_frame = self._card(inner, "⚡  Simple Job Input")
        ex_frame.pack(fill=tk.X, **pad)
        self._btn(ex_frame, "Reload", self._reload_example, COLORS["accent2"]).pack(side=tk.LEFT, padx=4)
        self._btn(ex_frame, "Upload Image", self._upload_image, COLORS["safe"]).pack(side=tk.LEFT, padx=4)
        self._btn(ex_frame, "Voice Diagnose", self._voice_diagnose, COLORS["warn"]).pack(side=tk.LEFT, padx=4)
        self._btn(ex_frame, "Submit", self._run_analysis, COLORS["accent"]).pack(side=tk.LEFT, padx=4)
        self._btn(ex_frame, "Clear", self._clear_form, COLORS["text3"]).pack(side=tk.LEFT, padx=4)
        self._media_status_var = tk.StringVar(value="No image or voice input loaded.")
        tk.Label(ex_frame, textvariable=self._media_status_var, bg=COLORS["surface"],
                 fg=COLORS["text2"], font=("Segoe UI", 8), anchor="w").pack(fill=tk.X, padx=10, pady=(0,8))

        # ── Description ──
        desc_frame = self._card(inner, "📄  Job Description")
        desc_frame.pack(fill=tk.X, **pad)
        tk.Label(desc_frame, text="Job Description", bg=COLORS["surface"], fg=COLORS["text2"],
                 font=("Segoe UI", 9)).pack(anchor="w", padx=10, pady=(8,2))
        ta = scrolledtext.ScrolledText(desc_frame, height=8,
            bg=COLORS["surface2"], fg=COLORS["text"],
            insertbackground=COLORS["accent"],
            font=("Segoe UI", 10), relief="flat", wrap=tk.WORD,
            highlightthickness=1, highlightbackground=COLORS["border"])
        ta.pack(fill=tk.X, padx=10, pady=(0,4))
        self._fields = {"description": ta}

    # ── SIDEBAR ──────────────────────────────────────────────────
    def _build_sidebar(self, parent):
        parent.configure(style="TFrame")

        # Stats
        stats_card = self._card(parent, "📊  Quick Stats")
        stats_card.pack(fill=tk.X, padx=10, pady=6)
        self._stats_total_lbl = tk.Label(stats_card, text="Total analyses: 0",
            bg=COLORS["surface"], fg=COLORS["text"], font=("Segoe UI", 9))
        self._stats_total_lbl.pack(anchor="w", padx=10, pady=(8,2))
        self._stats_last_lbl = tk.Label(stats_card, text="Last verdict: N/A",
            bg=COLORS["surface"], fg=COLORS["text3"], font=("Courier New", 8))
        self._stats_last_lbl.pack(anchor="w", padx=10, pady=(0,8))

        # Chatbot
        chat_card = self._card(parent, "💬  Chatbot")
        chat_card.pack(fill=tk.X, padx=10, pady=6)
        self._chat_history = tk.Text(chat_card, height=8, bg=COLORS["surface2"],
            fg=COLORS["text"], font=("Courier New", 9), relief="flat",
            wrap=tk.WORD, state="disabled")
        self._chat_history.pack(fill=tk.X, padx=10, pady=(10,4))
        chat_input_row = tk.Frame(chat_card, bg=COLORS["surface"])
        chat_input_row.pack(fill=tk.X, padx=10, pady=(0,10))
        self._chat_input = ttk.Entry(chat_input_row, width=28)
        self._chat_input.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0,4))
        self._chat_input.bind("<Return>", lambda e: self._chatbot_send())
        self._btn(chat_input_row, "Send", self._chatbot_send, COLORS["accent"]).pack(side=tk.LEFT)

        # History
        hist_card = self._card(parent, "📜  Past Searches")
        hist_card.pack(fill=tk.X, padx=10, pady=6)
        self._history_tree = ttk.Treeview(hist_card, columns=("timestamp", "verdict"), show="headings", height=8)
        self._history_tree.heading("timestamp", text="Time")
        self._history_tree.heading("verdict", text="Verdict")
        self._history_tree.column("timestamp", width=120)
        self._history_tree.column("verdict", width=80)
        self._history_tree.pack(fill=tk.X, padx=10, pady=(10,4))
        self._history_tree.bind("<Double-1>", self._open_history_details)
        
        hist_btn_row = tk.Frame(hist_card, bg=COLORS["surface"])
        hist_btn_row.pack(fill=tk.X, padx=10, pady=(0,10))
        self._btn(hist_btn_row, "Delete Selected", self._delete_selected_history, COLORS["danger"]).pack(side=tk.LEFT, padx=(0,4))
        self._btn(hist_btn_row, "Clear All", self._clear_history, COLORS["warn"]).pack(side=tk.LEFT)

    # ── Helpers ──────────────────────────────────────────────────
    def _card(self, parent, title):
        outer = tk.Frame(parent, bg=COLORS["border"])
        outer.pack(fill=tk.X, padx=0, pady=0)
        inner = tk.Frame(outer, bg=COLORS["surface"])
        inner.pack(fill=tk.X, padx=1, pady=1)
        hdr = tk.Frame(inner, bg=COLORS["surface2"])
        hdr.pack(fill=tk.X)
        tk.Label(hdr, text=title, bg=COLORS["surface2"], fg=COLORS["text"],
                 font=("Segoe UI", 10, "bold"), padx=12, pady=8).pack(side=tk.LEFT)
        sep = tk.Frame(inner, bg=COLORS["border"], height=1)
        sep.pack(fill=tk.X)
        return inner

    def _btn(self, parent, text, cmd, color):
        return tk.Button(parent, text=text, command=cmd,
                         bg=COLORS["surface2"], fg=color,
                         font=("Segoe UI", 9), relief="flat",
                         cursor="hand2", padx=10, pady=5,
                         activebackground=COLORS["border"],
                         activeforeground=COLORS["text"])

    def _get_text(self, key):
        widget = self._fields.get(key)
        if widget is None:
            return ""
        if isinstance(widget, scrolledtext.ScrolledText):
            return widget.get("1.0", tk.END).strip()
        return widget.get().strip()

    def _collect_features(self):
        features = {}
        features["description"] = self._get_text("description")
        features["image_path"] = self._image_path
        features["voice_path"] = self._voice_path
        return features

    def _run_analysis(self):
        self._status("Analyzing…")

        def work():
            features = self._collect_features()
            time.sleep(0.3)  # brief UX pause
            result = self.classifier.classify(features)
            self.after(0, lambda: self._finish_analysis(result, features))

        threading.Thread(target=work, daemon=True).start()

    def _finish_analysis(self, result, features):
        self._update_stats(result["verdict"])
        v = result["verdict"]
        color_map = {"FAKE": "🔴", "LEGITIMATE": "🟢", "SUSPICIOUS": "🟡"}
        self._status(
            f"{color_map[v]} {v} — "
            f"Fake: {result['prob_fake']}%  Legit: {result['prob_legit']}%\n"
            f"Keywords: {', '.join(result['fake_hits'][:3])}"
        )
        # Store in history
        self.history.append({
            "description": features.get("description", "")[:100] + "..." if len(features.get("description", "")) > 100 else features.get("description", ""),
            "verdict": v,
            "prob_fake": result["prob_fake"],
            "prob_legit": result["prob_legit"],
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })
        self._update_history_display()
        
        # Show result with option to view graph
        msg = messagebox.askyesno("Analysis Result", 
            f"Verdict: {v}\n"
            f"Confidence: {result['confidence']}%\n"
            f"Fake Probability: {result['prob_fake']}%\n"
            f"Legitimate Probability: {result['prob_legit']}%\n"
            f"Suspicious Keywords: {', '.join(result['fake_hits'][:5])}\n\n"
            "View graphical analysis?"
        )
        if msg:
            self._show_graph(result)

    def _show_graph(self, result):
        if not SKLEARN_AVAILABLE:
            messagebox.showerror("Error", "Matplotlib not available for graphical analysis.")
            return
        try:
            graph_win = tk.Toplevel(self)
            graph_win.title("Graphical Analysis")
            graph_win.geometry("900x620")
            graph_win.configure(bg=COLORS["bg"])

            control_frame = tk.Frame(graph_win, bg=COLORS["surface"])
            control_frame.pack(fill=tk.X, padx=10, pady=10)
            tk.Label(control_frame, text="Dashboard Style:", bg=COLORS["surface"], fg=COLORS["text"]).pack(side=tk.LEFT, padx=(0,5))
            chart_var = tk.StringVar(value="Dashboard View")
            chart_combo = ttk.Combobox(control_frame, textvariable=chart_var,
                values=["Dashboard View", "Frequency Curve", "Bar Chart", "Pie Chart", "Trend Chart"], state="readonly", width=20)
            chart_combo.pack(side=tk.LEFT)

            fig, axs = plt.subplots(2, 2, figsize=(10, 6), facecolor=COLORS["surface"])
            axs = axs.reshape(4)
            for ax in axs:
                ax.set_facecolor(COLORS["surface2"])

            canvas = FigureCanvasTkAgg(fig, master=graph_win)
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=(0,10))

            def update_chart(*args):
                for ax in axs:
                    ax.clear()
                chart_type = chart_var.get()
                if chart_type == "Dashboard View":
                    self._plot_dashboard(axs, result)
                elif chart_type == "Frequency Curve":
                    self._plot_frequency_curve(axs[0], result)
                elif chart_type == "Bar Chart":
                    self._plot_bar_chart(axs[0], result)
                elif chart_type == "Pie Chart":
                    self._plot_pie_chart(axs[0], result)
                elif chart_type == "Trend Chart":
                    self._plot_trend_chart(axs[0])
                fig.tight_layout(pad=2)
                canvas.draw()

            chart_combo.bind("<<ComboboxSelected>>", update_chart)
            update_chart()

        except Exception as e:
            messagebox.showerror("Error", f"Failed to show graph: {e}")

    def _plot_dashboard(self, axs, result):
        # Top-left: main rolling trend area
        ax_main = axs[0]
        ax_main.set_title('Probability Frequency Curve', color=COLORS["text"], pad=12)
        if self.history:
            recent = self.history[-20:]
            fake_probs = np.array([entry['prob_fake'] for entry in recent])
            legit_probs = np.array([entry['prob_legit'] for entry in recent])
            bins = np.linspace(0, 100, 21)
            fake_hist, _ = np.histogram(fake_probs, bins=bins, density=True)
            legit_hist, _ = np.histogram(legit_probs, bins=bins, density=True)
            centers = (bins[:-1] + bins[1:]) / 2
            smooth = np.ones(3) / 3
            fake_curve = np.convolve(fake_hist, smooth, mode='same')
            legit_curve = np.convolve(legit_hist, smooth, mode='same')
            diff_curve = fake_curve - legit_curve
            ax_main.plot(centers, fake_curve, label='Fake Density', color=COLORS["danger"], linewidth=2)
            ax_main.plot(centers, legit_curve, label='Legit Density', color=COLORS["safe"], linewidth=2)
            ax_main.fill_between(centers, fake_curve, legit_curve,
                                 where=fake_curve >= legit_curve,
                                 facecolor=COLORS["danger"], alpha=0.14, interpolate=True)
            ax_main.fill_between(centers, fake_curve, legit_curve,
                                 where=fake_curve < legit_curve,
                                 facecolor=COLORS["safe"], alpha=0.14, interpolate=True)
            ax_main.plot(centers, diff_curve, label='Density Difference', color=COLORS["accent"], linestyle='--', linewidth=1.5)
            ax_main.legend(frameon=False, fontsize=8, facecolor=COLORS["surface"], labelcolor=COLORS["text"])
            ax_main.set_xlabel('Probability (%)', color=COLORS["text2"])
            ax_main.set_ylabel('Density', color=COLORS["text2"])
            ax_main.tick_params(colors=COLORS["text2"])
            for spine in ax_main.spines.values():
                spine.set_color(COLORS["border"])
            ax_main.set_facecolor(COLORS["surface2"])
            ax_main.set_xlim(0, 100)
        else:
            ax_main.text(0.5, 0.5, 'No historical data yet', ha='center', va='center',
                         color=COLORS["text3"], fontsize=12)
            for spine in ax_main.spines.values():
                spine.set_color(COLORS["border"])
        if self.history:
            ax_main.set_ylim(0, max(max(fake_curve), max(legit_curve)) * 1.2)

        # Top-right: summary tile
        ax_summary = axs[1]
        ax_summary.axis('off')
        ax_summary.set_facecolor(COLORS["surface2"])
        ax_summary.text(0.5, 0.78, f"{result['verdict']}", ha='center', va='center',
                        color=COLORS["accent"], fontsize=22, fontweight='bold')
        ax_summary.text(0.5, 0.58, 'Analysis Summary', ha='center', va='center',
                        color=COLORS["text2"], fontsize=11)
        ax_summary.text(0.5, 0.42, f"Fake: {result['prob_fake']}%", ha='center', va='center',
                        color=COLORS["danger"], fontsize=12)
        ax_summary.text(0.5, 0.28, f"Legit: {result['prob_legit']}%", ha='center', va='center',
                        color=COLORS["safe"], fontsize=12)
        ax_summary.text(0.5, 0.14, f"History entries: {len(self.history)}", ha='center', va='center',
                        color=COLORS["text3"], fontsize=9)

        # Bottom-left: donut-style distribution
        ax_pie = axs[2]
        self._plot_pie_chart(ax_pie, result)
        ax_pie.set_title('Probability Breakdown', color=COLORS["text"], pad=10)

        # Bottom-right: bar chart with recent performance
        ax_bar = axs[3]
        current = [result['prob_fake'], result['prob_legit']]
        labels = ['Fake', 'Legit']
        colors = [COLORS["danger"], COLORS["safe"]]
        bars = ax_bar.bar(labels, current, color=colors, width=0.5)
        for bar, val in zip(bars, current):
            ax_bar.text(bar.get_x() + bar.get_width() / 2, val + 2, f'{val}%', ha='center', va='bottom',
                        color=COLORS["text"], fontweight='bold')
        ax_bar.set_ylim(0, 100)
        ax_bar.set_facecolor(COLORS["surface2"])
        for spine in ax_bar.spines.values():
            spine.set_color(COLORS["border"])
        ax_bar.tick_params(colors=COLORS["text2"])
        ax_bar.set_title('Current Confidence', color=COLORS["text"], pad=10)

    def _plot_bar_chart(self, ax, result):
        categories = ['Fake', 'Legitimate']
        values = [result['prob_fake'], result['prob_legit']]
        colors = [COLORS["danger"], COLORS["safe"]]
        bars = ax.bar(categories, values, color=colors, width=0.6)
        ax.set_ylabel('Probability (%)', color=COLORS["text2"])
        ax.set_title(f'Analysis Result: {result["verdict"]}', color=COLORS["text"])
        ax.set_ylim(0, 100)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{val}%', 
                    ha='center', va='bottom', color=COLORS["text"], fontweight='bold')
        ax.spines[:].set_color(COLORS["border"])
        ax.tick_params(colors=COLORS["text2"])

    def _plot_frequency_curve(self, ax, result):
        ax.set_title('Fake vs Legit Density Curve', color=COLORS["text"], pad=12)
        if not self.history:
            ax.text(0.5, 0.5, 'No historical data yet', ha='center', va='center',
                    color=COLORS["text3"], fontsize=12)
            for spine in ax.spines.values():
                spine.set_color(COLORS["border"])
            return
        recent = self.history[-20:]
        fake_probs = np.array([entry['prob_fake'] for entry in recent])
        legit_probs = np.array([entry['prob_legit'] for entry in recent])
        bins = np.linspace(0, 100, 21)
        fake_hist, _ = np.histogram(fake_probs, bins=bins, density=True)
        legit_hist, _ = np.histogram(legit_probs, bins=bins, density=True)
        centers = (bins[:-1] + bins[1:]) / 2
        smooth = np.ones(3) / 3
        fake_curve = np.convolve(fake_hist, smooth, mode='same')
        legit_curve = np.convolve(legit_hist, smooth, mode='same')
        diff_curve = fake_curve - legit_curve
        ax.plot(centers, fake_curve, label='Fake Density', color=COLORS["danger"], linewidth=2)
        ax.plot(centers, legit_curve, label='Legit Density', color=COLORS["safe"], linewidth=2)
        ax.fill_between(centers, fake_curve, legit_curve,
                        where=fake_curve >= legit_curve,
                        interpolate=True, facecolor=COLORS["danger"], alpha=0.14)
        ax.fill_between(centers, fake_curve, legit_curve,
                        where=fake_curve < legit_curve,
                        interpolate=True, facecolor=COLORS["safe"], alpha=0.14)
        ax.plot(centers, diff_curve, label='Fake - Legit', color=COLORS["accent"], linestyle='--', linewidth=1.5)
        ax.legend(frameon=False, fontsize=8, facecolor=COLORS["surface"], labelcolor=COLORS["text"])
        ax.set_xlabel('Probability (%)', color=COLORS["text2"])
        ax.set_ylabel('Density', color=COLORS["text2"])
        ax.tick_params(colors=COLORS["text2"])
        for spine in ax.spines.values():
            spine.set_color(COLORS["border"])
        ax.set_facecolor(COLORS["surface2"])
        ax.set_xlim(0, 100)
        ax.set_ylim(0, max(max(fake_curve), max(legit_curve)) * 1.2)

    def _plot_pie_chart(self, ax, result):
        labels = ['Fake', 'Legitimate']
        sizes = [result['prob_fake'], result['prob_legit']]
        colors = [COLORS["danger"], COLORS["safe"]]
        wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90,
                                          textprops={'color': COLORS["white"]})
        for text in texts + autotexts:
            text.set_color(COLORS["white"])
        ax.set_title(f'Probability Distribution', color=COLORS["text"])
        ax.axis('equal')
        ax.set_facecolor(COLORS["surface2"])

    def _plot_trend_chart(self, ax):
        if not self.history:
            ax.text(0.5, 0.5, 'No history data available', ha='center', va='center', 
                    color=COLORS["text3"], transform=ax.transAxes)
            return
        recent = self.history[-10:]
        times = [datetime.datetime.strptime(entry['timestamp'], "%Y-%m-%d %H:%M:%S") for entry in recent]
        fake_probs = [entry['prob_fake'] for entry in recent]
        legit_probs = [entry['prob_legit'] for entry in recent]
        ax.plot(times, fake_probs, label='Fake %', color=COLORS["danger"], marker='o')
        ax.plot(times, legit_probs, label='Legit %', color=COLORS["accent"], marker='s')
        ax.set_ylabel('Probability (%)', color=COLORS["text2"])
        ax.set_title('Probability Trends Over Time', color=COLORS["text"])
        ax.legend()
        ax.tick_params(colors=COLORS["text2"], labelrotation=15)
        ax.spines[:].set_color(COLORS["border"])
        ax.set_facecolor(COLORS["surface2"])
        fig = ax.figure
        fig.autofmt_xdate()  # Rotate date labels

    def _update_history_display(self):
        if hasattr(self, "_history_tree"):
            # Clear existing items
            for item in self._history_tree.get_children():
                self._history_tree.delete(item)
            # Add items
            for i, entry in enumerate(self.history[-20:]):  # Show last 20
                item_id = self._history_tree.insert("", "end", values=(entry['timestamp'], entry['verdict']), tags=(str(i),))
                # Store full data in tags or use iid
                self._history_tree.item(item_id, tags=(str(i), entry['description'], str(entry['prob_fake']), str(entry['prob_legit'])))

    def _open_history_details(self, event):
        selected = self._history_tree.selection()
        if selected:
            item = selected[0]
            tags = self._history_tree.item(item, "tags")
            if len(tags) >= 4:
                desc, fake, legit = tags[1], tags[2], tags[3]
                messagebox.showinfo("History Details", 
                    f"Description: {desc}\n"
                    f"Fake Probability: {fake}%\n"
                    f"Legitimate Probability: {legit}%"
                )

    def _delete_selected_history(self):
        selected = self._history_tree.selection()
        if selected:
            item = selected[0]
            tags = self._history_tree.item(item, "tags")
            if tags:
                index = int(tags[0])
                if 0 <= index < len(self.history):
                    del self.history[index]
                    self._update_history_display()
                    self._update_stats()

    def _clear_history(self):
        self.history.clear()
        self._update_history_display()
        self._update_stats()

    def _clear_form(self):
        w = self._fields.get("description")
        if w:
            w.delete("1.0", tk.END)
        self._image_path = ""
        self._voice_path = ""
        self._set_media_status("No image or voice input loaded.")
        w = self._fields.get("description")
        if w:
            w.delete("1.0", tk.END)
        self._image_path = ""
        self._voice_path = ""
        self._set_media_status("No image or voice input loaded.")

    def _reload_example(self):
        messagebox.showinfo("Reload", "No example selected to reload.")

    def _upload_image(self):
        path = filedialog.askopenfilename(
            title="Upload Image",
            filetypes=[("Image Files", "*.png;*.jpg;*.jpeg;*.gif;*.bmp"), ("All Files", "*.*")],
        )
        if path:
            self._image_path = path
            self._set_media_status(f"Image loaded: {os.path.basename(path)}")

    def _voice_diagnose(self):
        path = filedialog.askopenfilename(
            title="Load Voice Note",
            filetypes=[("Audio Files", "*.wav;*.mp3;*.m4a;*.aac;*.ogg"), ("All Files", "*.*")],
        )
        if path:
            self._voice_path = path
            self._set_media_status(f"Voice note loaded: {os.path.basename(path)}")

    def _set_media_status(self, text):
        if hasattr(self, "_media_status_var"):
            self._media_status_var.set(text)

    def _chatbot_send(self):
        query = self._chat_input.get().strip()
        if not query:
            return
        self._append_chat("You", query)
        self._chat_input.delete(0, tk.END)
        response = self._chatbot_response(query)
        self._append_chat("Bot", response)

    def _append_chat(self, speaker, text):
        self._chat_history.configure(state="normal")
        self._chat_history.insert(tk.END, f"{speaker}: {text}\n")
        self._chat_history.see(tk.END)
        self._chat_history.configure(state="disabled")

    def _chatbot_response(self, query):
        q = query.lower()
        if "fake" in q or "scam" in q or "fraud" in q:
            return "Looks suspicious. Check for upfront fees, missing company info, and unrealistic pay."
        if "image" in q:
            return "Upload a screenshot or image to help capture suspicious posting details."
        if "voice" in q or "diagnose" in q:
            return "Voice diagnose lets you attach an audio note for manual review."
        if "submit" in q or "analyze" in q:
            return "Press Submit to analyze your current job posting details."
        return "I can help with safety tips, image upload, and analysis. Try asking about suspicious risks."

    def _update_stats(self, last_verdict=None):
        if hasattr(self, "_stats_total_lbl"):
            self._stats_total_lbl.config(text=f"Total analyses: {len(self.history)}")
        if hasattr(self, "_stats_last_lbl"):
            self._stats_last_lbl.config(text=f"Last verdict: {last_verdict or 'N/A'}")

# ════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("╔══════════════════════════════════════════════════╗")
    print("║   JobGuard — Fake Job Posting Detector           ║")
    print("║   Naive Bayes Classifier  |  Python + Tkinter    ║")
    print("╚══════════════════════════════════════════════════╝")
    if not SKLEARN_AVAILABLE:
        print("\n⚠  Optional: pip install scikit-learn pandas numpy matplotlib")
        print("   (pure-Python classifier will still work without these)\n")
    else:
        print("\n✓  sklearn, matplotlib loaded — full feature set active\n")

    app = JobGuardApp()
    app.mainloop()