# Adaptive Inventory Engine — README

### *A quiet beginning*

In the small shop where I grew up, inventory decisions were intuition, memory, and habit. My first inventory project tried to organize that world — but it could not **adapt**. It could not learn from spikes, from seasonality, or from the way people behave around products.

This engine is the upgraded version. It is calm, interpretable, and deliberately small, built to show the reasoning my earlier work — and sometimes even my essays — did not: how I model uncertainty, test assumptions, and make decisions under imperfect information.

---

# **What this engine does**

It is a lightweight decision system that recommends when to reorder items based on:

* online **Poisson–Gamma demand estimation**, updated one sale at a time,
* **service-level decision math** (reorder point = mean + z·std),
* a small **momentum signal** for recency and spikes,
* a simple **lead-time aware simulation** to test performance.

Everything is transparent. Every formula is visible. Every assumption is intentional.

---

# **Why this project exists**

My earlier inventory tool tracked stock levels but made no judgments. It reacted, but it did not reason. This version shows:

### **1. Modeling real-world uncertainty**

Demand is noisy. Days are uneven. Spikes happen. Instead of ignoring that, the engine embraces it with a clean Bayesian estimator.

### **2. Explicit decision logic**

Nothing is hidden behind machine-learning libraries. The reorder point formula is implemented by hand — mean, variance, and service-level tradeoffs.

### **3. Adaptivity**

Momentum allows the engine to respond faster when behavior shifts suddenly, just like small shops experience during festivals or weather changes.

### **4. Evaluation discipline**

A reproducible simulation tests the engine against a naïve weekly baseline. The goal is not scale — it is **clarity and evidence**.

---

# **Repository structure**

```
adaptive_engine.py         # core engine + simulation + demo runner
adaptive_data/             # generated outputs (CSV/JSON) from demo runs
README.md                  # this document
```

---

# **Results Snapshot (example)**

*These are placeholders — replace with your actual numbers after running the demo.*

**30‑day simulation**

* Adaptive engine stockouts: **X**
* Naive weekly baseline stockouts: **Y**
* Improvement in stock availability: **Z%**
* Spike at day 10 handled without overshooting

These metrics demonstrate that the engine makes decisions that are both more reliable and more responsive.

---

# **Quick Start**

Install minimal dependencies:

```bash
pip install numpy pandas
```

Run the demo:

```bash
python adaptive_engine.py
```

Generated artifacts will appear under `adaptive_data/`, including:

* `demo_records.csv` – day‑by‑day metrics
* `demo_summary.json` – overall performance
* `demo_compare.json` – adaptive vs baseline

---

# **How this connects to my work**

The Punctuality Engine explored human time‑estimation bias and calibration. This Adaptive Inventory Engine complements it by exploring **demand estimation**, **lead‑time uncertainty**, and **decision reliability**.

Together, they form a pair of small, quiet systems — both designed to learn from imperfect behavior and make better predictions tomorrow than they could today.

---

### *A gentle close*

This engine is intentionally simple. Every line exists so a reader can follow the path from signal → estimate → choice. It reflects the way I think: slow, careful, curious about uncertainty, grounded in real problems.

— **Swastik Kasaudhan**
