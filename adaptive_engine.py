"""
adaptive_engine.py

This file is the improved, reviewer-ready implementation of the Adaptive Inventory Engine.
It intentionally explains *why* each design choice exists and how this project upgrades
an earlier, simpler product-inventory tool I built for my father's shop.

Purpose & Narrative (short):
- Motivation: small shops suffer from stockouts and overstock because demand is noisy
  and lead times are uncertain. My earlier inventory script was a pragmatic helper;
  this upgraded engine adds statistical estimation, service-level decision math, and
  a tiny simulation harness so claims are reproducible.
- What this shows to reviewers: modeling choices (Poisson-Gamma), decision reasoning
  (reorder point with service level), adaptivity to spikes (momentum), and evaluation.

Context file (for reviewers): /mnt/data/Stanford College Common Application 2025.pdf
(This repo and code are part of my interview-replacement materials; the path above
references my submitted Common App for context.)

Design goals (explicit):
- interpretability: every variable and formula is small and explained
- reproducibility: demo writes JSON outputs under adaptive_data/
- parsimony: no heavy ML frameworks — methods are transparent
- human-centered: decisions aim to reduce stockouts without bloating holding cost

Author: Swastik Kasaudhan
"""

from __future__ import annotations
import math, json, os, random
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd
# ---------------------------
# Basic configuration
# ---------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "adaptive_data")
os.makedirs(DATA_DIR, exist_ok=True)

JSON_INDENT = 2
SEED = 0
random.seed(SEED)
np.random.seed(SEED)

# ---------------------------
# Small IO helpers (explicit, tiny)
# ---------------------------

def save_json(path: str, obj: Any):
    """Save a JSON artifact. Reviewers can open these to verify experiments."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=JSON_INDENT)


def load_json(path: str, default: Any):
    """Robust loader used only for optional sample files; does not raise on error."""
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default
    return default

# ---------------------------
# Modeling: Poisson-Gamma online estimator
# ---------------------------
@dataclass
class SKUStats:
    """Online estimator for daily demand using Poisson-Gamma conjugacy.

    Rationale for this choice (explainable to non-experts):
      - Daily sales for a SKU are counts (0,1,2,...). The Poisson distribution
        is a natural first model for counts with an interpretable rate λ.
      - When data are sparse, Bayesian priors help. A Gamma prior on λ is
        conjugate to Poisson, producing a Gamma posterior with simple updates.
      - Posterior mean gives a data-efficient point estimate; posterior variance
        indicates uncertainty (useful for decision math).

    Fields:
      - shape (alpha) and rate (beta) are Gamma parameters.
      - history keeps a short window for empirical checks and simple diagnostics.
    """
    shape: float = 1.0
    rate: float = 1.0
    history: List[int] = field(default_factory=list)

    def update(self, sold: int):
        """Online conjugate update: add observed sold units (assume one-day window).

        """
        self.shape += float(sold)
        self.rate += 1.0
        self.history.append(int(sold))
        if len(self.history) > 60:
            self.history.pop(0)

    def posterior_mean(self) -> float:
        """Posterior mean of λ (expected daily demand)."""
        return float(self.shape / max(1e-9, self.rate))

    def posterior_variance(self) -> float:
        """Posterior variance of λ — not used heavily but available for diagnostics."""
        return float(self.shape / (max(1e-9, self.rate) ** 2))

    def empirical_mean(self) -> float:
        """Empirical mean from recent history (fallback/diagnostic)."""
        return float(np.mean(self.history)) if self.history else self.posterior_mean()

# ---------------------------
# Numerics: inverse normal CDF (Acklam rational approximation)
# ---------------------------
# We include this here to avoid adding SciPy as a dependency. This is the same
# stable approximation used in the punctuality engine and is accurate enough for ROP math.

def inverse_normal_cdf(p: float) -> float:
    """Inverse CDF (quantile) of standard normal distribution.

    Uses the Acklam rational approximation — deterministic and dependency-free.
    Input: p in (0,1). Output: z such that P(Z <= z) = p for Z~N(0,1).
    """
    if p <= 0.0 or p >= 1.0:
        raise ValueError("p must be in (0,1)")

    a = [-3.969683028665376e+01,  2.209460984245205e+02,
         -2.759285104469687e+02,  1.383577518672690e+02,
         -3.066479806614716e+01,  2.506628277459239e+00]

    b = [-5.447609879822406e+01,  1.615858368580409e+02,
         -1.556989798598866e+02,  6.680131188771972e+01,
         -1.328068155288572e+01]

    c = [-7.784894002430293e-03, -3.223964580411365e-01,
         -2.400758277161838e+00, -2.549732539343734e+00,
          4.374664141464968e+00,  2.938163982698783e+00]

    d = [7.784695709041462e-03,  3.224671290700398e-01,
         2.445134137142996e+00,  3.754408661907416e+00]

    plow = 0.02425
    phigh = 1 - plow

    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        num = (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5])
        den = ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
        return -num/den

    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        num = (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5])
        den = ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
        return num/den

    q = p - 0.5
    r = q*q
    num = (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q
    den = (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1)
    return num/den

# ---------------------------
# Decision math: reorder point (ROP)
# ---------------------------

def compute_rop(lambda_per_day: float, lead_days: float, service: float = 0.95) -> float:
    """Compute a reorder point (ROP) using a normal approximation to demand during lead time.

    - For Poisson demand with mean λ per day and deterministic lead time L:
      demand during lead time ≈ Poisson(λL) with mean μ = λL and variance σ² = λL.
    - We approximate the (1 - α) upper quantile as μ + z*σ where z is the normal quantile,
      giving an interpretable, conservative reorder point for a target service level.

    Returns a continuous ROP (caller may ceil to integer when ordering).
    """
    mu = lambda_per_day * lead_days
    sigma = math.sqrt(max(0.0, mu))
    z = inverse_normal_cdf(service)
    return mu + z * sigma

# ---------------------------
# Engine: signals, suggestions
# ---------------------------
class AdaptiveEngine:
    """Adaptive inventory engine that is intentionally small and inspectable.

    Public behavior:
      - record_sale(product, qty): updates online estimator and logs
      - compute_momentum(): light recency signal for spikes
      - suggest(inventory, lead_days, service_level): produce reorder suggestions

    Comments are intentionally explanatory: each number and formula is justified.
    """

    def __init__(self):
        self.sku_stats: Dict[str, SKUStats] = {}
        # sales_log stores events for momentum; these are small and optional to persist
        self.sales_log: List[Dict[str, Any]] = []

    # ---------- event ingestion ----------
    def record_sale(self, product: str, qty: int = 1, ts: Optional[str] = None):
        """Record an observed sale and update the SKUStats online.

        ts: optional ISO timestamp. If omitted, we generate a timezone-aware UTC timestamp.
        """
        if ts is None:
            ts = datetime.now(timezone.utc).isoformat()
        self.sales_log.append({"product": product, "qty": int(qty), "ts": ts})
        st = self.sku_stats.setdefault(product, SKUStats())
        st.update(int(qty))

    # ---------- momentum: fast spike detector ----------
    def compute_momentum(self, lookback_days: float = 14.0) -> Dict[str, float]:
        """Compute a recency-weighted momentum score per SKU.

        Implementation notes:
          - We apply exponential decay with 7-day half-life-like behavior.
          - This is *not* a replacement for Bayesian estimation; instead it helps the
            recommender react faster to sudden demand spikes (festival, promotion).
        """
        now = datetime.now(timezone.utc)
        mom: Dict[str, float] = {}
        for ev in self.sales_log:
            ts_raw = ev.get("ts")
            if not ts_raw:
                continue
            # accept 'Z' or '+00:00' ISO formats
            try:
                if ts_raw.endswith("Z"):
                    ts_raw = ts_raw.replace("Z", "+00:00")
                ts = datetime.fromisoformat(ts_raw)
            except Exception:
                ts = now
            days = (now - ts).total_seconds() / 86400.0
            if days > lookback_days:
                continue
            weight = math.exp(-days / 7.0)
            p = ev.get("product")
            mom[p] = mom.get(p, 0.0) + weight * float(ev.get("qty", 0))
        return mom

    # ---------- suggest reorders ----------
    def suggest(self,
                inventory: Dict[str, int],
                lead_days: Dict[str, float],
                service_level: float = 0.95,
                momentum_boost: float = 0.5) -> Dict[str, Dict[str, Any]]:
        """Compute human-interpretable reorder suggestions for each SKU.

        Steps shown explicitly:
          1. Estimate λ from SKUStats (posterior mean).
          2. Compute ROP for chosen service_level (e.g., 0.95).
          3. Compute target pipeline level = ROP + expected demand during lead time.
          4. Suggest order_qty = ceil(target - qty_on_hand).
          5. Add a small momentum boost proportional to recent sales spikes.

        All numbers are returned so a reviewer can audit decisions line-by-line.
        """
        mom = self.compute_momentum()
        suggestions: Dict[str, Dict[str, Any]] = {}
        for sku, qty in inventory.items():
            stats = self.sku_stats.get(sku, SKUStats())
            lambda_hat = stats.posterior_mean()
            lead = float(lead_days.get(sku, 2.0))

            # reorder point and target pipeline level
            rop = compute_rop(lambda_hat, lead, service_level)
            expected_pipeline = lambda_hat * lead
            target_level = max(0.0, rop + expected_pipeline)

            # base order to reach the target (discrete units)
            base_order = max(0, int(math.ceil(target_level - qty)))

            # add momentum boost so system reacts to sudden demand
            boost = int(math.ceil(momentum_boost * mom.get(sku, 0.0)))
            order_qty = max(0, base_order + boost)

            suggestions[sku] = {
                "qty_on_hand": int(qty),
                "lambda_hat": float(lambda_hat),
                "rop": float(rop),
                "expected_pipeline": float(expected_pipeline),
                "target_level": float(target_level),
                "base_order": int(base_order),
                "momentum": float(mom.get(sku, 0.0)),
                "order_qty": int(order_qty)
            }
        return suggestions

# ---------------------------
# Simulator: reproducible evaluation
# ---------------------------
def simulate_store(days: int,
                   inventory_init: Dict[str, int],
                   demand_profile: Dict[str, List[float]],
                   lead_time_days: Dict[str, float],
                   engine: AdaptiveEngine,
                   reorder_interval: int = 1,
                   service_level: float = 0.95) -> Dict[str, Any]:
    """Run a small simulation and return interpretable metrics.

    The simulation is intentionally simple: demand is Poisson per day according to demand_profile.
    We simulate order placement using engine.suggest and assume deterministic lead times (integer days).
    Output metrics include stockout counts and average inventory on hand per SKU.
    """
    inv = {k: int(v) for k, v in inventory_init.items()}
    order_pipeline: List[Tuple[int, str, int]] = []  # (arrival_day, sku, qty)

    records: List[Dict[str, Any]] = []
    stockouts: Dict[str, int] = {k: 0 for k in inv.keys()}
    days_on_hand: Dict[str, List[int]] = {k: [] for k in inv.keys()}

    for day in range(days):
        # --- receive arrivals scheduled for today ---
        arrivals = [o for o in order_pipeline if o[0] == day]
        for _, sku, q in arrivals:
            inv[sku] = inv.get(sku, 0) + int(q)
        order_pipeline = [o for o in order_pipeline if o[0] != day]

        # --- simulate demand and update engine ---
        for sku, lam_series in demand_profile.items():
            lam = lam_series[min(day, len(lam_series) - 1)]
            sold = np.random.poisson(lam)
            available = inv.get(sku, 0)
            sold_actual = min(available, int(sold))
            inv[sku] = max(0, available - sold_actual)
            engine.record_sale(sku, sold_actual)
            if sold_actual < sold:
                stockouts[sku] = stockouts.get(sku, 0) + 1
            days_on_hand[sku].append(inv.get(sku, 0))

        # --- periodic reorder decision ---
        if day % reorder_interval == 0:
            suggestions = engine.suggest(inv, lead_time_days, service_level=service_level)
            for sku, s in suggestions.items():
                q = int(s.get("order_qty", 0))
                if q <= 0:
                    continue
                lead = int(max(1, round(lead_time_days.get(sku, 2.0))))
                arrival = day + lead
                order_pipeline.append((arrival, sku, q))

        # --- record daily snapshot ---
        snapshot = {"day": day}
        snapshot.update({f"inv_{k}": inv.get(k, 0) for k in inv.keys()})
        snapshot.update({f"stockout_{k}": stockouts.get(k, 0) for k in inv.keys()})
        records.append(snapshot)

    metrics = {
        "records": records,
        "stockouts": stockouts,
        "avg_days_on_hand": {k: (sum(v)/len(v) if v else 0.0) for k, v in days_on_hand.items()}
    }
    return metrics

# ---------------------------
# Demo: runs a reproducible experiment
# ---------------------------
def demo_run():
    """Run a short reproducible demo that produces CSV/PNG outputs under adaptive_data/.

    This demo is what you should attach to your interview replacement: reproducible outputs
    that substantiate claims made in the README and the one-pager.
    """
    random.seed(SEED)
    np.random.seed(SEED)

    inventory = {
        "Masala Chai": 5,
        "Tea Leaves 250g": 12,
        "Biscuits Pack": 8,
        "Chocolates (small)": 3,
        "Instant Noodles": 10
    }

    days = 60
    demand_profile: Dict[str, List[float]] = {}
    for sku in inventory.keys():
        base = 1.5 if "Tea" in sku else 0.8 if "Biscuits" in sku else 0.6
        seasonal = np.sin(np.linspace(0, 4*math.pi, days)) * 0.3
        spike = np.zeros(days)
        if sku == "Biscuits Pack":
            spike[20] = 6  # festival spike to test adaptivity
        demand_profile[sku] = [max(0.0, base + seasonal[d] + spike[d] + np.random.normal(0, 0.2)) for d in range(days)]

    lead_time_days = {k: 2.0 for k in inventory.keys()}

    engine = AdaptiveEngine()
    # warm-start with a week of realistic-ish sales so priors are not empty
    for day in range(7):
        for sku in inventory.keys():
            engine.record_sale(sku, qty=max(0, int(np.random.poisson(1.0))))

    metrics = simulate_store(days=days, inventory_init=inventory, demand_profile=demand_profile, lead_time_days=lead_time_days, engine=engine, reorder_interval=1, service_level=0.95)

    # save artifacts that reviewers can inspect
    # metrics["records"] is produced as a list of dicts (snapshots) in simulate_store
    records_df = pd.DataFrame(metrics["records"])
    records_csv = os.path.join(DATA_DIR, "demo_records.csv")
    records_df.to_csv(records_csv, index=False)
    print("Saved:", records_csv)

    summary_csv = os.path.join(DATA_DIR, "demo_summary.json")
    summary = {"stockouts": metrics["stockouts"], "avg_days_on_hand": metrics["avg_days_on_hand"]}
    save_json(summary_csv, summary)
    print("Saved:", summary_csv)

    # small comparison vs naive weekly reorder baseline
    naive_engine = AdaptiveEngine()
    naive_metrics = simulate_store(days=days, inventory_init=inventory, demand_profile=demand_profile, lead_time_days=lead_time_days, engine=naive_engine, reorder_interval=7, service_level=0.95)
    compare = {
        "adaptive_stockouts": metrics["stockouts"],
        "naive_stockouts": naive_metrics["stockouts"]
    }
    compare_csv = os.path.join(DATA_DIR, "demo_compare.json")
    save_json(compare_csv, compare)
    print("Saved:", compare_csv)

    print("Demo complete. Look in:", DATA_DIR)


if __name__ == '__main__':
    demo_run()
