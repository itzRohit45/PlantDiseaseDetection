"""
ml/fuzzy_grading.py
===================
Fuzzy Inference System (FIS) from:
"Analysis of Diseased Leaf Images using Digital Image Processing
Techniques and SVM Classifier and Disease Severity Measurements
using Fuzzy Logic" (IJSER, Volume 11, Issue 8, August 2020)

Implements a Mamdani-type FIS using skfuzzy.
Input  : Percent Infection (PI) — 0 to 100
Output : Grade — 0 to 4
"""

import numpy as np
import skfuzzy as fuzz
from typing import Dict, Any


class FuzzyGrader:
    """
    Mamdani Fuzzy Inference System for disease severity grading.
    Exactly replicates the membership function parameters from the IJSER paper.

    Grade mapping:
        0 → Healthy / No infection
        1 → Mild
        2 → Moderate
        3 → Severe
        4 → Critical
    """

    def __init__(self):
        # ── Universes of Discourse ────────────────────────────────────────
        self.pi_universe = np.arange(0, 101, 1, dtype=np.float64)   # 0..100
        self.grade_universe = np.arange(0, 4.1, 0.1, dtype=np.float64)  # 0..4

        # ── Input Membership Functions (triangular) ───────────────────────
        self.mf_pi = {
            "very_low":  fuzz.trimf(self.pi_universe, [0, 0, 20]),
            "low":       fuzz.trimf(self.pi_universe, [10, 25, 40]),
            "medium":    fuzz.trimf(self.pi_universe, [30, 50, 70]),
            "high":      fuzz.trimf(self.pi_universe, [55, 70, 80]),
            "very_high": fuzz.trimf(self.pi_universe, [75, 100, 100]),
        }

        # ── Output Membership Functions (triangular) ──────────────────────
        self.mf_grade = {
            "grade_0": fuzz.trimf(self.grade_universe, [0, 0, 1]),
            "grade_1": fuzz.trimf(self.grade_universe, [0.5, 1, 1.5]),
            "grade_2": fuzz.trimf(self.grade_universe, [1.5, 2, 2.5]),
            "grade_3": fuzz.trimf(self.grade_universe, [2.5, 3, 3.5]),
            "grade_4": fuzz.trimf(self.grade_universe, [3.5, 4, 4]),
        }

        # ── Label / Color lookup ──────────────────────────────────────────
        self._grade_labels = [
            (0.5,  "Healthy / No infection", "#22c55e"),
            (1.5,  "Mild",                   "#84cc16"),
            (2.5,  "Moderate",               "#f59e0b"),
            (3.5,  "Severe",                 "#f97316"),
            (4.0,  "Critical",               "#ef4444"),
        ]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def grade(self, percent_infection: float) -> Dict[str, Any]:
        """
        Run the Mamdani FIS on a percent-infection value.

        Parameters
        ----------
        percent_infection : float
            Disease area as a percentage of total leaf area (0–100).

        Returns
        -------
        dict with keys:
            pi          : float — input percent infection (clipped 0–100)
            grade       : float — defuzzified grade value (0–4)
            label       : str   — human-readable severity label
            color       : str   — hex colour for UI display
        """
        pi = float(np.clip(percent_infection, 0.0, 100.0))

        # ── 1. Fuzzification ──────────────────────────────────────────────
        memberships = {
            key: float(fuzz.interp_membership(self.pi_universe, mf, pi))
            for key, mf in self.mf_pi.items()
        }

        # ── 2. Rule Activation (Mamdani, min-of-min) ─────────────────────
        # Rule 1: IF PI is very_low  THEN grade is grade_0
        act_g0 = np.fmin(memberships["very_low"],  self.mf_grade["grade_0"])
        # Rule 2: IF PI is low       THEN grade is grade_1
        act_g1 = np.fmin(memberships["low"],       self.mf_grade["grade_1"])
        # Rule 3: IF PI is medium    THEN grade is grade_2
        act_g2 = np.fmin(memberships["medium"],    self.mf_grade["grade_2"])
        # Rule 4: IF PI is high      THEN grade is grade_3
        act_g3 = np.fmin(memberships["high"],      self.mf_grade["grade_3"])
        # Rule 5: IF PI is very_high THEN grade is grade_4
        act_g4 = np.fmin(memberships["very_high"], self.mf_grade["grade_4"])

        # ── 3. Aggregation (fmax) ─────────────────────────────────────────
        aggregated = np.fmax(act_g0,
                    np.fmax(act_g1,
                    np.fmax(act_g2,
                    np.fmax(act_g3, act_g4))))

        # ── 4. Defuzzification (centroid / centre-of-gravity) ─────────────
        # Guard against all-zero aggregated set
        if aggregated.sum() == 0:
            grade_value = 0.0
        else:
            grade_value = float(fuzz.defuzz(
                self.grade_universe, aggregated, "centroid"
            ))

        grade_value = float(np.clip(grade_value, 0.0, 4.0))

        # ── Map to label / colour ─────────────────────────────────────────
        label, color = self._map_label(grade_value)

        return {
            "pi":    pi,
            "grade": round(grade_value, 3),
            "label": label,
            "color": color,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _map_label(self, grade_value: float):
        """Map a numeric grade to a (label, hex_color) tuple."""
        for threshold, label, color in self._grade_labels:
            if grade_value <= threshold:
                return label, color
        return "Critical", "#ef4444"


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    grader = FuzzyGrader()
    test_values = [5, 15, 30, 50, 65, 80, 95]
    print(f"{'PI':>6}  {'Grade':>7}  Label")
    print("-" * 40)
    for pi_val in test_values:
        result = grader.grade(pi_val)
        print(f"{result['pi']:6.1f}  {result['grade']:7.3f}  {result['label']}")
