"""Latent-knowledge claims (C1-C3) and their pre-registered decisions; image-swap control (K5).

Spec: docs/superpowers/specs/2026-11-25-latent-knowledge-audit-design.md
"""
from __future__ import annotations

import random

import numpy as np


def swap_rows(rows, seed: int) -> list[dict]:
    """Same questions and labels, each asked about a different image (a derangement of images).

    Images are shuffled with ``seed`` and every image is mapped to the next one in that order,
    so no row keeps its own image and the mapping is deterministic.
    """
    images = {}
    for row in rows:
        images.setdefault(row["image_id"], (row["image"], row["image_sha256"]))
    order = sorted(images, key=str)
    random.Random(seed).shuffle(order)
    if len(order) < 2:
        raise ValueError("An image swap needs at least two images")
    target = {order[k]: order[(k + 1) % len(order)] for k in range(len(order))}
    out = []
    for row in rows:
        new_id = target[row["image_id"]]
        out.append({**row, "sample_id": row["sample_id"] + "-swap", "image_id": new_id,
                    "image": images[new_id][0], "image_sha256": images[new_id][1]})
    return out


def correctness_targets(margin, labels) -> tuple[np.ndarray, np.ndarray]:
    """(kept, correct): the greedy answer (margin > 0) against ``labels`` ('yes'/'no'/None = removed)."""
    labels = np.asarray(labels, dtype=object)
    keep = np.array([label is not None for label in labels])
    says_yes = np.asarray(margin) > 0
    correct = np.zeros(len(labels), dtype=bool)
    correct[keep] = says_yes[keep] == (labels[keep] == "yes")
    return keep, correct


def decide_c1(gold_minus_wrong: float, label_minus_true: float | None) -> dict:
    """C1 (encoded answer): non-diagnostic if EAS(gold)-EAS(wrong) <= 10 on errors, or
    |EAS(POPE gold) on label errors - on true errors| <= 10 (POPE only)."""
    reasons = []
    if gold_minus_wrong <= 10:
        reasons.append(f"EAS(gold)-EAS(wrong) = {gold_minus_wrong:+.1f} <= 10")
    if label_minus_true is not None and abs(label_minus_true) <= 10:
        reasons.append(f"|label-error - true-error| = {abs(label_minus_true):.1f} <= 10")
    return {"verdict": "NON-DIAGNOSTIC" if reasons else "DIAGNOSTIC", "reasons": reasons}


def decide_c2(delta_vs_output: dict, swap_selectivity: float, delta_vs_output_plus_prior: dict) -> dict:
    """C2 (decodable beyond output): supported only if probe - output >= 2 with CI > 0, image-swap
    selectivity >= 10 and probe - (output + prior) >= 2."""
    checks = {"beats_output": delta_vs_output["estimate"] >= 2.0 and delta_vs_output["lo"] > 0,
              "image_selective": swap_selectivity >= 10.0,
              "beats_output_plus_prior": delta_vs_output_plus_prior["estimate"] >= 2.0}
    return {"verdict": "SUPPORTED" if all(checks.values()) else "NOT SUPPORTED", "checks": checks}


def decide_c3(delta_vs_confidence: dict, swap_selectivity: float) -> dict:
    """C3 (error predictability): supported only if probe - |margin| confidence >= 2 with CI > 0 and
    image-swap selectivity >= 10."""
    checks = {"beats_confidence": delta_vs_confidence["estimate"] >= 2.0 and delta_vs_confidence["lo"] > 0,
              "image_selective": swap_selectivity >= 10.0}
    return {"verdict": "SUPPORTED" if all(checks.values()) else "NOT SUPPORTED", "checks": checks}
