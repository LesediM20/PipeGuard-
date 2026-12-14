
# 🔍 Pipeline Insulation Damage Detection

### Unsupervised anomaly detection and pixel-level localization on industrial pipeline imagery

![Status](https://img.shields.io/badge/status-in--progress-yellow)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 📖 Overview

This project builds an **unsupervised anomaly detection system** for insulated industrial pipelines. Given an RGB image of a pipeline, the system outputs:

1. **An image-level decision** — is this pipeline damaged or normal?
2. **A pixel-level heatmap** — where on the pipeline is the damage?

The system is trained **only on normal (defect-free) pipeline images**, which mirrors real industrial conditions: normal images are abundant, but damage is rare, varied, and impossible to enumerate in advance.

The methodology compares two state-of-the-art anomaly detection approaches — **PatchCore** and **PaDiM** — on a domain-specific industrial benchmark (**IPD**) built to expose the failure modes of generic anomaly detection methods.

---

## 🎯 Why This Project

Pipeline insulation protects oil and gas infrastructure from corrosion, heat loss, and mechanical damage. Damage to insulation is a leading indicator of pipeline failure — and it is expensive to inspect manually.

The industrial reality:

- **Damage is rare** — you cannot collect a balanced dataset of every damage type.
- **Damage is varied** — corrosion, cracks, abrasion, and impact all look different.
- **The background is hostile** — cluttered pipelines, reflective surfaces, variable lighting, and drone-captured motion blur.
- **Deployment matters** — inspection is done by drones and edge devices, so inference must be fast and memory-efficient.

Existing anomaly detection methods **underperform on this domain**. The **IPD dataset** was released specifically to expose this gap. This project engages with that gap directly.

---

## 🧩 Problem Statement

| Aspect | Detail |
|---|---|
| **Task type** | Unsupervised anomaly detection + anomaly localization |
| **Input** | RGB image of an insulated pipeline |
| **Output** | Image-level anomaly score + pixel-level anomaly heatmap |
| **Training data** | Normal (defect-free) pipeline images only |
| **Evaluation** | Image-level AUROC, Pixel-level AUROC, AUPRO |
| **Deployment target** | Edge device / drone inference |

---

## 📊 Dataset

### Primary — IPD (Industrial Pipeline Dataset)

A 2025 benchmark built specifically for visual anomaly detection and localization on insulated pipelines.

- **357 images** with pixel-level binary masks
- **3 damage categories**
- **Deliberately difficult**: noisy pipeline background, unknown damage types, high visual variability, imbalanced classes

> **Access note:** The IPD dataset is available via Zenodo and requires contacting the dataset authors (Prof. Ioannis Pitas) for access. Instructions are on the Zenodo record.

### Development — MVTec AD

Used to **develop and validate the pipeline** before evaluating on the harder IPD benchmark.

- 15 object/texture categories
- 5,354 high-resolution images
- Pixel-level segmentation masks
- Standard benchmark for industrial anomaly detection

**Strategy:** Build the pipeline on MVTec AD (fast feedback, well-understood behavior), then evaluate on IPD (real difficulty, real findings).

---

## 🛠️ Methodology

### Approach 1 — PatchCore *(main method)*

A **non-parametric** anomaly detector based on a memory bank of normal patch features.

**How it works:**

1. Extract patch-level features from all normal training images using a pretrained CNN backbone (**WideResNet-50**).
2. Compress the feature set into a **coreset** (1%–10% of patches) using greedy subsampling.
3. At inference, find the nearest neighbor in the memory bank for each test patch.
4. The distance to the nearest normal patch is the **anomaly score** — larger distance = more anomalous.
5. Upsample patch scores to produce a **pixel-level heatmap**.

**Why this method:**
- No training required — just feature extraction and memory-bank construction.
- Strong interpretability via heatmaps.
- State-of-the-art on MVTec AD (~99% image-level AUROC).
- Directly applicable to deployment (features + memory bank, no backprop).

### Approach 2 — PaDiM *(baseline for comparison)*

A **parametric** anomaly detector that models the normal feature distribution.

**How it works:**

1. Extract features from a **ResNet-18** backbone across multiple layers.
2. At each spatial position, fit a **multivariate Gaussian** to the normal features.
3. At inference, compute the **Mahalanobis distance** between the test patch and the learned Gaussian.

**Why compare:** PatchCore and PaDiM represent two opposite design philosophies — a **non-parametric memory bank** vs. a **parametric distribution**. The comparison demonstrates that you understand the accuracy–efficiency–memory trade-off, not just one method.

### Comparison Table (to be filled as experiments complete)

| Method | I-AUROC | P-AUROC | AUPRO | Memory (MB) | Latency (ms) |
|---|---|---|---|---|---|
| **PatchCore** | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` |
| **PaDiM** | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` |

---

## 🔄 System Pipeline

┌────────────────────────┐
│ Normal pipeline │
│ images (training) │
└───────────┬────────────┘
│
▼
┌────────────────────────┐
│ Pretrained CNN │
│ feature extractor │
│ (WideResNet-50) │
└───────────┬────────────┘
│
▼
┌────────────────────────┐
│ Patch-level features │
│ + coreset subsampling │
└───────────┬────────────┘
│
▼
┌────────────────────────┐
│ Memory bank │
│ (compressed) │
└───────────┬────────────┘
│
Test image ────────► │
┌───────▼────────┐
│ Nearest- │
│ neighbor │
│ lookup │
└───────┬────────┘
│
┌───────────▼────────────┐
│ Anomaly score │
│ + pixel heatmap │
└───────────┬────────────┘
│
▼
┌────────────────────────┐
│ Damage decision + │
│ localization overlay │
└────────────────────────┘
