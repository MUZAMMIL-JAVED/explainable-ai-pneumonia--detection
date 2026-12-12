# Explainable AI for Pneumonia Detection from Chest X-rays

A comparative deep-learning research project exploring pneumonia classification using ImageNet-pretrained and medical-pretrained DenseNet121 models, with Grad-CAM visual explanations.

## Overview

Pneumonia detection from chest X-ray images is an important medical imaging research problem. Deep learning models can learn patterns from radiographs, but their predictions are not always easy to interpret.

This project investigates three DenseNet121 approaches for classifying chest X-ray images into two categories:

- **Normal**
- **Pneumonia**

It also uses Grad-CAM to visualize image regions that influence model predictions.

The project focuses on model comparison, data quality, evaluation methodology and explainability. It is an experimental research prototype, not a clinical diagnostic system.

## Research Objectives

- Compare general-purpose ImageNet pretraining with medical-domain pretraining.
- Evaluate the effect of task-specific fine-tuning on a medical-pretrained model.
- Investigate duplicate images across dataset splits and construct corrected evaluation subsets.
- Compare classification performance using multiple evaluation metrics.
- Visualize model predictions using Grad-CAM.
- Discuss limitations and challenges in explainable medical AI.

## Dataset

**PneumoniaMNIST — MedMNIST**

The dataset is derived from pediatric chest X-ray images and provides a binary classification task.

| Class | Label |
|---|---:|
| Normal | 0 |
| Pneumonia | 1 |

Experiments used the 224 × 224 resolution option.

### Corrected dataset splits

An exact pixel-hash audit identified duplicate images within and across the original dataset splits. The training-side copies of images shared with validation were removed, and repeated images within each split were deduplicated.

| Split | Corrected images |
|---|---:|
| Training | 4,682 |
| Validation | 524 |
| Testing | 621 |
| **Total** | **5,827** |

A final verification found zero exact pixel-identical duplicates across the corrected splits.

This audit does not establish patient-level independence or rule out near-duplicates.

## Models Evaluated

### 1. ImageNet-pretrained DenseNet121

- Initialized with ImageNet-pretrained weights.
- Adapted for binary classification.
- Grayscale images converted to three channels.
- ImageNet normalization applied.
- Fine-tuned for five epochs.

### 2. Medical-pretrained DenseNet121 — Zero-shot

- Used a pretrained TorchXRayVision DenseNet121 model.
- Evaluated without task-specific fine-tuning.
- Pneumonia pathology output used for classification scores.
- Medical image preprocessing applied.

### 3. Medical-pretrained DenseNet121 — Fine-tuned

- Initialized from medical-pretrained DenseNet121 weights.
- Phase 1: classifier-only training for three epochs.
- Phase 2: fine-tuning of denseblock4 and classifier for five epochs.
- Evaluated using the corrected test split.

## Experimental Results

All three models were evaluated on the same corrected test set of 621 images. Classification thresholds were selected using validation data.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| ImageNet DenseNet121 | 91.47% | 88.30% | 99.48% | 93.56% | 98.92% |
| Medical DenseNet121 Zero-shot | 60.39% | 79.75% | 48.84% | 60.58% | 71.44% |
| Medical DenseNet121 Fine-tuned | **94.04%** | **93.32%** | 97.42% | **95.32%** | 98.02% |

### Key Findings

- The fine-tuned medical-pretrained model achieved the highest test accuracy and F1-score.
- The ImageNet-pretrained model achieved the highest recall and ROC-AUC.
- The medical-pretrained zero-shot model performed substantially worse than the fine-tuned version.
- Task-specific fine-tuning substantially improved the medical-pretrained model's performance on this benchmark.

## Performance Visualizations

### Three-model performance comparison

![Three-model performance comparison](Three_Model_Clean_Metrics_Comparison.png)

### ROC curve comparison

![ROC curve comparison](Three_Model_Clean_ROC_Curves.png)

## Explainability with Grad-CAM

Grad-CAM was applied to the fine-tuned medical DenseNet121 model to visualize regions associated with its predictions.

The visualizations include:

- Correctly classified Normal image.
- Correctly classified Pneumonia image.
- False positive
