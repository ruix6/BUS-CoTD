# BUS-CoTD

This repository contains the official implementation of **BUS-CoTD**, a workflow-oriented vision–language model for interpretable breast ultrasound decision support.

## Overview

BUS-CoTD is designed to support breast ultrasound interpretation by following a clinically inspired diagnostic workflow. Instead of directly predicting the final diagnosis from ultrasound images, the model organizes the decision process into multiple structured steps:

1. **Lesion localization**: identifying suspicious breast lesion regions in ultrasound images.
2. **Lesion-guided report generation**: generating ultrasound reports focused on lesion-specific imaging features.
3. **Diagnostic reasoning**: using both visual evidence and generated report-level information to support BI-RADS assessment and benign/malignant classification.

This explicit workflow is intended to improve diagnostic performance, enhance interpretability, and provide reviewable intermediate evidence for clinical decision support.

## Main Features

- Workflow-oriented vision–language framework for breast ultrasound analysis
- Lesion localization with bounding-box-based visual grounding
- Lesion-guided ultrasound report generation
- Explicit intermediate reasoning for breast lesion diagnosis
- Evaluation on multiple public breast ultrasound datasets and a private clinical dataset
- Retrospective reader study assessing AI-assisted diagnostic performance, interobserver agreement, BI-RADS consistency, report usability, and reading efficiency

## Repository Status

The code, training scripts, inference pipeline, and documentation are currently being organized.

## Repository Structure

```
BUS-CoTD/
├── app/               # Software for the retrospective reader study
├── test_files/        # Example files of the test set
├── train_files/       # JSON annotation files used during training
└── visualization/     # Code for analyzing and plotting reader study results
```

<br />

## Contact

For questions or collaboration, please contact the corresponding authors listed in the paper.
