# BUS-CoTD

This repository contains the official implementation of **BUS-CoTD**, a workflow-oriented vision–language model for interpretable breast ultrasound decision support.

## Overview

BUS-CoTD is designed to support breast ultrasound interpretation by following a clinically inspired diagnostic workflow. Instead of directly predicting the final diagnosis from ultrasound images, the model organizes the decision process into multiple structured steps:

This explicit workflow is intended to improve diagnostic performance, enhance interpretability, and provide reviewable intermediate evidence for clinical decision support.

<br />

## Model Training

The model training process used LLaMA-Factory. The training and test files are now available in this repository:

- [train_files/](train_files): JSON annotation files used during training.
- [test_files/](test_files): example files of the test set. 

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
