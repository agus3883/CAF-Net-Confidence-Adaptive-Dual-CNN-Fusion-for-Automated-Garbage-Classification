CAF-Net: Confidence-Adaptive Dual-CNN Fusion for Automated Garbage Classification
Official reproducibility repository for the manuscript:
CAF-Net: Confidence-Adaptive Dual-CNN Fusion for Automated Garbage Classification
Authors: Agus Sugianto, Yuli Adam Prasetyo, and Muharman Lubis
Overview
CAF-Net is a training-free decision-level fusion framework that combines two heterogeneous CNN experts, MobileNetV2 and ResNet50, using sample-specific weights derived from normalized predictive entropy.
For an input image `x`, each expert `k ∈ {M, R}` produces a class-probability vector:
```math
\mathbf{p}^{k}(x)
=
\left[
p^{k}_{1}(x),
p^{k}_{2}(x),
\ldots,
p^{k}_{C}(x)
\right]
```
where `M` denotes MobileNetV2, `R` denotes ResNet50, and `C` is the number of classes.
The predictive entropy of expert `k` is computed as:
```math
H_{k}(x)
=
-\sum_{c=1}^{C}
p^{k}_{c}(x)
\log\left(p^{k}_{c}(x)+\varepsilon\right)
```
where `ε` is a small constant for numerical stability.
The entropy is normalized by the maximum entropy of a `C`-class distribution:
```math
\widetilde{H}_{k}(x)
=
\frac{H_{k}(x)}{\log C}
```
The corresponding confidence score is defined as:
```math
s_{k}(x)
=
1-\widetilde{H}_{k}(x)
```
CAF-Net then converts the confidence scores into sample-adaptive fusion weights:
```math
\alpha_{M}(x)
=
\frac{s_{M}(x)+\varepsilon}
{s_{M}(x)+s_{R}(x)+2\varepsilon}
```
```math
\alpha_{R}(x)
=
\frac{s_{R}(x)+\varepsilon}
{s_{M}(x)+s_{R}(x)+2\varepsilon}
```
subject to:
```math
\alpha_{M}(x)+\alpha_{R}(x)=1
```
Finally, the fused class-probability vector is:
```math
\mathbf{p}^{F}(x)
=
\alpha_{M}(x)\mathbf{p}^{M}(x)
+
\alpha_{R}(x)\mathbf{p}^{R}(x)
```
and the final prediction is:
```math
\hat{y}
=
\arg\max_{c}
p^{F}_{c}(x)
```
The fusion stage introduces no additional trainable parameters.
Dataset
The study uses the public Garbage Classification V2 dataset:
https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2
The experiment uses the `standardized_256` representation and a fixed seed-42 manifest containing 12,259 RGB images across 10 classes:
Split	Images
Training	9,807
Validation	1,226
Test	1,226
Total	12,259
Classes: `battery`, `biological`, `cardboard`, `clothes`, `glass`, `metal`, `paper`, `plastic`, `shoes`, and `trash`.
The dataset itself is not redistributed in this repository. Download it directly from Kaggle and follow the preparation instructions below.
Main Results
Individual CNNs
Model	Accuracy (%)	Macro-F1 (%)	Weighted-F1 (%)
Custom CNN	68.35	66.89	68.61
EfficientNetB0	82.30	80.72	82.32
MobileNetV3-Small	83.12	82.14	83.01
ResNet50	85.32	84.41	85.29
MobileNetV2	86.38	84.26	86.34
Fusion Results
Method	Accuracy (%)	Macro Precision (%)	Macro Recall (%)	Macro-F1 (%)	Weighted-F1 (%)
MobileNetV2	86.38	84.65	84.03	84.26	86.34
ResNet50	85.32	84.84	84.13	84.41	85.29
Equal Probability Fusion	87.60	86.77	85.94	86.28	87.51
CAF-Net	87.52	86.57	85.85	86.15	87.44
CAF-Net improves both individual experts. Equal probability fusion is marginally higher than CAF-Net by 0.08 percentage points in accuracy and 0.14 percentage points in Macro-F1. This repository preserves that result transparently.
Adaptive Weight Analysis
Across the test set, the mean adaptive weights were approximately:
MobileNetV2: 0.4936
ResNet50: 0.5064
The weights therefore remained close to equal fusion for most samples. This explains the near-equivalence between CAF-Net and conventional 0.5/0.5 probability averaging.
The two experts disagreed on 199 of 1,226 test images. CAF-Net correctly resolved 95 of these disagreement cases, while equal fusion correctly resolved 96.
Robustness and Interpretability
Robustness testing was performed on ResNet50 under brightness variation, Gaussian noise, blur, low contrast, and occlusion. Occlusion produced the largest degradation, reducing Macro-F1 by 11.73 percentage points.
Grad-CAM was used for failure-case analysis to inspect object-relevant regions and high-confidence misclassifications. These results support the paper's observation that softmax confidence is not always aligned with semantic correctness.
Repository Structure
```text
CAF-Net-Garbage-Classification/
├── README.md
├── requirements.txt
├── CITATION.cff
├── .gitignore
├── src/
│   └── cafnet.py
├── scripts/
│   ├── evaluate_cafnet.py
│   └── sanitize_manifest.py
├── notebooks/
│   └── README.md
├── data/
│   └── README.md
├── models/
│   └── README.md
├── results/
│   ├── figures/
│   └── tables/
└── references/
    └── CAFNet_NEW_REFERENCES.bib
```
Installation
Recommended environment: Python 3.10 or 3.11.
```bash
git clone https://github.com/<YOUR_GITHUB_USERNAME>/CAF-Net-Garbage-Classification.git
cd CAF-Net-Garbage-Classification

python -m venv .venv
```
Activate the environment and install dependencies:
```bash
pip install -r requirements.txt
```
Dataset Preparation
Download Garbage Classification V2 from Kaggle.
Use the `standardized_256` representation.
Reproduce the fixed seed-42 split used in the paper.
Store the dataset outside the Git repository, for example:
```text
data_local/
└── standardized_256/
    ├── battery/
    ├── biological/
    ├── cardboard/
    ├── clothes/
    ├── glass/
    ├── metal/
    ├── paper/
    ├── plastic/
    ├── shoes/
    └── trash/
```
The manuscript used an approximately 80:10:10 stratified split with seed 42.
Public manifest
For exact reproducibility, upload a sanitized copy of the experimental manifest to:
```text
data/manifest_standardized_256_seed42.csv
```
Do not upload a manifest containing local absolute paths such as `D:\...`. Use:
```bash
python scripts/sanitize_manifest.py \
  --input path/to/original_manifest.csv \
  --output data/manifest_standardized_256_seed42.csv
```
The public manifest should contain relative file paths, labels, label IDs, and split assignments.
CAF-Net Evaluation
The core CAF-Net implementation is in:
```text
src/cafnet.py
```
If MobileNetV2 and ResNet50 test predictions are already available as `.npz` files with `y_true` and `y_prob`, reproduce the fusion metrics with:
```bash
python scripts/evaluate_cafnet.py \
  --mobilenet predictions/MobileNetV2_scratch_seed42_test_predictions.npz \
  --resnet predictions/ResNet50_scratch_seed42_test_predictions.npz \
  --output results/tables
```
The script reports:
MobileNetV2 metrics
ResNet50 metrics
Equal probability fusion
CAF-Net
adaptive expert weights
expert-disagreement statistics
Training the CNN Experts
The paper trained the CNN models independently under the same fixed manifest and preprocessing protocol. The final public repository should include the exact training notebook/script used for the reported runs.
Recommended files to add:
```text
notebooks/01_CNN_Baseline_Training.ipynb
notebooks/02_CAFNet_Fusion_and_Evaluation.ipynb
```
Before publishing notebooks:
replace local Windows paths with relative paths or configuration variables;
remove temporary debugging cells;
remove unused RecycleNet-specific experiments;
keep seed 42, split generation, model definitions, preprocessing, checkpoint selection, inference, robustness, and Grad-CAM cells;
make sure the notebook can be understood without access to the authors' local directory structure.
Model Checkpoints
Model weights are optional if the full training procedure is provided.
Large checkpoints should not be committed directly to the normal Git history. If exact checkpoints are released, use GitHub Releases, Git LFS, or an archival service such as Zenodo and provide the link here.
Recommended checkpoint names:
```text
MobileNetV2_scratch_seed42.weights.h5
ResNet50_scratch_seed42.weights.h5
```
Reproducing the Paper
The recommended reproduction order is:
Download the dataset.
Generate/use the fixed seed-42 manifest.
Train the individual CNN baselines.
Select the checkpoint with the best validation Macro-F1.
Run held-out inference for MobileNetV2 and ResNet50.
Run equal probability fusion.
Run CAF-Net confidence-adaptive fusion.
Generate predictive metrics and the CAF-Net confusion matrix.
Analyze class-wise adaptive weights.
Run robustness and Grad-CAM analyses.
Figures Included
The `results/figures/` directory contains the main visual outputs used in the manuscript:
dataset preparation and preprocessing pipeline;
CAF-Net research framework;
CAF-Net architecture;
accuracy-efficiency trade-off;
CAF-Net adaptive expert contribution;
CAF-Net confusion matrix;
ResNet50 robustness analysis;
Grad-CAM failure-case analysis.
Reproducibility Notes
The reported CAF-Net results are based on the exact frozen probability outputs of MobileNetV2 and ResNet50. The adaptive module is deterministic once these probability vectors are fixed.
CAF-Net should be interpreted as a sample-adaptive, training-free decision-fusion mechanism. The paper does not claim that entropy weighting universally outperforms static averaging; in the reported experiment, equal fusion was marginally higher.
Citation
If this repository supports your work, please cite the associated manuscript:
```bibtex
@article{Sugianto2026CAFNet,
  title   = {CAF-Net: Confidence-Adaptive Dual-CNN Fusion for Automated Garbage Classification},
  author  = {Sugianto, Agus and Prasetyo, Yuli Adam and Lubis, Muharman},
  journal = {Jurnal RESTI (Rekayasa Sistem dan Teknologi Informasi)},
  year    = {2026},
  note    = {Manuscript under review}
}
```
Please replace the citation metadata after the article receives its final volume, issue, page range, and DOI.
Code and Data Availability
The dataset is publicly available from Kaggle. Source code and reproducibility materials for CAF-Net are provided in this repository. The raw dataset is not redistributed.
AI Use Disclosure
Generative AI tools were used to assist with language refinement, manuscript organization, and selected code drafting/debugging. All experimental procedures, results, references, interpretations, and repository materials were reviewed and verified by the authors.
License
Before publication, add the software license approved by the authors/institution (for example, MIT or Apache-2.0). The dataset remains subject to its original Kaggle licensing terms.
Contact
Agus Sugianto  
Corresponding author  
Email: agus3883@gmail.com
