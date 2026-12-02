# CAF-Net: Confidence-Adaptive Dual-CNN Fusion for Automated Garbage Classification

**Authors:** Agus Sugianto, Yuli Adam Prasetyo, and Muharman Lubis

Research repository accompanying the CAF-Net manuscript submitted to Jurnal RESTI (Rekayasa Sistem dan Teknologi Informasi). Manuscript status: under review. Documentation aligned with the latest 13-page revised clean manuscript, 2 December 2026. The repository supports reproducible post-hoc analysis of archived predictions, not full end-to-end retraining.

## Overview

On the fixed 1,226-image test set, CAF-Net achieved **87.52% accuracy, 86.15% Macro-F1 and 87.44% weighted-F1**. Equal fusion achieved 87.60% accuracy and 86.28% Macro-F1. The two methods differed on six predictions; the paired 95% bootstrap interval for the CAF-Net-minus-equal accuracy difference is [−0.4894, +0.2447] percentage points. These results support heterogeneous aggregation, not a demonstrated additional gain from adaptive weighting. Only the fusion stage is training-free.

## 1. Research motivation and contributions

**Research gap:** prior studies do not always isolate the benefit of complementary CNN outputs from the incremental benefit of adaptive decision fusion. **Research question:** does entropy-based weighting add measurable value beyond equal-probability aggregation of the same MobileNetV2 and ResNet50 outputs on identical held-out cases? It combines MobileNetV2 and ResNet50 at the decision level, not at the feature level.

- **C1 — Parameter-free adaptive fusion:** normalized predictive entropy determines an image-specific contribution from each independently trained expert.
- **C2 — Controlled comparison:** both experts, equal-probability fusion and CAF-Net are evaluated on identical held-out cases using the same expert checkpoints.
- **C3 — Diagnostic evidence:** paired statistical analysis, predictive calibration, error complementarity and class-wise weight analysis characterize the strengths and limitations of the fusion rule.

**Main finding:** combining the experts improves on either individual CNN. Equal fusion marginally exceeds CAF-Net on this fixed test set. The incremental advantage of entropy adaptation is not established.

## 2. Dataset and preprocessing

[Garbage Classification V2 (Kaggle)](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2), standardized_256 representation; 12,259 RGB images across ten categories: battery, biological, cardboard, clothes, glass, metal, paper, plastic, shoes and trash.

### Dataset distribution (manuscript Table 1)

| Class | Training | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Battery | 605 | 75 | 76 | 756 |
| Biological | 559 | 70 | 70 | 699 |
| Cardboard | 1,129 | 141 | 141 | 1,411 |
| Clothes | 1,513 | 190 | 189 | 1,892 |
| Glass | 1,389 | 173 | 174 | 1,736 |
| Metal | 744 | 93 | 93 | 930 |
| Paper | 1,069 | 133 | 134 | 1,336 |
| Plastic | 1,278 | 160 | 159 | 1,597 |
| Shoes | 1,159 | 145 | 145 | 1,449 |
| Trash | 362 | 46 | 45 | 453 |
| **Total** | **9,807** | **1,226** | **1,226** | **12,259** |

The original approximately 80:10:10 stratified manifest uses seed 42. RGB inputs are resized to 224 × 224; the recovered inference notebook uses bilinear interpolation and float32. Augmentation (horizontal flips, rotation, zoom, translation and brightness/contrast adjustments) was restricted to training. Validation and test inputs undergo deterministic preprocessing without augmentation or class weighting. Inverse-frequency class weights are calculated from training labels only (Eq. 1):

$$w_c=\frac{N_{\mathrm{train}}}{C n_c},\quad C=10.$$

The recovered inference graph applies the model-specific MobileNetV2 and ResNet50 preprocessing functions. Exact training augmentation magnitudes, optimizer and fitting settings are not verified.

A retrospective audit of 12,259 files reported zero unreadable/missing files and zero byte-identical SHA-256 duplicate groups. A 64-bit dHash screen identified 26 identical-hash cross-split groups and 7,742 cross-split candidate pairs at Hamming distance ≤4. These are candidate similarities, not confirmed duplicates; complete visual adjudication and leakage-corrected evaluation are outstanding. The original split was not modified.

![Figure 1 — Dataset preparation and preprocessing pipeline](results/figures/Figure1_Dataset_Preprocessing.png)

## 3. Research framework and training evidence

Five CNN baselines were independently trained from random initialization using the fixed manifest. Checkpoints were selected by validation Macro-F1. MobileNetV2 and ResNet50 were retained as heterogeneous experts.

| Model | Best validation Macro-F1 | Best validation epoch | Total epochs |
|---|---:|---:|---:|
| Custom CNN | 0.6614 | 58 | 81 |
| MobileNetV2 | 0.8495 | 57 | 81 |
| MobileNetV3-Small | 0.8102 | 63 | 86 |
| EfficientNetB0 | 0.8142 | 69 | 76 |
| ResNet50 | 0.8279 | 86 | 93 |

These are historical single-seed records, not multi-seed averages. Expert selection was based on validation performance and architectural contrast, not optimization on the held-out test set.

The recovered Keras inference graph uses `weights=None`, `include_top=False`, model-specific `preprocess_input`, global average pooling, dropout 0.25 and a ten-unit softmax classifier. MobileNetV2 maps inputs to [−1, 1]; ResNet50 converts RGB to BGR and subtracts ImageNet channel means. These describe the recovered graph, not an independently verified original training configuration. The original loss, optimizer, learning-rate schedule, training batch size, augmentation magnitudes and historical software/hardware environment remain unverified. The recovery notebook evaluation batch size is 64; this is not a verified training batch size. Its nested backbone is constructed with training=True, so original inference-mode and batch-normalization behavior require reconciliation before claiming fresh inference parity. The analyses below use archived aligned prediction arrays.

![Figure 2 — Research framework](results/figures/Figure2_CAFNet_Research_Framework.png)

## 4. Proposed architecture

Both experts process every input image x. For expert k in {M,R}, the output p_k is a ten-class probability vector. The following equations implement the deterministic fusion stage (see [src/cafnet.py](src/cafnet.py)):

$$H_k(x)=-\sum_{c=1}^{C}p_c^k(x)\ln(p_c^k(x)+\varepsilon)$$

$$\bar H_k(x)=H_k(x)/\ln C,\qquad s_k(x)=\mathrm{clip}(1-\bar H_k(x),0,1)$$

$$\alpha_k(x)=\frac{s_k(x)+\varepsilon}{s_M(x)+s_R(x)+2\varepsilon},\qquad \alpha_M+\alpha_R=1$$

$$p_F(x)=\alpha_M(x)p_M(x)+\alpha_R(x)p_R(x),\qquad \hat y=\arg\max_c p_{F,c}(x)$$

Here epsilon = 1e-8. The matched control is:

$$p_{\mathrm{Equal}}(x)=0.5p_M(x)+0.5p_R(x).$$

The contribution is the integration of entropy-derived, sample-specific decision weights, not a new CNN backbone, learned fusion network, or conditional routing mechanism. No separate fusion objective or trainable fusion parameters are introduced. Lower entropy is a proxy for predictive concentration, not guaranteed correctness.

![Figure 3 — Baseline versus proposed CAF-Net](results/figures/Figure3_CAFNet_Architecture.png)

## 5. Results: fixed seed 42

### Individual CNNs (Table 2)

| Model | Accuracy (%) | Macro precision (%) | Macro recall (%) | Macro-F1 (%) | Weighted-F1 (%) |
|---|---:|---:|---:|---:|---:|
| ResNet50 | 85.32 | 84.84 | 84.13 | 84.41 | 85.29 |
| MobileNetV2 | 86.38 | 84.65 | 84.03 | 84.26 | 86.34 |
| MobileNetV3-Small | 83.12 | 82.29 | 82.20 | 82.14 | 83.01 |
| EfficientNetB0 | 82.30 | 80.74 | 80.75 | 80.72 | 82.32 |
| Custom CNN | 68.35 | 68.66 | 67.53 | 66.89 | 68.61 |

### Matched fusion comparison (Table 4)

| Method | Accuracy (%) | Macro precision (%) | Macro recall (%) | Macro-F1 (%) | Weighted-F1 (%) |
|---|---:|---:|---:|---:|---:|
| MobileNetV2 | 86.38 | 84.65 | 84.03 | 84.26 | 86.34 |
| ResNet50 | 85.32 | 84.84 | 84.13 | 84.41 | 85.29 |
| Equal probability fusion | **87.60** | **86.77** | **85.94** | **86.28** | **87.51** |
| CAF-Net | 87.52 | 86.57 | 85.85 | 86.15 | 87.44 |

CAF-Net improves both individual experts. Relative to equal fusion, the unrounded accuracy and Macro-F1 differences are −0.0816 and −0.1353 percentage points.

### Class-wise adaptive contribution (Table 5)

| Class (test N) | Mean α_M | Mean α_R | CAF-Net accuracy (%) |
|---|---:|---:|---:|
| Battery (76) | 0.4957 | 0.5043 | 89.47 |
| Biological (70) | 0.4956 | 0.5044 | 90.00 |
| Cardboard (141) | 0.4928 | 0.5072 | 92.20 |
| Clothes (189) | 0.4981 | 0.5019 | 96.30 |
| Glass (174) | 0.4933 | 0.5067 | 88.51 |
| Metal (93) | 0.4863 | 0.5137 | 73.12 |
| Paper (134) | 0.4860 | 0.5140 | 83.58 |
| Plastic (159) | 0.4927 | 0.5073 | 81.13 |
| Shoes (145) | 0.5020 | 0.4980 | 93.10 |
| Trash (45) | 0.4865 | 0.5135 | 71.11 |

ResNet50 has the higher mean weight in nine of ten classes. Trash and metal remain challenging. Class-aggregate weights cluster near equal weighting, which helps explain the near-equivalent observed performance but does not establish statistical equivalence.

### Paired statistical evidence (Table 7)

| Measurement | Result |
|---|---|
| Paired bootstrap resamples / sampling seed | 5,000 / 20261103 |
| Accuracy difference, 95% interval (pp) | [−0.4894, +0.2447] |
| Macro-F1 difference, 95% interval (pp) | [−0.5785, +0.2175] |
| Equal-only correct / CAF-only correct | 3 / 2 |
| Different predicted labels | 6 / 1,226 |
| Exact two-sided McNemar p-value | 1.000 |

Correct predictions: MobileNetV2 1,059; ResNet50 1,046; equal fusion 1,074; CAF-Net 1,073. Both fusion rules were correct on 1,071 images and incorrect on 150. With only five discordant correctness outcomes, McNemar's p = 1.000 is uninformative about equivalence. The percentile intervals cross zero; these results establish neither superiority nor equivalence. Bootstrap sampling quantifies test-case uncertainty conditional on the fixed trained checkpoints, not training-seed variability.

### Calibration (Table 8)

| Method | ECE (15 bins) | Multiclass Brier | NLL |
|---|---:|---:|---:|
| MobileNetV2 | 0.07048 | 0.21255 | 0.53912 |
| ResNet50 | 0.09318 | 0.25334 | 0.79583 |
| Equal fusion | 0.03192 | 0.18414 | 0.46798 |
| CAF-Net | 0.03569 | 0.18518 | 0.47078 |

Both fusion rules improve the archived calibration diagnostics relative to the individual experts; equal fusion has slightly lower ECE, Brier score and NLL than CAF-Net. These are descriptive diagnostics without fitting calibration parameters on the test set. The public audit script documents the binning implementation; the manuscript notes incomplete historical documentation of bin boundaries and confidence-versus-accuracy curves.

| Expert | Lowest entropy quartile accuracy (%) | Highest entropy quartile accuracy (%) |
|---|---:|---:|
| MobileNetV2 | 100.00 | 56.35 |
| ResNet50 | 99.35 | 59.61 |

Lower entropy is informative but not an infallible competence measure.

### Expert complementarity

Both experts were correct on 978 cases; MobileNetV2 alone on 81, ResNet50 alone on 68, and neither on 99. The experts disagreed on 199 cases; CAF-Net correctly resolved 95 and equal fusion 96. The hindsight oracle upper bound is 91.93%, not a deployable classifier.

The mean MobileNetV2 weight was approximately 0.49365 (SD 0.04876; 5th/50th/95th percentiles 0.40769/0.49998/0.57176); the corresponding ResNet50 mean was approximately 0.50635. Near-equal mean weights do not imply identical per-image weights.

![Figure 5 — Class-wise adaptive weights](results/figures/Figure5_CAFNet_Adaptive_Weights.png)

![Figure 6 — CAF-Net confusion matrix](results/figures/Figure6_CAFNet_Confusion_Matrix.png)

## 6. Computational analysis, robustness and interpretability

Historical single-backbone profiling (Table 3):

| Model | Parameters (M) | Checkpoint size (MB) | Latency (ms) | FPS |
|---|---:|---:|---:|---:|
| Custom CNN | 0.392 | 4.55 | 22.91 | 43.65 |
| MobileNetV3-Small | 0.945 | 11.34 | 72.17 | 13.86 |
| MobileNetV2 | 2.271 | 26.25 | 96.15 | 10.40 |
| EfficientNetB0 | 4.062 | 46.90 | 161.03 | 6.21 |
| ResNet50 | 23.608 | 270.39 | 173.64 | 5.76 |

The original profiling environment is not fully documented. Checkpoint size is not peak RAM. These measurements are not end-to-end CAF-Net benchmarks and must not be summed as measured ensemble latency.

![Figure 4 — Accuracy-efficiency trade-off](results/figures/Figure4_Accuracy_Efficiency_Tradeoff.png)

ResNet50-only robustness (Table 6):

| Condition | Accuracy (%) | Macro-F1 (%) | Δ Macro-F1 (pp) |
|---|---:|---:|---:|
| Clean | 85.32 | 84.41 | — |
| Brightness | 82.87 | 81.71 | −2.70 |
| Gaussian noise | 82.06 | 81.13 | −3.28 |
| Blur | 83.69 | 82.38 | −2.03 |
| Low contrast | 83.77 | 83.01 | −1.40 |
| Occlusion | 74.39 | 72.69 | −11.73 |

Recovered perturbations: brightness +0.15×255, Gaussian noise SD 0.08×255, 5×5 average-pooling blur, contrast factor 0.65, centered zero-valued mask spanning 25% of height and width. The archived occlusion change is reported as −11.73 pp (rounded endpoints differ by −11.72 pp). No CAF-Net-specific robustness test is claimed.

![Figure 7 — ResNet50 robustness](results/figures/Figure7_ResNet50_Robustness.png)

Figure 8 reorganizes the ten archived ResNet50 Grad-CAM examples; no new predictions or heatmaps were generated. All ten recorded predictions were incorrect. The recovered notebook sampled one image per class with a fixed sampling seed. The target is the predicted softmax score; the feature tensor is `global_average_pool_input`. Gradients are spatially averaged, followed by ReLU and normalization by the map maximum plus 10⁻⁸. Overlays use bilinear resizing and a 0.40 heatmap coefficient. Clothes and shoes were incorrectly classified as plastic with reported scores of approximately 0.949 and 0.918; these ten cases do not estimate the population error rate. This is qualitative evidence about ResNet50, not an explanation of the complete CAF-Net decision.

![Figure 8 — ResNet50 diagnostic Grad-CAM examples](results/figures/Figure8_ResNet50_GradCAM_Failure_Cases.png)

## 7. Reproduction

Clone and install dependencies:

    git clone https://github.com/agus3883/CAF-Net-Confidence-Adaptive-Dual-CNN-Fusion-for-Automated-Garbage-Classification.git
    cd CAF-Net-Confidence-Adaptive-Dual-CNN-Fusion-for-Automated-Garbage-Classification
    python -m venv .venv
    # Activate the environment for your operating system.
    pip install -r requirements.txt

Recommended Python: 3.10 or 3.11 (not a verified historical training environment).

With original aligned cached expert prediction arrays containing y_true and y_prob:

    python scripts/evaluate_cafnet.py --mobilenet predictions/MobileNetV2_scratch_seed42_test_predictions.npz --resnet predictions/ResNet50_scratch_seed42_test_predictions.npz --output results/recomputed

To reproduce the archived paired statistical and calibration audit, run:

    python scripts/audit_cached_predictions.py

The audit uses the archived CAF-Net probabilities, not a new model training run. It writes a separate recomputation report and documents the original bootstrap and calibration conventions.

Supporting numeric evidence is in [results/tables/](results/tables/), including paired statistical and calibration summaries transcribed from manuscript Tables 7–8. The evaluation script writes Table 4-style metrics and prints mean expert weights (use a separate output directory to preserve the archived CSV); it does not train CNNs or independently reproduce the full experimental pipeline. The original split must be preserved; a new stratified split with the same seed alone is not a guarantee of identical membership. The dataset is not redistributed.

The repository's existing materials include the fusion implementation, evaluation and manifest-sanitization scripts, figure assets, references and citation metadata. A sanitized copy of the fixed manifest is provided at [data/manifest_standardized_256_seed42.csv](data/manifest_standardized_256_seed42.csv) (filepaths relative to standardized_256). The [predictions/](predictions/) directory contains archived numeric test probabilities and labels for post-hoc reproduction. The matching label arrays have been checked; independent per-image identity verification is not established by the arrays alone. Checkpoints remain in the research archive. The manuscript's Data and Code Availability Statement notes that public release of the sanitized manifest had not been verified when drafted. The manifest and three numeric prediction archives are now available in this repository. The executed training notebook, checkpoint hashes, environment lockfile and full dual-expert benchmark scripts are still not verified as publicly available. Full training and newly reconstructed inference reproducibility are not established. Large checkpoints should be distributed separately if released.

## 8. Study limitations (manuscript Section 3.10)

- Only one independent training realization (seed 42); no multi-seed mean or standard deviation.
- No measured end-to-end latency, FPS or peak RAM for CAF-Net or matched equal fusion.
- Unresolved visual near-duplicate candidates; no leakage-corrected or external dataset evaluation.
- No matched ensemble-wide robustness test, validation-selected alternative fusion weights or conditional routing experiment.
- Original fitting hyperparameters and recovered inference-mode parity remain incompletely established.

The present evidence supports heterogeneous aggregation and transparent decision-level weights under the stated experimental conditions, not stable adaptive-weight superiority, generalization or deployment-efficiency advantages.

## 9. Citation and availability

### Declarations

**Author contributions:** Agus Sugianto — conceptualization, methodology, software, validation, formal analysis, investigation, data curation, visualization and original draft. Yuli Adam Prasetyo and Muharman Lubis — methodology, supervision, validation and review/editing. All authors reviewed and approved the manuscript, as stated in the paper.

**Funding:** no specific grant from public, commercial or not-for-profit funding agencies. **Conflicts of interest:** the authors declare no known financial or personal conflicts that could have influenced the work.

### Citation

Please cite the manuscript (under review; no DOI or final publication details asserted):

    @article{Sugianto2026CAFNet,
      title = {CAF-Net: Confidence-Adaptive Dual-CNN Fusion for Automated Garbage Classification},
      author = {Sugianto, Agus and Prasetyo, Yuli Adam and Lubis, Muharman},
      journal = {Jurnal RESTI (Rekayasa Sistem dan Teknologi Informasi)},
      year = {2026},
      note = {Manuscript under review}
    }

Dataset: [Garbage Classification V2](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2).
Code: [src/cafnet.py](src/cafnet.py) and [scripts/evaluate_cafnet.py](scripts/evaluate_cafnet.py).
See [CITATION.cff](CITATION.cff) for citation metadata.

Generative AI tools assisted with language refinement, organization and selected code drafting/debugging. Authors remain responsible for the scientific content and verification. No software license is asserted unless supplied by the repository owner; the dataset remains subject to its original terms.

Contact: Agus Sugianto (agus3883@gmail.com).
