# CAF-Net: Confidence-Adaptive Dual-CNN Fusion for Automated Garbage Classification

**Authors:** Agus Sugianto, Yuli Adam Prasetyo, and Muharman Lubis

Research repository accompanying the CAF-Net manuscript submitted to Jurnal RESTI (Rekayasa Sistem dan Teknologi Informasi). Manuscript status: under review. Documentation aligned with the revised manuscript, December 2026.

## 1. Research motivation and contributions

CAF-Net investigates whether image-specific entropy weighting adds predictive value beyond heterogeneous CNN ensembling. It combines MobileNetV2 and ResNet50 at the decision level, not at the feature level.

- **C1 — Parameter-free adaptive fusion:** normalized predictive entropy determines an image-specific contribution from each independently trained expert.
- **C2 — Controlled comparison:** both experts, equal-probability fusion and CAF-Net are evaluated on identical held-out cases using the same expert checkpoints.
- **C3 — Diagnostic evidence:** paired statistical analysis, predictive calibration, error complementarity and class-wise weight analysis characterize the strengths and limitations of the fusion rule.

**Main finding:** combining the experts improves on either individual CNN. Equal fusion marginally exceeds CAF-Net on this fixed test set. The incremental advantage of entropy adaptation is not established.

## 2. Dataset and preprocessing

[Garbage Classification V2 (Kaggle)](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2), standardized_256 representation; 12,259 RGB images across ten categories: battery, biological, cardboard, clothes, glass, metal, paper, plastic, shoes and trash.

| Split | Images |
|---|---:|
| Training | 9,807 |
| Validation | 1,226 |
| Held-out test | 1,226 |
| Total | 12,259 |

The original approximately 80:10:10 stratified manifest uses seed 42. RGB inputs are resized to 224 × 224; the recovered inference notebook uses bilinear interpolation and float32. Augmentation (horizontal flips, rotation, zoom, translation and brightness/contrast adjustments) was restricted to training. Class weights are calculated from training labels only:

$$w_c=\frac{N_{\mathrm{train}}}{C n_c},\quad C=10.$$

The recovered inference graph applies the model-specific MobileNetV2 and ResNet50 preprocessing functions. Exact training augmentation magnitudes, optimizer and fitting settings are not verified.

A retrospective audit of 12,259 files reported zero unreadable/missing files and zero byte-identical SHA-256 duplicate groups. A 64-bit dHash screen identified 26 identical-hash cross-split groups and 7,742 cross-split candidate pairs at Hamming distance ≤4. These are candidate similarities, not confirmed duplicates; complete visual adjudication and leakage-corrected evaluation are outstanding. The original split was not modified.

![Figure 1 — Dataset preparation and preprocessing pipeline](results/figures/Figure1_Dataset_Preprocessing.png)

## 3. Research framework and training evidence

Five CNN baselines were independently trained from random initialization using the fixed manifest. Checkpoints were selected by validation Macro-F1. MobileNetV2 and ResNet50 were retained as heterogeneous experts.

| Model | Best validation epoch | Total epochs |
|---|---:|---:|
| Custom CNN | 58 | 81 |
| MobileNetV2 | 57 | 81 |
| MobileNetV3-Small | 63 | 86 |
| EfficientNetB0 | 69 | 76 |
| ResNet50 | 86 | 93 |

The reconstructed expert graph uses weights=None, include_top=False, global average pooling, dropout 0.25 and a ten-unit softmax classifier. The recovery notebook evaluation batch size is 64; this is not a verified training batch size. Its nested backbone is constructed with training=True, so original inference-mode and batch-normalization behavior require reconciliation before claiming fresh inference parity. The analyses below use archived aligned prediction arrays.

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

### Paired statistical evidence (Table 7)

| Measurement | Result |
|---|---|
| Paired bootstrap resamples / sampling seed | 5,000 / 20261103 |
| Accuracy difference, 95% interval (pp) | [−0.4894, +0.2447] |
| Macro-F1 difference, 95% interval (pp) | [−0.5785, +0.2175] |
| Equal-only correct / CAF-only correct | 3 / 2 |
| Different predicted labels | 6 / 1,226 |
| Exact two-sided McNemar p-value | 1.000 |

Intervals cross zero; these results establish neither superiority nor equivalence. Bootstrap sampling quantifies test-case uncertainty conditional on the fixed trained checkpoints, not training-seed variability.

### Calibration (Table 8)

| Method | ECE (15 bins) | Multiclass Brier | NLL |
|---|---:|---:|---:|
| MobileNetV2 | 0.07048 | 0.21255 | 0.53912 |
| ResNet50 | 0.09318 | 0.25334 | 0.79583 |
| Equal fusion | 0.03192 | 0.18414 | 0.46798 |
| CAF-Net | 0.03569 | 0.18518 | 0.47078 |

These are descriptive diagnostics without fitting calibration parameters on the test set.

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

| Condition | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|
| Clean | 85.32 | 84.41 |
| Brightness | 82.87 | 81.71 |
| Gaussian noise | 82.06 | 81.13 |
| Blur | 83.69 | 82.38 |
| Low contrast | 83.77 | 83.01 |
| Occlusion | 74.39 | 72.69 |

Recovered perturbations: brightness +0.15×255, Gaussian noise SD 0.08×255, 5×5 average-pooling blur, contrast factor 0.65, centered zero-valued mask spanning 25% of height and width. The archived occlusion change is reported as −11.73 pp (rounded endpoints differ by −11.72 pp). No CAF-Net-specific robustness test is claimed.

![Figure 7 — ResNet50 robustness](results/figures/Figure7_ResNet50_Robustness.png)

Figure 8 reorganizes the ten archived ResNet50 Grad-CAM examples; no new predictions or heatmaps were generated. All ten recorded predictions were incorrect. The recovered notebook sampled one image per class with a fixed sampling seed. The target is the predicted softmax score; the feature tensor is global_average_pool_input; the overlay coefficient is 0.40. This is qualitative evidence about ResNet50, not an explanation of the complete CAF-Net decision.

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

    python scripts/evaluate_cafnet.py --mobilenet predictions/MobileNetV2_scratch_seed42_test_predictions.npz --resnet predictions/ResNet50_scratch_seed42_test_predictions.npz --output results/tables

To reproduce the archived paired statistical and calibration audit, run:

    python scripts/audit_cached_predictions.py

The audit uses the archived CAF-Net probabilities, not a new model training run. It writes a separate recomputation report and documents the original bootstrap and calibration conventions.

Supporting numeric evidence is in [results/tables/](results/tables/), including paired statistical and calibration summaries transcribed from manuscript Tables 7–8. This script writes Table 4-style metrics and prints mean expert weights; it does not train CNNs or independently reproduce the full experimental pipeline. The original split must be preserved; a new stratified split with the same seed alone is not a guarantee of identical membership. The dataset is not redistributed.

The repository's existing materials include the fusion implementation, evaluation and manifest-sanitization scripts, figure assets, references and citation metadata. A sanitized copy of the fixed manifest is provided at [data/manifest_standardized_256_seed42.csv](data/manifest_standardized_256_seed42.csv) (filepaths relative to standardized_256). The [predictions/](predictions/) directory contains archived numeric test probabilities and labels for post-hoc reproduction. The matching label arrays have been checked; independent per-image identity verification is not established by the arrays alone. Checkpoints remain in the research archive. The exact executed training configuration and historical environment are not established. Large checkpoints should be distributed separately if released.

## 8. Study limitations

- Only one independent training realization (seed 42); no multi-seed mean or standard deviation.
- No measured end-to-end latency, FPS or peak RAM for CAF-Net or matched equal fusion.
- Unresolved visual near-duplicate candidates; no leakage-corrected or external dataset evaluation.
- No matched ensemble-wide robustness test, validation-selected alternative fusion weights or conditional routing experiment.
- Original fitting hyperparameters and recovered inference-mode parity remain incompletely established.

The present evidence supports heterogeneous aggregation and transparent decision-level weights under the stated experimental conditions, not stable adaptive-weight superiority, generalization or deployment-efficiency advantages.

## 9. Citation and availability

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
