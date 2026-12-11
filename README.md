# Quality-aware global Alpha Shape scale selection and reliability screening for LiDAR-based citrus canopy surface area estimation

**Authors:** Wenjie Li, Huibin Li, Wenhuan Liu, Qian Chen, Guoxun Cong, Xintao Lin, Junjie Huang, Hongen Liu, Yongqiang Zheng, and Jianping Qian.

The manuscript is undergoing major revision at *Plant Phenomics*. Cite the manuscript as described in [CITATION.cff](CITATION.cff).

## What this repository provides

This reference implementation covers point-cloud quality characterization, candidate-scale error prediction, global Alpha Shape scale selection, and reliability screening. It includes the core MATLAB and Python routines, the frozen feature order and model settings, and a worked synthetic example.

## Repository structure

```text
.
├── .gitignore
├── README.md
├── CITATION.cff
├── requirements.txt
├── USAGE_NOTICE.md
├── code/
│   ├── 01_point_cloud_and_alpha_geometry/
│   │   ├── standardize_xyz.m
│   │   ├── alpha_geometry.m
│   │   └── canopy_design.m
│   ├── 02_quality_descriptor_extraction/
│   │   ├── extract_quality_features.m
│   │   └── feature_catalog.csv
│   ├── 03_model_training_and_evaluation/
│   │   ├── candidate_error_models.py
│   │   └── model_config.json
│   └── 04_alpha_selection_and_reliability/
│       └── alpha_selection_and_screening.py
├── examples/
│   ├── README.md
│   ├── synthetic_crown_xyz.csv
│   ├── synthetic_cloud_descriptors.csv
│   ├── synthetic_candidate_geometry.csv
│   ├── synthetic_training_input.csv
│   ├── illustrative_candidate_risks.csv
│   └── illustrative_screening.csv
└── patent/
    ├── README.md
    └── CN2026118174104_Acceptance_Notice_2026-11-17_Redacted.pdf
```

## Method overview

1. **Point cloud and geometry.** Start from an individually segmented tree cloud with metre XYZ coordinates. Remove nonfinite coordinates and duplicate rows, order the unique points lexicographically, and translate each coordinate minimum to zero. The controlled benchmark uses two random replicates, four signed horizontal truncations, and two vertical truncations at each retention. Horizontal masks use the full cloud's centered XY covariance. The dominant component of PC1 is signed positive, with X taking precedence on ties, and PC2 is rotated 90° counterclockwise from PC1. Truncations use the stable ascending order of the signed projection. Upper truncation retains the lowest Z points, and lower truncation retains the highest Z points. The code returns boundary surface area and enclosed volume at each candidate scale. Complete-cloud area and volume at 0.05 m define REF05.
2. **Quality descriptors.** The observed cloud supplies 67 descriptors. The [feature catalog](code/02_quality_descriptor_extraction/feature_catalog.csv) gives their units, meanings and input order for each model. The excluded fields are `nn_query_n`, `voxel_grid`, `voxel_occupied_count`, `voxel_empty_fraction`, and `pca_eig1`–`pca_eig3`.
3. **Candidate error models.** ExtraTrees predicts the absolute relative surface-area error of each candidate against REF05, in percent of reference area. Volume accompanies the chosen scale as a separate geometric output. Model input starts with one, 44 or 60 quality descriptors according to configuration, followed by α and ln α. Each fold fits its own median imputer. Candidate error metrics use the mean of the five held-out predictions per candidate in development and a frozen development fit for external cohorts.
4. **Selection and screening.** Candidate error predictions are clipped at zero. Choose the scale with minimum predicted error, using the smaller α when predictions tie. The minimum is the estimated residual risk. The gate accepts when risk is at or below the chosen threshold. Calibration scans the 5% rank grid and keeps the largest cut for which both the ranked prefix and the threshold-accepted set, including boundary ties, reach 90% Within-20. If no cut qualifies, all estimates are flagged and accepted-set Within-20 is undefined. The study used separate proper-training, calibration and test trees in strict internal screening. Local calibration uses the frozen predictor and reference observations from disjoint target trees. The optional A-domain gate checks six descriptors against development-only 1st and 99th percentiles. At most one may fall outside the bounds. With the gate, only eligible calibration conditions determine the local threshold, and acceptance in the test set requires both eligibility and a qualifying risk.

## Key parameters

| Setting | Study value |
| --- | --- |
| Candidate α (m) | 0.02, 0.03, 0.05, 0.075, 0.75 |
| Operational reference | Full-cloud Alpha Shape with α = 0.05 m. MATLAB defaults `HoleThreshold = 0` and `RegionThreshold = 0` |
| Retention | 90%, 85%, 75%, 65%, 60%, 50%, 25%, 10%, keeping `max(4, round(N × retention))` points in MATLAB |
| Sampling patterns | Rand1, Rand2, +PC1, −PC1, +PC2, −PC2, Upper, Lower |
| Random thinning | MATLAB `twister` and `randperm`, seed `2026 + 100000 × numeric tree key + 100 × integer percent retention + replicate` |
| Descriptor defaults | Up to 5,000 nearest-neighbor queries, up to 100,000 PCA points with seed offset 99,173, normalized 12³ voxel grid, 12 profile bins and 36 azimuth bins |
| Model inputs | Density-only (median NN spacing + 2 scale inputs), Transfer (44 + 2), Full-quality (60 + 2) |
| Regressor | 700 ExtraTrees estimators, minimum leaf size 4, max features 0.75, median imputation |
| Validation | 5 repeats of 5 tree-grouped folds. Split seed base 2026, with model and calibration offsets in [the configuration](code/03_model_training_and_evaluation/model_config.json) and code |
| Screening | Within-20 threshold of 20% absolute relative area error, 90% calibration target, 5% rank grid |
| Study deployment threshold | Transfer τ = 16.5324% as reported. The code retains full precision for boundary comparisons. Treat this as a study-specific operating point and validate or recalibrate for a new target cohort |

The 64-condition analysis reused archived geometry and descriptors for four retentions (75%, 50%, 25%, 10%) crossed with the six random and horizontal patterns. The other 40 states follow the added-condition seed sequence `34000000 + 1000 × numeric tree key + added state index`. The archived descriptor branch uses `17000000 + 10000 × numeric tree key + original one-based condition row`, with the full-cloud export row followed by eight random and sixteen horizontal rows. It uses the unique XYZ before the added-condition translation step, as in the original extractor. Supply the original full-cloud row for legacy seed replay. A standalone tree can use row 1. The original study's row and tree keys are retained in its internal records.

## Software environment and examples

MATLAB **R2023a** provides `alphaShape`, `surfaceArea` and `volume`. The feature module uses Statistics and Machine Learning Toolbox functions including `knnsearch` and `prctile`. Python **3.10.18** and the NumPy, pandas, SciPy and scikit-learn versions in [requirements.txt](requirements.txt) match the archived model environment for these functions.

See [the worked example](examples/README.md) for the MATLAB calls, table keys, expected columns, and Python screening example. Use your own independent tree groups when evaluating or fitting any model. Screening after deployment uses quality descriptors and predicted errors. Observed reference errors are used to calibrate and evaluate the screening rule.

## Reproducibility scope

The code documents the method for inspection, comparison and adaptation. Example data illustrate the calculations and file formats. Exact numerical reproduction of the manuscript requires the complete study datasets, frozen condition and group manifests, and matching software versions. The full point-cloud archive, intermediate result tables and fitted study weights are outside this public reference package. For research access to underlying point clouds, contact the corresponding authors.

## Related patent application

The China National Intellectual Property Administration accepted Chinese invention patent application **202611817410.4**, **基于当前点云质量的果树冠层重建与可靠性筛查方法**. The application was filed and the acceptance notice was issued on **17 November 2026**, before this reference implementation was prepared for public release. The first public release date is determined by the actual GitHub record.

The acceptance notice documents filing and acceptance. The latest status documented here is a pending application. See the [patent record and redacted notice](patent/README.md) and the [usage notice](USAGE_NOTICE.md). Public availability of the code does not imply any transfer or waiver of patent rights.

