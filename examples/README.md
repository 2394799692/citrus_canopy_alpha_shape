# Worked synthetic example

The XYZ file contains **6,000 synthetic points in one ellipsoidal cloud**. Coordinates are in metres. The points were generated with NumPy seed 20261211 and translated to local minima of zero. The cloud has no location or field identity.

| File | Contents |
| --- | --- |
| `synthetic_crown_xyz.csv` | One XYZ point per row, with header `x,y,z` |
| `synthetic_cloud_descriptors.csv` | The 67 MATLAB descriptors for six selected conditions, including the complete cloud. `ConditionID` joins these records to candidate geometry. |
| `synthetic_candidate_geometry.csv` | Five α rows for each of those six conditions. `Area` and `AreaRef` are m². `Volume` and `VolumeRef` are m³. Error and bias columns are in percent. |
| `synthetic_training_input.csv` | Twenty-five degraded candidate rows joined to current-cloud features and `AreaAE`. `TreeID` is an illustrative grouping key. A single tree illustrates the input format. Fit and validate on a separate group-labeled study dataset. |
| `illustrative_candidate_risks.csv` | Twenty-five hand-set risk values on the five degraded example states for demonstrating selection and threshold comparisons. Geometry columns come from the synthetic cloud. |
| `illustrative_screening.csv` | One selected α and accept/flag outcome per degraded state, computed from the hand-set risks and the study's frozen Transfer threshold. |

## MATLAB geometry and descriptors

Run from the repository root in MATLAB R2023a with Statistics and Machine Learning Toolbox.

```matlab
addpath(fullfile('code','01_point_cloud_and_alpha_geometry'));
addpath(fullfile('code','02_quality_descriptor_extraction'));
xyz = readmatrix(fullfile('examples','synthetic_crown_xyz.csv'), 'NumHeaderLines', 1);
[geometry, descriptors] = canopy_design(xyz, 1, 1);
disp(geometry(1:10,:));
```

The function returns the full 65 current-cloud rows (complete plus 64 degraded) and 325 state-by-scale geometries. The CSVs show six selected states. Some 0.02 m candidates have zero area and volume on this example. The status column preserves this outcome. The surface reconstruction and features require an individually segmented crown. Prepare segmentation and ground removal before calling these functions.

For one existing observed cloud, apply `standardize_xyz` and then `extract_quality_features(xyz, seed, 5000, 100000, 12, 12, 36)`. For geometry at a chosen scale, call `alpha_geometry(xyz, [chosen_alpha], true)`. For deployment, the 64 perturbation states are unnecessary.

## Python selection and screening

Install the packages from [requirements.txt](../requirements.txt) in a Python 3.10 environment. From the repository root, in a Python session:

```python
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path("code", "04_alpha_selection_and_reliability")))
from alpha_selection_and_screening import (
    select_alpha, screen, TRANSFER_DEPLOYMENT_THRESHOLD,
)

rows = pd.read_csv("examples/illustrative_candidate_risks.csv")
selected = select_alpha(rows)
result = screen(selected, TRANSFER_DEPLOYMENT_THRESHOLD)
print(result[["ConditionID", "Alpha", "Risk", "RiskCut", "Accepted"]])
```

The five conditions yield three accepted values and two flagged values. The equal-risk 0.03 m and 0.05 m candidates for `R75_Rand1` select 0.03 m. These hand-set inputs demonstrate the decision rule. They provide no estimate of fitted accuracy.

## Applying the model code to your own data

- Make `ConditionID` unique for each tree–condition combination. Candidate rows for that combination share `TreeID` and cover all five α values. Assign one group ID to records that must stay together. For known shared sources, use the same group in validation or exclude the duplicates from independent evaluation.
- Supply the descriptors and observed candidate errors to `candidate_oof` in `candidate_error_models.py`. Use `consensus_oof` for standard held-out candidate averages and call `strict_outer_screening` separately on predictions produced with `strict=True`.
- Fit a deployment estimator on development rows using `fit_deployment`. Use `predict_candidates` on external rows, supplying `Alpha` and the corresponding descriptor columns. The module adds or overwrites the two scale inputs and arranges features in the frozen order. Supply `AreaAE` in percent when calculating metrics or calibrating thresholds.
- For transfer screening, apply the development threshold without fitting to the external cohort, or supply independent target-domain calibration and test trees to `apply_local_threshold`. Obtain optional domain bounds with `development_bounds` using development states.

The example uses only synthetic geometry and illustrative risks. The supplied reference methods can be inspected without access to study data.
