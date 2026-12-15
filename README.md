# Deep Learning-Based Intrusion Detection in Software-Defined Networks (SDN)

Applied Deep Learning (194.077), TU Wien, 2026W
**Student:** Mossaab Bessadok (12602973)
**Project type:** Beat the classics (GRU vs. Random Forest)

## Assignment 2 Summary

- **Metric:** Macro-F1 over 6 classes (`BFA`, `DDoS`, `DoS`, `Normal`, `Probe`, `Web-Attack`) on the test set (`BOTNET` and `U2R` are reported per class), plus false positive rate.
- **Target:** Macro-F1 >= 0.75
- **Achieved:** Random Forest: `0.882` (W=1) / `0.885` (W=10); GRU: `0.854` (W=5) on the blocked split. Both reach the target.
- **Time spent so far:** 49 hours (details below).

## 1. Goal

The task is to classify each SDN network flow as `Normal` or as one of seven attack types (DoS, DDoS, Probe, BFA, Web-Attack, BOTNET, U2R). I want to check whether a GRU reading a short sequence of flows beats a tuned Random Forest, and whether any gain comes from the neural network itself or just from seeing multiple flows at once.

## 2. Dataset and Cleaning

I use the [InSDN dataset](http://aseados.ucd.ie/datasets/SDN/) (Elsayed et al., 2020), collected in a Mininet / Open vSwitch / ONOS testbed with CICFlowMeter features.

The three CSV files (`Normal_data.csv`, `OVS.csv`, `metasploitable-2.csv`) have 343,889 rows and 84 columns (slightly less than the 343,939 rows mentioned in the paper). Since the CSV files are too big for Git, they are not in the repo — to run the training scripts yourself, download them from the link above and put them in `data/`.

While exploring the data, I had to fix a few issues before training:
- `OVS.csv` has `"DDoS "` with a trailing space, so I stripped whitespace from all labels (giving 8 clean classes).
- About 46% of rows are exact duplicates on the feature columns (98.75% of DDoS), so I dropped feature duplicates before splitting to avoid train/test leakage.
- 79 groups of rows had identical features but different labels (mostly BFA vs. Probe); I dropped those ambiguous rows.
- 12 feature columns were constant everywhere, so I dropped them.
- `Flow ID`, `Src IP`, `Dst IP`, `Src Port`, `Dst Port`, and `Timestamp` are never used as model features so the model cannot just memorize testbed IPs or times.
- There were no `NaN` or `inf` values in the raw CSVs.

After cleaning, **184,776 flows** and **65 features** remain:

| Class | Raw | After cleaning |
|---|---:|---:|
| Probe | 98,129 | 67,066 |
| Normal | 68,424 | 64,217 |
| DoS | 53,616 | 50,309 |
| DDoS | 121,942 | 1,520 |
| BFA (brute force) | 1,405 | 1,300 |
| Web-Attack | 192 | 183 |
| BOTNET | 164 | 164 |
| U2R | 17 | 17 |
| **Total** | **343,889** | **184,776** |

### Splits

A random split would leak nearly identical neighboring attack flows between train and test. Instead, I sort each class by time (keeping original CSV order on ties) and scale features using `StandardScaler` fit on the training split only:

- **Blocked split (main):** Each class with >= 50 flows is split into contiguous time blocks, with a small gap dropped on the training side next to held-out blocks. Different seeds assign different blocks to train/val/test so known attack runs appear in all splits.
- **Chronological split (stress test):** The first 70% of each class goes to train, next 15% to validation, and last 15% to test (testing on later, unseen attack runs).

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Probe | 46,946 | 10,060 | 10,060 |
| Normal | 44,952 | 9,633 | 9,632 |
| DoS | 35,216 | 7,546 | 7,547 |
| DDoS | 1,064 | 228 | 228 |
| BFA | 910 | 195 | 195 |
| Web-Attack | 128 | 27 | 28 |
| BOTNET | 115 | 25 | 24 |
| U2R | 12 | 3 | 2 |
| **Total (chronological)** | **129,343** | **27,717** | **27,716** |

## 3. How Flows Form a GRU Window

1. Sort all flows by timestamp and group them by **destination IP** (not source IP, because DDoS spoofs a new source IP almost every flow).
2. A sample of length `W` is the last `W` flows to that destination IP ending at flow `i`.
3. The label of the sample is the label of the newest flow `i`.
4. If a destination has fewer than `W` earlier flows, the front is padded with zeros (which equals the average flow after scaling).
5. Any window that mixes flows from different splits (e.g. train + test) is dropped.

```
Flows to one Dst IP (time order):   f1  f2  f3  ...  f10  f11
Window at f10 (W = 10):             [f1 ... f10]  -> label of f10
Window at f11 (W = 10):             [f2 ... f11]  -> label of f11
```

Each flow has 65 features. The GRU reads the `W` vectors in order and passes its final hidden state through dropout and a linear layer to predict one of the 8 classes. A concrete CSV row and `W=5` window example from the data is in [`docs/window_example.md`](docs/window_example.md).

One limitation is that InSDN timestamps only have 1-minute resolution, so flow ordering within the same minute is approximate.

## 4. Models and Fair Comparison

To address the Assignment 1 feedback about comparing models with the same context, both models are tested with single flows (`W=1`) and windows (`W=5`, `W=10`), where Random Forest gets all `W` flows concatenated into one flat vector:

| Model | Input | Why it is included |
|---|---|---|
| Random Forest (`W=1`) | 1 flow | Standard single-flow baseline |
| GRU (`W=1`) | 1 flow | Checks if the neural network helps without extra context |
| Random Forest (`W=5, 10`) | `W` flows concatenated | Checks if extra context helps Random Forest too |
| GRU (`W=5, 10`) | `W` flows in sequence | Main sequence model |

Random Forest uses 25 random-search settings per window length with `class_weight="balanced"`. The GRU uses inverse-frequency class weights (`power=0.5`, tuned on validation macro-F1).

## 5. Evaluation

- **Main metric:** Macro-F1 over 6 classes (`BFA`, `DDoS`, `DoS`, `Normal`, `Probe`, `Web-Attack`). `U2R` has only 2 test flows (and 0 windows at `W >= 5`), and `BOTNET` also has very few test windows at larger `W`, so both are reported per class instead of in the 6-class average.
- **Secondary:** Per-class F1, confusion matrix, and false positive rate (Normal flows predicted as an attack).

## 6. Results

All numbers below are test-set macro-F1 over the 6 classes, averaged over 3 seeds (`mean +/- std`), where each seed defines a split shared by both models.

### Blocked split (known attack runs, target 0.75)

| Model | W=1 | W=5 | W=10 |
|---|---:|---:|---:|
| Random Forest (25-setting random search) | 0.882 +/- 0.004 | 0.878 +/- 0.004 | 0.885 +/- 0.003 |
| GRU (128 units, 2 layers, dropout 0.2) | 0.807 +/- 0.009 | 0.854 +/- 0.003 | 0.848 +/- 0.012 |

False positive rate: Random Forest 0.045% / 0.008% / 0.000%, GRU 0.138% / 0.039% / 0.000%.

| Class | RF W=1 | GRU W=1 | RF W=5 | GRU W=5 | RF W=10 | GRU W=10 |
|---|---:|---:|---:|---:|---:|---:|
| BFA | 0.785 | 0.567 | 0.946 | 0.893 | 0.972 | 0.879 |
| DDoS | 0.986 | 0.976 | 0.998 | 0.988 | 1.000 | 0.994 |
| DoS | 0.996 | 0.970 | 0.998 | 0.988 | 0.998 | 0.999 |
| Normal | 0.997 | 0.998 | 0.998 | 1.000 | 0.998 | 1.000 |
| Probe | 0.996 | 0.973 | 1.000 | 0.990 | 1.000 | 0.998 |
| Web-Attack | 0.532 | 0.356 | 0.327 | 0.269 | 0.338 | 0.217 |
| BOTNET | 0.984 | 0.961 | 1.000 | 0.983 | 0.989 | 0.989 |

### GRU variants at W=5 (GRU minus Random Forest on the same split)

| Variant | Difference |
|---|---:|
| Baseline | -0.023 +/- 0.005 |
| Weight decay 1e-4 | -0.015 +/- 0.006 |
| Hidden size 256 | -0.021 +/- 0.011 |
| Class-weight power 1.0 | -0.046 +/- 0.041 |

None of the three variants clearly beat the baseline GRU.

### Chronological split (later, unseen attack runs)

| Model | W=1 | W=5 |
|---|---:|---:|
| Random Forest | 0.684 +/- 0.029 | 0.630 +/- 0.019 |
| GRU | 0.626 +/- 0.029 | 0.533 +/- 0.047 |

### Takeaways and Limits

- Both models pass the `0.75` target on the blocked split, and Random Forest beats the GRU on both splits.
- The GRU had a much smaller tuning budget (8 settings at W=1 + 3 variants at W=5, vs. 25 settings per window for Random Forest).
- Using windows helps the GRU a lot on known brute-force (`BFA`) attacks, but hurts both models on unseen attack runs in the chronological split.
- `Web-Attack` (183 flows) stays difficult for every model.
- Rare classes only have a few blocks, so seeds can overlap in their test flows (making their std look smaller than it is). Also, validation F1 > 0.99 for `W >= 5` did not predict test F1 well.
- Elsayed et al. (2020) used 5-fold cross-validation on a random 80/20 split, which leaks near-duplicate flows across folds, so their numbers are not directly comparable. Tang et al. (2016) and Niyaz et al. (2017) use older datasets.

## 7. Time Tracking

| Task | Planned hours | Actual hours |
|---|---:|---:|
| Dataset acquisition and preprocessing | 10 | 14 |
| Random Forest baseline | 5 | 6 |
| Designing and building the GRU | 10 | 9 |
| Training and fine-tuning | 14 | 16 |
| Building the application | 6 | 4 |
| Writing the final report (Assignment 3) | 6 | 0 |
| Preparing the presentation (Assignment 3) | 3 | 0 |
| **Total** | **54** | **49** |

Preprocessing and experiments took longer than planned because of duplicate/ambiguous label cleanup, switching to the blocked split, adding windowed Random Forest comparisons, and running multi-seed evaluations.

## 8. How to Run

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

To re-run the experiments (needs the 3 CSV files in `data/`):

```bash
uv run python scripts/run_random_forest_seeds.py
uv run python scripts/run_random_forest_chronological.py
uv run python scripts/run_gru.py --window-length 5 --hidden-size 128 --num-layers 2 --dropout 0.2 --seed 0
uv run python scripts/summarize_comparison.py
```

To run the Streamlit demo app (uses `app/sample_flows.csv` and `models/gru_bundle.pt`, which can be exported with `scripts/export_model_bundle.py`):

```bash
uv run streamlit run app/streamlit_app.py
```

## 9. Repository Layout

```
src/intrusion_detection/   data loading, preprocessing, metrics, RF, GRU, training, inference
app/                       Streamlit app and sample CSV (1,259 flows)
scripts/                   experiment, summary, sample CSV, and model export scripts
tests/                     45 unit tests
results/                   saved experiment JSONs and summary table
docs/window_example.md     worked example of one CSV row and a W=5 window
```

## 10. References

1. Tang, T. A., Mhamdi, L., McLernon, D., Zaidi, S. A. R., & Ghogho, M. (2016). Deep Learning Approach for Network Intrusion Detection in Software Defined Networking. *WINCOM 2016*. https://doi.org/10.1109/WINCOM.2016.7777224
2. Ataa, M. S., Sanad, E. E., & El-khoribi, R. A. (2024). Intrusion detection in software defined network using deep learning approaches. *Scientific Reports*. https://doi.org/10.1038/s41598-024-79001-1
3. Niyaz, Q., Sun, W., & Javaid, A. Y. (2017). A Deep Learning Based DDoS Detection System in Software-Defined Networking (SDN). *EAI Endorsed Transactions on Security and Safety*, 4(12), e2. https://doi.org/10.4108/eai.28-12-2017.153515
4. Elsayed, M. S., Le-Khac, N.-A., & Jurcut, A. D. (2020). InSDN: A Novel SDN Intrusion Dataset. *IEEE Access*, 8, 165263-165284. https://doi.org/10.1109/ACCESS.2020.3022633
5. InSDN dataset download: http://aseados.ucd.ie/datasets/SDN/
