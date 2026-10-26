# Applied Deep Learning – Assignment 1 (Initiate)

**Student:** Mossaab Bessadok

**Matriculation number:** 12602973

**Project:** Deep Learning-Based Intrusion Detection in Software-Defined Networks (SDN)

**Project type:** Beat the classics


## 1. References

1. Tang, T. A., Mhamdi, L., McLernon, D., Zaidi, S. A. R., & Ghogho, M. (2016). Deep Learning Approach for Network Intrusion Detection in Software Defined Networking. WINCOM.
2. Ataa, M. S., Sanad, E. E., & El-khoribi, R. A. (2024). Intrusion detection in software defined network using deep learning approaches. Scientific Reports. DOI: 10.1038/s41598-024-79001-1.
3. Niyaz, Q., Sun, W., & Javaid, A. Y. (2017). A Deep Learning Based DDoS Detection System in Software-Defined Networking (SDN). EAI Endorsed Transactions on Security and Safety, 4(12), e2.
4. Elsayed, M. S., Le-Khac, N.-A., & Jurcut, A. D. (2020). InSDN: A Novel SDN Intrusion Dataset. IEEE Access, 8, 165263–165284.

## 2. Topic and project type

I want to detect attacks in SDN traffic (DDoS, DoS, probing, brute-force, web attacks) with deep learning. The advanced course topic I'm using is Recurrent Neural Networks (GRU) applied to sequences of network flows.

The project type is "Beat the classics". Random Forests are the standard approach for flow-based intrusion detection, so the plan is to build a tuned Random Forest baseline and a GRU-based deep model, and compare them honestly. To make the comparison fair, both models use the same split, the same features, the same preprocessing and the same evaluation metric. I'll use macro-F1 as the main metric because the data is imbalanced. The Random Forest will be tuned properly, not left at defaults.

## 3. Project idea and approach

SDN moves the control plane into a central controller, which makes it a good target for DDoS and intrusion attacks. The task is to classify each network flow as normal or as a specific attack type.

What I plan to do:

1. A tuned Random Forest baseline on per-flow features (scikit-learn).
2. A GRU over short windows of consecutive flows from the same source. Attacks usually have temporal patterns, so sequences of flows should carry information that a single-flow classifier cannot see. This is the main deep model.
3. Handle class imbalance (class weights) and tune the GRU hyperparameters (learning rate, hidden size, dropout, window length). I'll try a few window lengths since that is the key design choice for the sequence model.
4. A small Streamlit dashboard on top of the trained model. You upload a flow CSV and it shows the predicted labels and the attack-type distribution.

I'll evaluate with macro-F1, per-class precision/recall, a confusion matrix and the false-positive rate. The results go against the Random Forest baseline, and I'll also compare with what the referenced papers report.

## 4. Dataset

I'm using InSDN, a public intrusion detection dataset that was generated in an SDN environment (Mininet with ONOS/OpenDaylight and Open vSwitch). It has normal traffic and several attack types: DoS, DDoS, probe/port scan, brute-force, web attacks, botnet and U2R. In total there are 343,939 flow records (about 68,000 normal and 275,000 attack flows) with 84 CICFlowMeter features per flow, plus labels. It's already available as CSV, so I don't need to collect any data myself.

The dataset is imbalanced (roughly 20% normal vs 80% attack, and some attack types are much rarer than others), so I'll report macro-averaged precision/recall/F1 instead of accuracy, and handle the imbalance with class weights during training.

Preprocessing: remove duplicates, NaN and inf values, drop identifier columns like IPs and timestamps to avoid leakage, normalize the features, do a stratified train/validation/test split, and build sliding windows for the GRU.

## 5. Work-breakdown structure

| Task | Description | Hours |
|---|---|---|
| Dataset acquisition & preprocessing | Download InSDN, clean, feature selection, scaling, splits, build sliding windows | 10 |
| Random Forest baseline | Tuned Random Forest, shared evaluation code (same splits and metrics as the GRU) | 5 |
| Designing & building the GRU | PyTorch GRU classifier, windowed dataset/dataloader, training loop | 10 |
| Training & fine-tuning | Hyperparameter search (learning rate, hidden size, dropout, window length), imbalance handling, comparison to the baseline | 14 |
| Building the application | Streamlit dashboard (upload CSV → predicted labels and attack-type distribution) | 6 |
| Writing the final report | Method, results, comparison with the state of the art | 6 |
| Preparing the presentation | Slides and short talk | 3 |
| **Total** | | **54** |
