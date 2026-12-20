# Explainable Semantic Communication Framework for AI-Assisted Remote Patient Monitoring Using Deep Learning and Clinical NLP

## 1. Project Overview
This project presents an end-to-end research framework that couples multimodal deep learning, explainable AI (XAI), and clinical natural language processing (NLP) with an adaptive semantic communication architecture for remote patient monitoring (RPM).

By moving beyond traditional high-bandwidth continuous waveform streaming, the framework transforms synchronized raw physiological signals (**ECG**, **PPG**, and **SpO2**) into **Explainable Semantic Health Events (ESHE)**. These events are prioritized dynamically via **Confidence-Aware Explainable Semantic Prioritization (CAESP)** and communicated over constrained network channels via **MQTT / Mosquitto**, while retaining on-demand access to original raw waveforms for clinical verification.

---

## 2. Core Architectural Pillars

1. **Physiological Data Ingestion:** Synchronized acquisition of multi-rate ECG, PPG, and SpO2 time-series.
2. **Signal Conditioning & Quality (SQI):** Bandpass filtering, baseline wander attenuation, temporal synchronization, and morphological signal quality index computation.
3. **Multimodal Deep Learning:**
   - **ECG:** 1D-CNN + Bidirectional LSTM.
   - **PPG:** 1D-CNN arterial waveform encoder.
   - **SpO2:** 1D-CNN / GRU desaturation trend encoder.
   - **Fusion:** Attention-based cross-modal integration.
4. **Clinical Event Prediction & Decision Support:** Classification of target cardiovascular and respiratory events with calibrated confidence intervals. *(Note: Models provide decision-support indications, not standalone diagnostic conclusions.)*
5. **Explainable AI (XAI):** Integrated Gradients (Captum) for raw waveform sample attribution, SHAP for feature importance, and systematic modality ablation.
6. **Clinical NLP:** Deterministic, evidence-grounded clinical summaries translating biomarkers and attributions into human-interpretable clinical rationales without hallucination.
7. **Semantic Communication (ESHE & CAESP):** Compact semantic health event schemas prioritized by clinical severity, calibrated confidence, signal quality, and multimodal agreement.
8. **Transport & Waveform Retrieval:** Low-latency MQTT messaging with QoS tiering and bidirectional on-demand raw waveform retrieval.
9. **Clinician Dashboard:** Interactive Streamlit interface visualizing synchronized signals, XAI attributions, NLP summaries, priority queues, and network telemetry.

---

## 3. Directory Layout

```
├── config/                  # Configuration, logging, and global settings
├── data/
│   ├── raw/                 # Raw PhysioNet/WFDB datasets
│   ├── processed/           # Filtered, synchronized, normalized splits
│   └── benchmarks/          # Standardized validation episodes
├── src/
│   ├── acquisition/         # Data loading and streaming generators
│   ├── signal_processing/   # Digital filtering, synchronization, SQI
│   ├── models/              # Multimodal neural network architectures
│   ├── clinical_prediction/ # Event definitions, calibration, safety guards
│   ├── xai/                 # Integrated Gradients, SHAP, ablation
│   ├── clinical_nlp/        # Grounded biomarker and template generators
│   ├── semantic_comm/       # ESHE schema, CAESP algorithm, compression
│   ├── transport/           # MQTT clients and on-demand waveform service
│   └── database/            # SQLAlchemy models and persistence
├── dashboard/               # Streamlit clinician dashboard
├── tests/                   # Verification and test suites
├── notebooks/               # Research notebooks and exploratory analysis
└── logs/                    # Runtime and audit logs
```

---

## 4. Setup and Verification

### Virtual Environment Activation (Windows PowerShell)
```powershell
.\.venv\Scripts\Activate.ps1
```

### Dependency Installation
```powershell
# Core dependencies
pip install -r requirements.txt

# PyTorch with CUDA support (for NVIDIA RTX 3050)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### Environment Verification
```powershell
python tests/test_environment.py
```

### Deploy the Streamlit Dashboard
The original interactive dashboard can be deployed from GitHub using Streamlit
Community Cloud. Select `src/dashboard/app.py` as the app file. On first startup, the
app downloads and verifies the official BIDMC archive (about 208 MB), then makes the
authorized Train and Validation recordings available. Cold starts may take longer
while the archive is downloaded and extracted.

The GitHub repository does not include the dataset itself. The app reads the dataset
from its runtime storage and does not require the dataset to be committed to Git.

---

## 5. Dataset Governance & Licensing

### Dataset A: BIDMC PPG and Respiration Dataset (v1.0.0)
- **Role:** Model development, feature conditioning, baseline training, and internal cross-validation.
- **License:** Open Data Commons Attribution License v1.0 (ODC-By 1.0).
- **PhysioNet DOI:** https://doi.org/10.13026/C2208R
- **Primary Publication Citation:**
  > Pimentel, M. A. F., Johnson, A. E. W., Charlton, P. H., Birrenkott, D., Watkinson, P. J., Tarassenko, L., & Clifton, D. A. (2016). Toward a Robust Estimation of Respiratory Rate From Pulse Oximeters. *IEEE Transactions on Biomedical Engineering*, 64(8), 1914–1923. https://doi.org/10.1109/TBME.2016.2613124
- **Original Archive:** Preserved intact under `data/raw/bidmc/bidmc-ppg-and-respiration-dataset-1.0.0.zip`.

### Dataset B: CapnoBase IEEE TBME Respiratory Rate Benchmark
- **Role:** Independent, frozen external evaluation benchmark ONLY.
- **Official DOI:** https://doi.org/10.5683/SP2/NLB8IT
- **Repository:** Scholars Portal Dataverse / University of British Columbia / CapnoBase.
- **Critical Research Constraint:**
  * In strict compliance with CapnoBase benchmark guidelines, this dataset is **NEVER** used for training, hyperparameter tuning, model selection, or feature exploration.
  * All labels remain completely isolated and held-out until final external evaluation.
  * Reference modalities (Capnography/CO2 in CapnoBase vs. Impedance Pneumography in BIDMC) are analyzed and reported separately.

---

## 6. Safety & Clinical Disclaimer
This system is an engineering research prototype designed for decision support in remote patient monitoring research. Model predictions and generated semantic narratives represent statistical associations and pattern recognitions and do not constitute certified medical diagnoses.
