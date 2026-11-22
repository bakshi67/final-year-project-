# Data Split Manifest & Leakage-Prevention Strategy

## 1. Overview & Critical Research Requirement

To prevent optimistic bias and synthetic overestimation of model generalizability, machine learning models in healthcare must be evaluated on **unseen patients**, not merely unseen time segments from the same patient. 

This document defines the formal patient-grouped partition manifest for the PhysioNet BIDMC PPG and Respiration Dataset and codifies the absolute isolation of the CapnoBase external benchmark.

---

## 2. Patient Identity Audit & Metadata Verification

A naive assumption in prior literature has treated each of the 53 BIDMC recordings as an independent subject. 

During our verified metadata audit of all 53 numeric headers (`bidmcXXn.hea`), we extracted the authentic underlying MIMIC-II subject identifiers (`sXXXXX`):

- **Total BIDMC Recordings:** 53 recordings (`bidmc01` to `bidmc53`).
- **Total Unique Patients:** **46 unique subjects**.
- **Multi-Recording Patients Identified (10 recordings across 3 unique patients):**
  - **Subject `s03386`:** 4 recordings $\to$ `['bidmc06', 'bidmc07', 'bidmc08', 'bidmc09']`
  - **Subject `s11342`:** 4 recordings $\to$ `['bidmc20', 'bidmc21', 'bidmc22', 'bidmc23']`
  - **Subject `s25323`:** 2 recordings $\to$ `['bidmc38', 'bidmc39']`
- **Single-Recording Patients Identified (43 recordings across 43 unique patients):**
  - 43 patients with exactly 1 recording each.
- **Arithmetic Verification:**
  - Unique Patients: $43 \text{ (single)} + 3 \text{ (multi)} = \mathbf{46 \text{ unique patients}}$
  - Total Recordings: $43 \times 1 + (4 + 4 + 2) = 43 + 10 = \mathbf{53 \text{ recordings}}$

### Leakage Risk of Naive Splitting:
If recordings were split uniformly at random (e.g., 70/15/15 recording split), recordings from subject `s03386`, `s11342`, or `s25323` would span across both the training set and validation/test sets, resulting in severe data leakage through shared patient-specific cardiovascular morphology (e.g., identical cardiac conduction anomalies, baseline pulse transit time, vascular stiffness).

---

## 3. Patient-Grouped Partitioning Strategy

We enforce strict **Patient-Level Grouping**:
1. All recordings belonging to the 3 multi-recording patients (`s03386`, `s11342`, `s25323` = 10 recordings total) are allocated to the **Training set** to capture intra-subject hemodynamic variations while ensuring validation and test sets contain strictly independent single-recording subjects.
2. The remaining 43 single-recording patients are sorted alphabetically by subject ID and permuted using a fixed random seed (`seed = 42`):
   - **Training:** 27 single-recording patients + 3 multi-recording patients = **30 unique patients** $\to$ **37 recordings** (69.81% of recordings).
   - **Validation:** 8 single-recording patients = **8 unique patients** $\to$ **8 recordings** (15.09% of recordings).
   - **Internal Test:** 8 single-recording patients = **8 unique patients** $\to$ **8 recordings** (15.09% of recordings).

### Verified Partition Table:
| Partition | Number of Recordings | Percentage of Recordings | Number of Unique Patients | Percentage of Patients | Multi-Recording Patients Included |
|---|:---:|:---:|:---:|:---:|---|
| **Train** | **37** | **69.81%** | **30** | **65.22%** | `s03386` (4 recs), `s11342` (4 recs), `s25323` (2 recs) |
| **Validation** | **8** | **15.09%** | **8** | **17.39%** | None (strictly disjoint single-recording subjects) |
| **Internal Test** | **8** | **15.09%** | **8** | **17.39%** | None (strictly disjoint single-recording subjects) |
| **Total BIDMC** | **53** | **100.0%** | **46** | **100.0%** | Disjoint sets: $\text{Train} \cap \text{Val} \cap \text{Test} = \emptyset$ |

---

## 4. Manifest Record Allocation

The verified split configuration is serialized to [data/processed/bidmc_split_manifest.json](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/data/processed/bidmc_split_manifest.json):

### A. Training Set (37 Recordings from 30 Patients):
- **Recordings (37):**
  `bidmc01`, `bidmc04`, `bidmc05`, `bidmc06`, `bidmc07`, `bidmc08`, `bidmc09`, `bidmc10`, `bidmc11`, `bidmc13`, `bidmc14`, `bidmc16`, `bidmc17`, `bidmc18`, `bidmc20`, `bidmc21`, `bidmc22`, `bidmc23`, `bidmc24`, `bidmc25`, `bidmc26`, `bidmc28`, `bidmc33`, `bidmc34`, `bidmc35`, `bidmc36`, `bidmc38`, `bidmc39`, `bidmc40`, `bidmc41`, `bidmc42`, `bidmc45`, `bidmc47`, `bidmc48`, `bidmc50`, `bidmc51`, `bidmc52`
- **Patient IDs (30):**
  `s01182`, `s01840`, `s01995`, `s03386` (multi), `s03516`, `s04641`, `s07432`, `s07784`, `s08915`, `s08936`, `s09483`, `s11342` (multi), `s12531`, `s12589`, `s13314`, `s15646`, `s19981`, `s20471`, `s20486`, `s22348`, `s25323` (multi), `s26845`, `s26868`, `s29093`, `s29622`, `s30026`, `s30243`, `s31141`, `s31400`, `s32195`

### B. Validation Set (8 Recordings from 8 Patients):
- **Recordings (8):**
  `bidmc02`, `bidmc03`, `bidmc30`, `bidmc32`, `bidmc43`, `bidmc44`, `bidmc46`, `bidmc53`
- **Patient IDs (8):**
  `s01241`, `s01795`, `s17497`, `s17756`, `s29125`, `s29503`, `s29866`, `s32628`

### C. Internal Test Set (8 Recordings from 8 Patients):
- **Recordings (8):**
  `bidmc12`, `bidmc15`, `bidmc19`, `bidmc27`, `bidmc29`, `bidmc31`, `bidmc37`, `bidmc49`
- **Patient IDs (8):**
  `s06914`, `s08452`, `s09968` (`bidmc19`), `s13927`, `s17236`, `s17735`, `s24455`, `s31106`

---

## 5. CapnoBase External Benchmark Isolation

The CapnoBase IEEE TBME Respiratory Rate Benchmark (42 recordings) is strictly classified as:
- **Role:** `FROZEN_EXTERNAL_BENCHMARK_DO_NOT_TRAIN`
- **Training Inclusion:** 0 recordings (0%)
- **Validation / Tuning Inclusion:** 0 recordings (0%)
- **Hyperparameter Selection:** Never exposed
- **Purpose:** Post-training zero-shot cross-dataset evaluation of the final trained model.
