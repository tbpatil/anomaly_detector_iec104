"""
IEC 60870-5-104 Anomaly Detection - Data Pipeline
==================================================
Loads, inspects, cleans, and prepares the IEC-104 intrusion detection dataset
for anomaly detection. Produces:
  - X_train_normal : normal-only subset (for unsupervised training)
  - X_train, y_train : full training set (binary: 0=normal, 1=attack)
  - X_test, y_test   : full test set (binary: 0=normal, 1=attack)
  - scaler           : fitted StandardScaler (fit on normal training data only)

Dataset source: https://zenodo.org/records/7108614
Uses the IEC-104 custom parser features (120-second flow window).
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(
    BASE_DIR,
    "data", "raw", "Balanced_IEC104_Train_Test_CSV_Files",
    "iec104_train_test_csvs",
)
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Primary: IEC-104 custom parser (protocol-aware features: APDU, CoT, message types)
CUSTOM_TRAIN = os.path.join(DATA_DIR, "tests_custom_120", "iec104_custom_script_train_final.csv")
CUSTOM_TEST  = os.path.join(DATA_DIR, "tests_custom_120", "iec104_custom_script_test_final.csv")

# Secondary: CICFlowMeter (generic network flow features)
CIC_TRAIN = os.path.join(DATA_DIR, "tests_cic_120", "iec104_CICFLOWMETER_train_final.csv")
CIC_TEST  = os.path.join(DATA_DIR, "tests_cic_120", "iec104_CICFLOWMETER_test_final.csv")

LABEL_COL = "Label"
NORMAL_LABEL = "NORMAL"

# ---------------------------------------------------------------------------
# 2. Load raw data
# ---------------------------------------------------------------------------
print("=" * 70)
print("STEP 1: Loading raw data")
print("=" * 70)

custom_train = pd.read_csv(CUSTOM_TRAIN)
custom_test  = pd.read_csv(CUSTOM_TEST)
cic_train    = pd.read_csv(CIC_TRAIN)
cic_test     = pd.read_csv(CIC_TEST)

print(f"\nCustom IEC-104 parser : train {custom_train.shape}, test {custom_test.shape}")
print(f"CICFlowMeter          : train {cic_train.shape}, test {cic_test.shape}")

# ---------------------------------------------------------------------------
# 3. Inspect datasets
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 2: Dataset inspection")
print("=" * 70)

for name, df in [("Custom IEC-104 Parser", custom_train), ("CICFlowMeter", cic_train)]:
    print(f"\n--- {name} ({df.shape[1]} columns) ---")
    print(f"Columns: {list(df.columns)}")
    print(f"\nLabel distribution:\n{df[LABEL_COL].value_counts().to_string()}")
    print(f"\nMissing values: {df.isnull().sum().sum()}")
    print(f"Dtypes: {df.dtypes.value_counts().to_dict()}")

# ---------------------------------------------------------------------------
# 4. Clean data
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 3: Cleaning data")
print("=" * 70)

# --- CICFlowMeter: drop identifiers/timestamps ---
CIC_DROP_COLS = ["Flow ID", "Src IP", "Dst IP", "Src Port", "Dst Port", "Timestamp", "Protocol"]
cic_train = cic_train.drop(columns=CIC_DROP_COLS, errors="ignore")
cic_test  = cic_test.drop(columns=CIC_DROP_COLS, errors="ignore")
print(f"CICFlowMeter: dropped {CIC_DROP_COLS}")

# --- Custom IEC-104: all columns are numeric flow features, nothing to drop ---
print("Custom IEC-104: all features are numeric flow statistics (no IDs/timestamps)")

# --- Handle infinities and NaN across all dataframes ---
for name, df in [("custom_train", custom_train), ("custom_test", custom_test),
                 ("cic_train", cic_train), ("cic_test", cic_test)]:
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    inf_count = np.isinf(df[numeric_cols]).sum().sum()
    if inf_count > 0:
        print(f"  {name}: replaced {inf_count} inf values with NaN")
        df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    nan_count = df.isnull().sum().sum()
    if nan_count > 0:
        print(f"  {name}: filled {nan_count} NaN values with column median")
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

# --- Remove zero-variance features ---
def drop_zero_variance(train_df, test_df, label_col, name):
    feature_cols = [c for c in train_df.columns if c != label_col]
    numeric_features = train_df[feature_cols].select_dtypes(include=[np.number])
    zero_var_cols = numeric_features.columns[numeric_features.std() == 0].tolist()
    if zero_var_cols:
        print(f"  {name}: dropping {len(zero_var_cols)} zero-variance columns: {zero_var_cols}")
        train_df = train_df.drop(columns=zero_var_cols)
        test_df  = test_df.drop(columns=zero_var_cols)
    return train_df, test_df

custom_train, custom_test = drop_zero_variance(custom_train, custom_test, LABEL_COL, "Custom IEC-104")
cic_train, cic_test = drop_zero_variance(cic_train, cic_test, LABEL_COL, "CICFlowMeter")

# ---------------------------------------------------------------------------
# 5. Binary classification target
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 4: Creating binary target (normal=0, attack=1)")
print("=" * 70)

for name, df in [("custom_train", custom_train), ("custom_test", custom_test),
                 ("cic_train", cic_train), ("cic_test", cic_test)]:
    df["binary_label"] = (df[LABEL_COL] != NORMAL_LABEL).astype(int)
    df["attack_type"] = df[LABEL_COL]

print(f"Custom IEC-104 train: normal={( custom_train['binary_label']==0).sum()}, attack={(custom_train['binary_label']==1).sum()}")
print(f"Custom IEC-104 test:  normal={(custom_test['binary_label']==0).sum()}, attack={(custom_test['binary_label']==1).sum()}")
print(f"CICFlowMeter train:   normal={(cic_train['binary_label']==0).sum()}, attack={(cic_train['binary_label']==1).sum()}")
print(f"CICFlowMeter test:    normal={(cic_test['binary_label']==0).sum()}, attack={(cic_test['binary_label']==1).sum()}")

# ---------------------------------------------------------------------------
# 6. Prepare feature matrices
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 5: Preparing feature matrices")
print("=" * 70)

META_COLS = [LABEL_COL, "binary_label", "attack_type"]

def extract_features(train_df, test_df):
    feature_cols = [c for c in train_df.columns if c not in META_COLS]
    X_train = train_df[feature_cols].values.astype(np.float64)
    y_train = train_df["binary_label"].values
    y_train_mc = train_df["attack_type"].values
    X_test = test_df[feature_cols].values.astype(np.float64)
    y_test = test_df["binary_label"].values
    y_test_mc = test_df["attack_type"].values
    return X_train, y_train, y_train_mc, X_test, y_test, y_test_mc, feature_cols

# Primary dataset: Custom IEC-104 parser
X_train, y_train, y_train_mc, X_test, y_test, y_test_mc, feature_names = \
    extract_features(custom_train, custom_test)

# Secondary dataset: CICFlowMeter
X_train_cic, y_train_cic, _, X_test_cic, y_test_cic, _, feature_names_cic = \
    extract_features(cic_train, cic_test)

print(f"\n[Primary] Custom IEC-104 Parser:")
print(f"  Features: {len(feature_names)}")
print(f"  X_train: {X_train.shape}, X_test: {X_test.shape}")

print(f"\n[Secondary] CICFlowMeter:")
print(f"  Features: {len(feature_names_cic)}")
print(f"  X_train: {X_train_cic.shape}, X_test: {X_test_cic.shape}")

# ---------------------------------------------------------------------------
# 7. Normal-only subset for unsupervised training
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 6: Creating normal-only subset for unsupervised training")
print("=" * 70)

normal_mask = y_train == 0
X_train_normal = X_train[normal_mask]

normal_mask_cic = y_train_cic == 0
X_train_normal_cic = X_train_cic[normal_mask_cic]

print(f"Custom IEC-104 - normal training samples: {X_train_normal.shape[0]}")
print(f"CICFlowMeter   - normal training samples: {X_train_normal_cic.shape[0]}")

# ---------------------------------------------------------------------------
# 8. Normalize features (fit on normal data only to avoid attack leakage)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 7: Normalizing features (StandardScaler fit on normal data only)")
print("=" * 70)

def scale_dataset(X_normal, X_train_full, X_test_arr, name):
    scaler = StandardScaler()
    scaler.fit(X_normal)
    X_normal_s = scaler.transform(X_normal)
    X_train_s  = scaler.transform(X_train_full)
    X_test_s   = scaler.transform(X_test_arr)
    # Zero-variance features -> NaN after scaling -> replace with 0
    X_normal_s = np.nan_to_num(X_normal_s, nan=0.0, posinf=0.0, neginf=0.0)
    X_train_s  = np.nan_to_num(X_train_s, nan=0.0, posinf=0.0, neginf=0.0)
    X_test_s   = np.nan_to_num(X_test_s, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"  {name}: scaler fit on {X_normal.shape[0]} normal samples")
    return X_normal_s, X_train_s, X_test_s, scaler

X_train_normal_s, X_train_s, X_test_s, scaler = \
    scale_dataset(X_train_normal, X_train, X_test, "Custom IEC-104")

X_train_normal_cic_s, X_train_cic_s, X_test_cic_s, scaler_cic = \
    scale_dataset(X_train_normal_cic, X_train_cic, X_test_cic, "CICFlowMeter")

# ---------------------------------------------------------------------------
# 9. Save processed data
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 8: Saving processed data")
print("=" * 70)

# --- Primary dataset (Custom IEC-104) ---
primary_dir = os.path.join(OUTPUT_DIR, "custom_iec104")
os.makedirs(primary_dir, exist_ok=True)
np.save(os.path.join(primary_dir, "X_train_normal.npy"), X_train_normal_s)
np.save(os.path.join(primary_dir, "X_train.npy"), X_train_s)
np.save(os.path.join(primary_dir, "X_test.npy"), X_test_s)
np.save(os.path.join(primary_dir, "y_train.npy"), y_train)
np.save(os.path.join(primary_dir, "y_test.npy"), y_test)
np.save(os.path.join(primary_dir, "y_train_multiclass.npy"), y_train_mc)
np.save(os.path.join(primary_dir, "y_test_multiclass.npy"), y_test_mc)
np.save(os.path.join(primary_dir, "feature_names.npy"), np.array(feature_names))
joblib.dump(scaler, os.path.join(primary_dir, "scaler.joblib"))
print(f"  Custom IEC-104 -> {primary_dir}/")

# --- Secondary dataset (CICFlowMeter) ---
secondary_dir = os.path.join(OUTPUT_DIR, "cicflowmeter")
os.makedirs(secondary_dir, exist_ok=True)
np.save(os.path.join(secondary_dir, "X_train_normal.npy"), X_train_normal_cic_s)
np.save(os.path.join(secondary_dir, "X_train.npy"), X_train_cic_s)
np.save(os.path.join(secondary_dir, "X_test.npy"), X_test_cic_s)
np.save(os.path.join(secondary_dir, "y_train.npy"), y_train_cic)
np.save(os.path.join(secondary_dir, "y_test.npy"), y_test_cic)
np.save(os.path.join(secondary_dir, "feature_names.npy"), np.array(feature_names_cic))
joblib.dump(scaler_cic, os.path.join(secondary_dir, "scaler.joblib"))
print(f"  CICFlowMeter   -> {secondary_dir}/")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("PIPELINE COMPLETE - Summary")
print("=" * 70)
print(f"""
Dataset: IEC 60870-5-104 Intrusion Detection (Zenodo #7108614)

[Primary] Custom IEC-104 Parser - {len(feature_names)} features
  Protocol-level: APDU lengths, IEC-104 message types (I/S/U), Cause of Transmission,
                  packet rates, inter-arrival times, TCP flags, subflow stats
  Train (normal only): {X_train_normal_s.shape[0]:>5} samples  <- for unsupervised models
  Train (full):        {X_train_s.shape[0]:>5} samples  (normal: {(y_train==0).sum()}, attack: {(y_train==1).sum()})
  Test:                {X_test_s.shape[0]:>5} samples  (normal: {(y_test==0).sum()}, attack: {(y_test==1).sum()})

[Secondary] CICFlowMeter - {len(feature_names_cic)} features
  Network-level: packet sizes, flow bytes/s, IAT stats, TCP flags, header lengths
  Train (normal only): {X_train_normal_cic_s.shape[0]:>5} samples
  Train (full):        {X_train_cic_s.shape[0]:>5} samples
  Test:                {X_test_cic_s.shape[0]:>5} samples

Attack types (11):
  DoS:       m_sp_na_1_DoS, c_ci_na_1_DoS, c_se_na_1_DoS, c_sc_na_1_DoS, c_rd_na_1_DoS, c_rp_na_1_DoS
  Injection: c_ci_na_1, c_se_na_1, c_sc_na_1, c_rd_na_1, c_rp_na_1

Scaling: StandardScaler fit on normal training data only (no attack leakage)

Files saved per dataset:
  X_train_normal.npy  - scaled normal-only features (unsupervised training)
  X_train.npy         - scaled full training features
  X_test.npy          - scaled test features
  y_train.npy         - binary labels (0=normal, 1=attack)
  y_test.npy          - binary labels (test)
  y_train_multiclass.npy / y_test_multiclass.npy - original attack types (custom only)
  feature_names.npy   - column names
  scaler.joblib       - fitted StandardScaler
""")
