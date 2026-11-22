"""
Centralized Configuration Module for Explainable Semantic Communication Framework.
Supports configurable data paths, model paths, signal acquisition frequencies,
MQTT messaging, database connections, and dashboard parameters.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Ensure Matplotlib config directory is set within workspace
_MPL_DIR = Path(__file__).resolve().parent.parent / "logs" / ".matplotlib"
_MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_DIR))


class AppSettings(BaseSettings):
    """Global Application & Research Pipeline Settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )

    # -------------------------------------------------------------------------
    # Base Directories
    # -------------------------------------------------------------------------
    PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = PROJECT_ROOT / "data"
    RAW_DATA_DIR: Path = DATA_DIR / "raw"
    PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
    BENCHMARK_DATA_DIR: Path = DATA_DIR / "benchmarks"
    LOGS_DIR: Path = PROJECT_ROOT / "logs"
    MODEL_DIR: Path = PROJECT_ROOT / "models" / "weights"

    # -------------------------------------------------------------------------
    # Physiological Signal Acquisition & Processing
    # -------------------------------------------------------------------------
    # Target uniform resampling frequency for cross-modal synchronization (Hz)
    TARGET_FS: float = 125.0

    # Native expected sampling rates (Hz)
    ECG_NATIVE_FS: float = 250.0
    PPG_NATIVE_FS: float = 125.0
    SPO2_NATIVE_FS: float = 1.0

    # Filtering parameters
    ECG_BANDPASS_LOW: float = 0.5   # Hz
    ECG_BANDPASS_HIGH: float = 40.0 # Hz
    PPG_BANDPASS_LOW: float = 0.5   # Hz
    PPG_BANDPASS_HIGH: float = 8.0  # Hz
    POWERLINE_NOTCH_FREQ: float = 50.0 # Hz

    # Segmentation
    WINDOW_DURATION_SEC: float = 10.0   # 10-second synchronized analysis windows
    WINDOW_OVERLAP_RATIO: float = 0.5   # 50% sliding window overlap

    # Quality Assessment (SQI) Thresholds
    ECG_SQI_MIN_THRESHOLD: float = 0.65
    PPG_SQI_MIN_THRESHOLD: float = 0.60

    # -------------------------------------------------------------------------
    # Multimodal Deep Learning & XAI
    # -------------------------------------------------------------------------
    DEVICE: str = "cuda"  # "cuda" or "cpu"
    BATCH_SIZE: int = 32
    LEARNING_RATE: float = 1e-4
    NUM_CLASSES: int = 4  # Normal, Tachycardia, Bradycardia, Arrhythmia/Hypoxemia

    # Confidence Calibration
    TEMPERATURE_SCALING: float = 1.0
    CONFIDENCE_THRESHOLD_ALERT: float = 0.75

    # -------------------------------------------------------------------------
    # Semantic Communication (ESHE & CAESP)
    # -------------------------------------------------------------------------
    # CAESP weights: alpha (Severity), beta (Confidence), gamma (SQI),
    # delta (Multimodal Agreement), epsilon (Baseline Deviation), zeta (Uncertainty)
    CAESP_W_SEVERITY: float = 0.30
    CAESP_W_CONFIDENCE: float = 0.20
    CAESP_W_SQI: float = 0.15
    CAESP_W_AGREEMENT: float = 0.15
    CAESP_W_BASELINE_DEV: float = 0.10
    CAESP_W_UNCERTAINTY: float = 0.10

    # Priority thresholds
    PRIORITY_CRITICAL_THRESHOLD: float = 0.75
    PRIORITY_ELEVATED_THRESHOLD: float = 0.50

    # -------------------------------------------------------------------------
    # Transport (MQTT / Mosquitto)
    # -------------------------------------------------------------------------
    MQTT_BROKER_HOST: str = "localhost"
    MQTT_BROKER_PORT: int = 1883
    MQTT_KEEPALIVE: int = 60
    MQTT_CLIENT_ID: str = "rpm_edge_monitor_01"

    # MQTT Topics
    TOPIC_ESHE_CRITICAL: str = "rpm/patient/{patient_id}/eshe/critical"
    TOPIC_ESHE_ROUTINE: str = "rpm/patient/{patient_id}/eshe/routine"
    TOPIC_WAVEFORM_REQUEST: str = "rpm/patient/{patient_id}/waveform/request"
    TOPIC_WAVEFORM_DATA: str = "rpm/patient/{patient_id}/waveform/data"

    # -------------------------------------------------------------------------
    # Database Configuration (PostgreSQL with SQLite fallback)
    # -------------------------------------------------------------------------
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = "postgres"
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "rpm_semantic_db"
    USE_SQLITE_FALLBACK: bool = True
    SQLITE_PATH: Path = PROJECT_ROOT / "data" / "rpm_local.db"

    @property
    def database_url(self) -> str:
        if self.USE_SQLITE_FALLBACK:
            return f"sqlite:///{self.SQLITE_PATH}"
        return f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"

    # -------------------------------------------------------------------------
    # Dashboard & API
    # -------------------------------------------------------------------------
    API_HOST: str = "127.0.0.1"
    API_PORT: int = 8000
    DASHBOARD_PORT: int = 8501
    DASHBOARD_TITLE: str = "Clinical Semantic RPM Dashboard"


# Global settings singleton
settings = AppSettings()
