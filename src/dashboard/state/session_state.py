"""
Streamlit Session State Management.
Ensures verified singleton initialization of TelemetryRunner and manages
receiver-confirmed event storage without duplicates.
"""

import importlib
import src.transport.mqtt_config as mqtt_config_mod
importlib.reload(mqtt_config_mod)
import src.transport.mqtt_subscriber as mqtt_sub_mod
importlib.reload(mqtt_sub_mod)
import src.transport.mqtt_publisher as mqtt_pub_mod
importlib.reload(mqtt_pub_mod)
import src.integration.telemetry_runner as telemetry_runner_mod
importlib.reload(telemetry_runner_mod)

from pathlib import Path
from typing import Optional, List
import streamlit as st

from src.acquisition.deployment_setup import ensure_bidmc_dataset_available
from src.integration.telemetry_runner import TelemetryRunner, TelemetryRunResult


@st.cache_resource(show_spinner="Preparing the public BIDMC dataset (first launch may download about 208 MB)...")
def _ensure_bidmc_dataset() -> Path:
    return ensure_bidmc_dataset_available()


def init_session_state(checkpoint_path=None) -> TelemetryRunner:
    """Initializes Streamlit session state variables and returns TelemetryRunner singleton."""
    if "runner" in st.session_state and not getattr(st.session_state.runner, "_v2_ack_initialized", False):
        del st.session_state["runner"]

    if "runner" not in st.session_state:
        _ensure_bidmc_dataset()
        st.session_state.runner = TelemetryRunner(
            checkpoint_path=checkpoint_path,
            use_mock_broker=True,
            outbox_db_path=":memory:",
            receiver_db_path=":memory:",
            serialization_format="compact_json"
        )
        st.session_state.runner._v2_ack_initialized = True

    if "current_result" not in st.session_state:
        # Default initialization: automatically run bidmc02 window 0 on startup
        try:
            st.session_state.current_result = st.session_state.runner.run_telemetry_window(
                rec_id="bidmc02",
                window_index=0
            )
        except Exception:
            st.session_state.current_result = None

    if "event_history" not in st.session_state:
        st.session_state.event_history = []
        if st.session_state.current_result is not None:
            st.session_state.event_history.append(st.session_state.current_result)

    if "multi_window_results" not in st.session_state:
        st.session_state.multi_window_results = []

    if "selected_record" not in st.session_state:
        st.session_state.selected_record = "bidmc02"

    if "selected_window" not in st.session_state:
        st.session_state.selected_window = 0

    return st.session_state.runner


def add_confirmed_result(result: TelemetryRunResult) -> None:
    """Adds a newly confirmed result to session history, preventing duplicate entries."""
    if "event_history" not in st.session_state:
        st.session_state.event_history = []

    # Deduplicate by event_id
    existing_eids = {r.eshe_event.event_id for r in st.session_state.event_history}
    if result.eshe_event.event_id not in existing_eids:
        st.session_state.event_history.append(result)

    st.session_state.current_result = result
