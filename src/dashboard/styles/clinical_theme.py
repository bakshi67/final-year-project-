"""
Clinical UI Theme and CSS Design Tokens.
Adheres strictly to the human-crafted, editorial healthcare design direction:
- Fullscreen edge-to-edge layout with zero right-side dead zones or black bars.
- High-contrast Light Mode: Deep black typography (#000000), crisp borders, zero low-contrast text.
- High-contrast Dark Mode: Rich slate surfaces (#0B0F19, #1E293B), bright legible descriptions (#E2E8F0, #CBD5E1),
  vivid metric colors (#4ADE80, #38BDF8, #F87171), and zero dark-on-dark text.
- Fully switchable Light Mode & Dark Mode.
"""

def get_clinical_css(is_dark: bool = False) -> str:
    """Generates dynamic CSS for fullscreen layout in either Light Mode or Dark Mode."""
    if is_dark:
        return """
<style>
/* 1. Fullscreen Edge-to-Edge Canvas in Dark Mode (Eliminates Right-Side Black Bar) */
html, body, #root, .stApp, [data-testid="stAppViewContainer"], .main {
    background-color: #0B0F19 !important;
    width: 100% !important;
    max-width: 100% !important;
    min-height: 100vh !important;
    margin: 0 !important;
    padding: 0 !important;
    color: #F8FAFC !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif !important;
}

[data-testid="stHeader"] {
    background-color: transparent !important;
    height: 0 !important;
    min-height: 0 !important;
    display: none !important;
}

.block-container {
    max-width: 100% !important;
    width: 100% !important;
    padding-top: 1.0rem !important;
    padding-bottom: 2.0rem !important;
    padding-left: 2.0rem !important;
    padding-right: 2.0rem !important;
}

/* 2. All Headings & Labels in Dark Mode */
h1, h2, h3, h4, h5, h6, strong, b {
    color: #FFFFFF !important;
    font-weight: 800 !important;
}

/* All Descriptions, Captions, Paragraphs & Explanations in Dark Mode are Bright and Fully Legible */
p, span, label, div, [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p, .stCaption, small {
    color: #E2E8F0 !important;
}

/* 3. Header Banner */
.clinical-header {
    background-color: #1E293B !important;
    border: 1px solid #334155 !important;
    border-radius: 6px;
    padding: 0.85rem 1.25rem;
    margin-bottom: 1rem;
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.25);
    width: 100% !important;
}
.clinical-header h1 {
    font-size: 1.35rem;
    font-weight: 800;
    color: #FFFFFF !important;
    margin: 0;
    letter-spacing: -0.02em;
}
.clinical-header p {
    font-size: 0.825rem;
    color: #CBD5E1 !important;
    margin: 0.2rem 0 0 0;
}

/* 4. Single-Line Aligned Controls Row */
.control-row [data-testid="stHorizontalBlock"],
div[data-testid="stHorizontalBlock"]:has([data-testid="stBaseButton-primary"]) {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: flex-end !important;
    gap: 0.5rem !important;
    width: 100% !important;
}
.control-row [data-testid="stColumn"],
div[data-testid="stHorizontalBlock"]:has([data-testid="stBaseButton-primary"]) > [data-testid="stColumn"] {
    min-width: 0 !important;
    flex: 1 1 auto !important;
}

/* Widget Headings in Dark Mode */
div[data-testid="stWidgetLabel"] p, label, .stSelectbox label, .stNumberInput label {
    font-size: 0.85rem !important;
    font-weight: 800 !important;
    color: #FFFFFF !important;
    letter-spacing: 0.02em !important;
}

div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
    background-color: #1E293B !important;
    border: 1.5px solid #475569 !important;
    color: #FFFFFF !important;
}
div[data-baseweb="select"] input, div[data-baseweb="input"] input {
    color: #FFFFFF !important;
}

div[data-testid="stSegmentedControl"] {
    background-color: #1E293B !important;
    border: 1.5px solid #475569 !important;
    border-radius: 4px !important;
}

/* Button Overrides - Dark Mode */
div[data-testid="stToolbar"] {
    display: none;
}
.stButton {
    margin-top: 0 !important;
}
button[data-testid="stBaseButton-primary"], .stButton > button[kind="primary"] {
    background-color: #DC2626 !important;
    color: #FFFFFF !important;
    border: 1px solid #EF4444 !important;
    border-radius: 4px !important;
    font-weight: 800 !important;
    font-size: 0.825rem !important;
    padding: 0.5rem 0.75rem !important;
    white-space: nowrap !important;
}
button[data-testid="stBaseButton-primary"]:hover, .stButton > button[kind="primary"]:hover {
    background-color: #B91C1C !important;
    border-color: #F87171 !important;
}
button[data-testid="stBaseButton-secondary"], .stButton > button[kind="secondary"] {
    background-color: #1E293B !important;
    color: #FFFFFF !important;
    border: 2px solid #64748B !important;
    border-radius: 4px !important;
    font-weight: 800 !important;
    font-size: 0.825rem !important;
    padding: 0.5rem 0.75rem !important;
    white-space: nowrap !important;
}
button[data-testid="stBaseButton-secondary"]:hover, .stButton > button[kind="secondary"]:hover {
    background-color: #334155 !important;
    border-color: #CBD5E1 !important;
    color: #FFFFFF !important;
}

/* 5. Clinical Card */
.clinical-card {
    background-color: #1E293B !important;
    border: 1px solid #334155 !important;
    border-radius: 6px;
    padding: 1.1rem 1.25rem;
    margin-bottom: 0.85rem;
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.2);
}
.clinical-card-header {
    font-size: 0.8rem;
    font-weight: 800 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #FFFFFF !important;
    margin-bottom: 0.65rem;
    border-bottom: 1px solid #334155 !important;
    padding-bottom: 0.45rem;
}

/* 6. Wells & Metric Containers */
.clinical-well {
    background-color: #0F172A !important;
    border: 1px solid #334155 !important;
    border-radius: 5px;
    padding: 0.85rem;
}
.clinical-metric-lbl {
    font-size: 0.75rem;
    font-weight: 800 !important;
    color: #CBD5E1 !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.25rem;
}
.clinical-metric-val {
    font-family: "SF Mono", "Fira Code", Consolas, monospace !important;
    font-size: 1.65rem;
    font-weight: 800 !important;
    color: #FFFFFF !important;
    margin: 0.2rem 0;
}
.clinical-metric-sub {
    font-size: 0.775rem !important;
    color: #CBD5E1 !important;
    line-height: 1.4;
}

/* Vibrant Metric Colors in Dark Mode */
.metric-val-green {
    color: #4ADE80 !important;
}
.metric-val-blue {
    color: #38BDF8 !important;
}
.metric-val-white {
    color: #FFFFFF !important;
}

/* Big Vital Metric */
.vital-metric-value {
    font-family: "SF Mono", "Fira Code", Consolas, monospace !important;
    font-size: 3.0rem;
    font-weight: 800 !important;
    color: #FFFFFF !important;
    line-height: 1;
    letter-spacing: -0.03em;
    font-variant-numeric: tabular-nums;
}
.vital-metric-unit {
    font-size: 1.15rem;
    font-weight: 800;
    color: #CBD5E1 !important;
    margin-left: 0.35rem;
}
.vital-metric-subtext {
    font-size: 0.825rem !important;
    color: #CBD5E1 !important;
    margin-top: 0.5rem;
}

/* 7. Clinical NLP Narrative Box */
.clinical-narrative-box {
    font-size: 0.95rem !important;
    line-height: 1.65 !important;
    color: #FFFFFF !important;
    margin-bottom: 0.85rem;
    padding: 0.85rem 1rem;
    background-color: #0F172A !important;
    border: 1px solid #334155 !important;
    border-left: 4px solid #38BDF8 !important;
    border-radius: 4px;
}

/* 7b. In-Memory Simulation Notice & Streamlit Alerts (Dark Mode) */
.clinical-notice-box {
    display: flex !important;
    flex-direction: row !important;
    align-items: flex-start !important;
    gap: 0.75rem !important;
    background-color: #0F172A !important;
    border: 1px solid #1E3A8A !important;
    border-left: 4px solid #38BDF8 !important;
    border-radius: 6px !important;
    padding: 0.85rem 1.15rem !important;
    margin-bottom: 1rem !important;
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.25) !important;
}
.clinical-notice-icon {
    font-size: 1.15rem !important;
    line-height: 1.4 !important;
    flex-shrink: 0 !important;
}
.clinical-notice-body {
    font-size: 0.825rem !important;
    line-height: 1.55 !important;
    color: #E2E8F0 !important;
}
.clinical-notice-body strong {
    color: #FFFFFF !important;
    font-weight: 800 !important;
}
.clinical-notice-body code {
    background-color: #1E293B !important;
    color: #38BDF8 !important;
    padding: 0.15rem 0.4rem !important;
    border: 1px solid #334155 !important;
    border-radius: 3px !important;
    font-size: 0.8rem !important;
    font-weight: 700 !important;
}

div[data-testid="stAlert"], .stAlert, div[data-testid="stNotification"] {
    background-color: #0F172A !important;
    border: 1px solid #1E3A8A !important;
    border-left: 4px solid #38BDF8 !important;
    border-radius: 6px !important;
    color: #F8FAFC !important;
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.25) !important;
}
div[data-testid="stAlert"] p, .stAlert p,
div[data-testid="stAlert"] span, .stAlert span,
div[data-testid="stAlert"] div, .stAlert div {
    color: #E2E8F0 !important;
}
div[data-testid="stAlert"] strong, .stAlert strong {
    color: #FFFFFF !important;
    font-weight: 800 !important;
}
div[data-testid="stAlert"] code, .stAlert code {
    background-color: #1E293B !important;
    color: #38BDF8 !important;
    font-weight: 700 !important;
    border: 1px solid #334155 !important;
    border-radius: 3px !important;
    padding: 0.15rem 0.35rem !important;
}

/* 8. Priority Banners */
.badge-alert-box {
    background-color: #450A0A !important;
    border: 1px solid #7F1D1D !important;
    border-radius: 4px;
    padding: 0.5rem 0.75rem;
    color: #FCA5A5 !important;
}
.badge-alert-title {
    font-size: 0.75rem;
    font-weight: 800 !important;
    color: #F87171 !important;
    text-transform: uppercase;
}
.badge-nominal-box {
    background-color: #052E16 !important;
    border: 1px solid #166534 !important;
    border-radius: 4px;
    padding: 0.5rem 0.75rem;
    color: #86EFAC !important;
}
.badge-nominal-title {
    font-size: 0.75rem;
    font-weight: 800 !important;
    color: #4ADE80 !important;
    text-transform: uppercase;
}

/* 9. Operational Status Lifecycle Strip */
.telemetry-status-strip {
    background-color: #1E293B !important;
    border: 1px solid #334155 !important;
    border-radius: 6px;
    padding: 0.75rem 1.25rem;
    margin-bottom: 1rem;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    font-size: 0.8rem;
    width: 100% !important;
}
.telemetry-status-item {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
}
.telemetry-status-label {
    font-size: 0.75rem;
    font-weight: 800 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #FFFFFF !important;
}

/* Badges - Dark Mode */
.badge-optimal {
    display: inline-block;
    background-color: #052E16 !important;
    color: #4ADE80 !important;
    border: 1px solid #166534 !important;
    border-radius: 3px;
    padding: 0.18rem 0.6rem;
    font-size: 0.75rem;
    font-weight: 800;
}
.badge-warning {
    display: inline-block;
    background-color: #451A03 !important;
    color: #FBBF24 !important;
    border: 1px solid #78350F !important;
    border-radius: 3px;
    padding: 0.18rem 0.6rem;
    font-size: 0.75rem;
    font-weight: 800;
}
.badge-urgent {
    display: inline-block;
    background-color: #450A0A !important;
    color: #F87171 !important;
    border: 1px solid #7F1D1D !important;
    border-radius: 3px;
    padding: 0.18rem 0.6rem;
    font-size: 0.75rem;
    font-weight: 800;
}
.badge-neutral {
    display: inline-block;
    background-color: #0F172A !important;
    color: #CBD5E1 !important;
    border: 1px solid #334155 !important;
    border-radius: 3px;
    padding: 0.18rem 0.6rem;
    font-size: 0.75rem;
    font-weight: 800;
}
.badge-network {
    display: inline-block;
    background-color: #082F49 !important;
    color: #38BDF8 !important;
    border: 1px solid #075985 !important;
    border-radius: 3px;
    padding: 0.18rem 0.6rem;
    font-size: 0.75rem;
    font-weight: 800;
}

/* 10. Expanders in Dark Mode */
[data-testid="stExpander"] {
    background-color: #1E293B !important;
    border: 1px solid #334155 !important;
    border-radius: 4px !important;
    margin-top: 0.65rem !important;
}
[data-testid="stExpander"] details {
    background-color: #1E293B !important;
}
[data-testid="stExpander"] summary {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}
[data-testid="stExpander"] [data-testid="stExpanderDetails"] p,
[data-testid="stExpander"] [data-testid="stExpanderDetails"] span,
[data-testid="stExpander"] [data-testid="stExpanderDetails"] li {
    color: #E2E8F0 !important;
    font-size: 0.85rem !important;
}
[data-testid="stExpander"] code {
    color: #38BDF8 !important;
    background-color: #0F172A !important;
    border: 1px solid #334155 !important;
    padding: 0.15rem 0.4rem !important;
}

/* 11. Table styling - Dark Mode */
.clinical-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.825rem;
    background-color: #1E293B !important;
}
.clinical-table th {
    text-align: left;
    padding: 0.65rem 0.85rem;
    background-color: #0F172A !important;
    color: #FFFFFF !important;
    font-weight: 800 !important;
    font-size: 0.775rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    border-bottom: 2px solid #334155 !important;
}
.clinical-table td {
    padding: 0.65rem 0.85rem;
    border-bottom: 1px solid #334155 !important;
    color: #F8FAFC !important;
    font-variant-numeric: tabular-nums;
}
</style>
"""
    else:
        return """
<style>
/* 1. Fullscreen Edge-to-Edge Canvas in Light Mode (Eliminates Right-Side Black Bar) */
html, body, #root, .stApp, [data-testid="stAppViewContainer"], .main {
    background-color: #F8F9FA !important;
    width: 100% !important;
    max-width: 100% !important;
    min-height: 100vh !important;
    margin: 0 !important;
    padding: 0 !important;
    color: #000000 !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif !important;
}

[data-testid="stHeader"] {
    background-color: transparent !important;
    height: 0 !important;
    min-height: 0 !important;
    display: none !important;
}

.block-container {
    max-width: 100% !important;
    width: 100% !important;
    padding-top: 1.0rem !important;
    padding-bottom: 2.0rem !important;
    padding-left: 2.0rem !important;
    padding-right: 2.0rem !important;
}

/* 2. All Headings & Descriptions in Deep Black (#000000) */
h1, h2, h3, h4, h5, h6, strong, b {
    color: #000000 !important;
    font-weight: 800 !important;
}

p, span, label, div, [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p, .stCaption, small {
    color: #000000 !important;
}

/* 3. Header Banner */
.clinical-header {
    background-color: #FFFFFF !important;
    border: 1.5px solid #CBD5E1 !important;
    border-radius: 6px;
    padding: 0.85rem 1.25rem;
    margin-bottom: 1rem;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
    width: 100% !important;
}
.clinical-header h1 {
    font-size: 1.35rem;
    font-weight: 800;
    color: #000000 !important;
    margin: 0;
    letter-spacing: -0.02em;
}
.clinical-header p {
    font-size: 0.825rem;
    color: #1E293B !important;
    font-weight: 600;
    margin: 0.2rem 0 0 0;
}

/* 4. Single-Line Aligned Controls Row */
.control-row [data-testid="stHorizontalBlock"],
div[data-testid="stHorizontalBlock"]:has([data-testid="stBaseButton-primary"]) {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: flex-end !important;
    gap: 0.5rem !important;
    width: 100% !important;
}
.control-row [data-testid="stColumn"],
div[data-testid="stHorizontalBlock"]:has([data-testid="stBaseButton-primary"]) > [data-testid="stColumn"] {
    min-width: 0 !important;
    flex: 1 1 auto !important;
}

/* Widget Headings in Deep Black (#000000) */
div[data-testid="stWidgetLabel"] p, label, .stSelectbox label, .stNumberInput label {
    font-size: 0.85rem !important;
    font-weight: 800 !important;
    color: #000000 !important;
    letter-spacing: 0.02em !important;
}

div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
    background-color: #FFFFFF !important;
    border: 1.5px solid #000000 !important;
    border-radius: 4px !important;
    color: #000000 !important;
}
div[data-baseweb="select"] input, div[data-baseweb="input"] input {
    color: #000000 !important;
    font-weight: 700 !important;
}

div[data-testid="stSegmentedControl"] {
    border: 1.5px solid #000000 !important;
    border-radius: 4px !important;
}

/* Button Overrides - Light Mode */
div[data-testid="stToolbar"] {
    display: none;
}
.stButton {
    margin-top: 0 !important;
}
button[data-testid="stBaseButton-primary"], .stButton > button[kind="primary"] {
    background-color: #DC2626 !important;
    color: #FFFFFF !important;
    border: 1px solid #B91C1C !important;
    border-radius: 4px !important;
    font-weight: 800 !important;
    font-size: 0.825rem !important;
    padding: 0.5rem 0.75rem !important;
    white-space: nowrap !important;
    box-shadow: 0 1px 2px rgba(220, 38, 38, 0.2) !important;
}
button[data-testid="stBaseButton-primary"]:hover, .stButton > button[kind="primary"]:hover {
    background-color: #B91C1C !important;
    border-color: #991B1B !important;
}
button[data-testid="stBaseButton-secondary"], .stButton > button[kind="secondary"] {
    background-color: #FFFFFF !important;
    color: #000000 !important;
    border: 2px solid #000000 !important;
    border-radius: 4px !important;
    font-weight: 800 !important;
    font-size: 0.825rem !important;
    padding: 0.5rem 0.75rem !important;
    white-space: nowrap !important;
}
button[data-testid="stBaseButton-secondary"]:hover, .stButton > button[kind="secondary"]:hover {
    background-color: #F1F5F9 !important;
    border-color: #000000 !important;
    color: #000000 !important;
}

/* 5. Clinical Card */
.clinical-card {
    background-color: #FFFFFF !important;
    border: 1.5px solid #CBD5E1 !important;
    border-radius: 6px;
    padding: 1.1rem 1.25rem;
    margin-bottom: 0.85rem;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
}
.clinical-card-header {
    font-size: 0.8rem;
    font-weight: 800 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #000000 !important;
    margin-bottom: 0.65rem;
    border-bottom: 1.5px solid #E2E8F0 !important;
    padding-bottom: 0.45rem;
}

/* 6. Wells & Metric Containers */
.clinical-well {
    background-color: #F8FAFC !important;
    border: 1.5px solid #CBD5E1 !important;
    border-radius: 5px;
    padding: 0.85rem;
}
.clinical-metric-lbl {
    font-size: 0.75rem;
    font-weight: 800 !important;
    color: #000000 !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.25rem;
}
.clinical-metric-val {
    font-family: "SF Mono", "Fira Code", Consolas, monospace !important;
    font-size: 1.65rem;
    font-weight: 800 !important;
    color: #000000 !important;
    margin: 0.2rem 0;
}
.clinical-metric-sub {
    font-size: 0.775rem !important;
    color: #1E293B !important;
    font-weight: 600 !important;
    line-height: 1.4;
}

/* Metric Colors in Light Mode */
.metric-val-green {
    color: #15803D !important;
}
.metric-val-blue {
    color: #0284C7 !important;
}
.metric-val-white {
    color: #000000 !important;
}

/* Big Vital Metric */
.vital-metric-value {
    font-family: "SF Mono", "Fira Code", Consolas, monospace !important;
    font-size: 3.0rem;
    font-weight: 800 !important;
    color: #000000 !important;
    line-height: 1;
    letter-spacing: -0.03em;
    font-variant-numeric: tabular-nums;
}
.vital-metric-unit {
    font-size: 1.15rem;
    font-weight: 800;
    color: #1E293B !important;
    margin-left: 0.35rem;
}
.vital-metric-subtext {
    font-size: 0.825rem !important;
    color: #1E293B !important;
    font-weight: 600 !important;
    margin-top: 0.5rem;
}

/* 7. Clinical NLP Narrative Box */
.clinical-narrative-box {
    font-size: 0.95rem !important;
    line-height: 1.65 !important;
    color: #000000 !important;
    margin-bottom: 0.85rem;
    padding: 0.85rem 1rem;
    background-color: #F8FAFC !important;
    border: 1.5px solid #CBD5E1 !important;
    border-left: 4px solid #0284C7 !important;
    border-radius: 4px;
}

/* 7b. In-Memory Simulation Notice & Streamlit Alerts (Light Mode / White Mood) */
.clinical-notice-box {
    display: flex !important;
    flex-direction: row !important;
    align-items: flex-start !important;
    gap: 0.75rem !important;
    background-color: #EFF6FF !important;
    border: 1.5px solid #BFDBFE !important;
    border-left: 4px solid #2563EB !important;
    border-radius: 6px !important;
    padding: 0.85rem 1.15rem !important;
    margin-bottom: 1rem !important;
    box-shadow: 0 1px 3px rgba(37, 99, 235, 0.08) !important;
}
.clinical-notice-icon {
    font-size: 1.15rem !important;
    line-height: 1.4 !important;
    flex-shrink: 0 !important;
}
.clinical-notice-body {
    font-size: 0.825rem !important;
    line-height: 1.55 !important;
    color: #1E3A8A !important;
}
.clinical-notice-body strong {
    color: #1E3A8A !important;
    font-weight: 800 !important;
}
.clinical-notice-body code {
    background-color: #DBEAFE !important;
    color: #1E40AF !important;
    padding: 0.15rem 0.4rem !important;
    border: 1px solid #BFDBFE !important;
    border-radius: 3px !important;
    font-size: 0.8rem !important;
    font-weight: 700 !important;
}

div[data-testid="stAlert"], .stAlert, div[data-testid="stNotification"] {
    background-color: #EFF6FF !important;
    border: 1.5px solid #BFDBFE !important;
    border-left: 4px solid #2563EB !important;
    border-radius: 6px !important;
    color: #1E3A8A !important;
    box-shadow: 0 1px 3px rgba(37, 99, 235, 0.08) !important;
}
div[data-testid="stAlert"] p, .stAlert p,
div[data-testid="stAlert"] span, .stAlert span,
div[data-testid="stAlert"] div, .stAlert div {
    color: #1E3A8A !important;
}
div[data-testid="stAlert"] strong, .stAlert strong {
    color: #1E3A8A !important;
    font-weight: 800 !important;
}
div[data-testid="stAlert"] code, .stAlert code {
    background-color: #DBEAFE !important;
    color: #1E40AF !important;
    font-weight: 700 !important;
    border: 1px solid #BFDBFE !important;
    border-radius: 3px !important;
    padding: 0.15rem 0.35rem !important;
}

/* 8. Priority Banners */
.badge-alert-box {
    background-color: #FEF2F2 !important;
    border: 1.5px solid #FECACA !important;
    border-radius: 4px;
    padding: 0.5rem 0.75rem;
    color: #991B1B !important;
}
.badge-alert-title {
    font-size: 0.75rem;
    font-weight: 800 !important;
    color: #B91C1C !important;
    text-transform: uppercase;
}
.badge-nominal-box {
    background-color: #F0FDF4 !important;
    border: 1.5px solid #BBF7D0 !important;
    border-radius: 4px;
    padding: 0.5rem 0.75rem;
    color: #166534 !important;
}
.badge-nominal-title {
    font-size: 0.75rem;
    font-weight: 800 !important;
    color: #15803D !important;
    text-transform: uppercase;
}

/* 9. Operational Status Lifecycle Strip */
.telemetry-status-strip {
    background-color: #FFFFFF !important;
    border: 1.5px solid #CBD5E1 !important;
    border-radius: 6px;
    padding: 0.75rem 1.25rem;
    margin-bottom: 1rem;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    font-size: 0.8rem;
    width: 100% !important;
}
.telemetry-status-item {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
}
.telemetry-status-label {
    font-size: 0.75rem;
    font-weight: 800 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #000000 !important;
}

/* Badges - Light Mode */
.badge-optimal {
    display: inline-block;
    background-color: #DCFCE7 !important;
    color: #14532D !important;
    border: 1px solid #86EFAC !important;
    border-radius: 3px;
    padding: 0.18rem 0.6rem;
    font-size: 0.75rem;
    font-weight: 800;
}
.badge-warning {
    display: inline-block;
    background-color: #FEF3C7 !important;
    color: #78350F !important;
    border: 1px solid #FCD34D !important;
    border-radius: 3px;
    padding: 0.18rem 0.6rem;
    font-size: 0.75rem;
    font-weight: 800;
}
.badge-urgent {
    display: inline-block;
    background-color: #FEE2E2 !important;
    color: #7F1D1D !important;
    border: 1px solid #FCA5A5 !important;
    border-radius: 3px;
    padding: 0.18rem 0.6rem;
    font-size: 0.75rem;
    font-weight: 800;
}
.badge-neutral {
    display: inline-block;
    background-color: #F1F5F9 !important;
    color: #000000 !important;
    border: 1px solid #94A3B8 !important;
    border-radius: 3px;
    padding: 0.18rem 0.6rem;
    font-size: 0.75rem;
    font-weight: 800;
}
.badge-network {
    display: inline-block;
    background-color: #E0F2FE !important;
    color: #0369A1 !important;
    border: 1px solid #7DD3FC !important;
    border-radius: 3px;
    padding: 0.18rem 0.6rem;
    font-size: 0.75rem;
    font-weight: 800;
}

/* 10. Expanders in Light Mode */
[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1.5px solid #CBD5E1 !important;
    border-radius: 4px !important;
    margin-top: 0.65rem !important;
}
[data-testid="stExpander"] summary {
    color: #000000 !important;
    font-weight: 800 !important;
}
[data-testid="stExpander"] [data-testid="stExpanderDetails"] p,
[data-testid="stExpander"] [data-testid="stExpanderDetails"] span,
[data-testid="stExpander"] [data-testid="stExpanderDetails"] li {
    color: #000000 !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
}
[data-testid="stExpander"] code {
    color: #0284C7 !important;
    background-color: #F1F5F9 !important;
    border: 1px solid #CBD5E1 !important;
    padding: 0.15rem 0.4rem !important;
}

/* 11. Table styling - Light Mode */
.clinical-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.825rem;
    background-color: #FFFFFF !important;
}
.clinical-table th {
    text-align: left;
    padding: 0.65rem 0.85rem;
    background-color: #F1F5F9 !important;
    color: #000000 !important;
    font-weight: 800 !important;
    font-size: 0.775rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    border-bottom: 2px solid #CBD5E1 !important;
}
.clinical-table td {
    padding: 0.65rem 0.85rem;
    border-bottom: 1px solid #E2E8F0 !important;
    color: #000000 !important;
    font-variant-numeric: tabular-nums;
}
</style>
"""

# Backwards compatibility export
CLINICAL_CSS = get_clinical_css(is_dark=False)

# Waveform Plot Palette Tokens
WAVEFORM_ECG_LIGHT = "#0F172A"
WAVEFORM_PPG_LIGHT = "#0284C7"
WAVEFORM_ECG_DARK = "#F8FAFC"
WAVEFORM_PPG_DARK = "#38BDF8"
XAI_HEATMAP = "#D97706"


def get_tier_badge_html(tier: str) -> str:
    """Returns styled HTML badge for priority and SQI tiers."""
    clean = str(tier).upper()
    if clean in ("OPTIMAL", "LOW", "NORMAL_PRIORITY", "NORMAL", "ROUTINE_MONITORING", "ROUTINE", "DEFERRED"):
        return f'<span class="badge-optimal">{clean}</span>'
    elif clean in ("ACCEPTABLE", "MODERATE", "HIGH_PRIORITY", "WARNING", "HIGH", "URGENT"):
        return f'<span class="badge-warning">{clean}</span>'
    elif clean in ("DEGRADED", "UNUSABLE", "ELEVATED", "MANUAL_REVIEW_REQUIRED", "CRITICAL", "MODALITY_MISSING"):
        return f'<span class="badge-urgent">{clean}</span>'
    else:
        return f'<span class="badge-neutral">{clean}</span>'
