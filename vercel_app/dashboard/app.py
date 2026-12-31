from pathlib import Path
from html import escape
from base64 import b64encode

import re
import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ServerAhead",
    page_icon=":material/dns:",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed"

REPORTS = ROOT / "reports"


# ==========================================
# 2. DATA LOADING
# ==========================================

@st.cache_data
def read(path, version, date):

    df = pd.read_csv(path)

    if date:
        df[date] = pd.to_datetime(
            df[date],
            utc=True
        )

        df = df.sort_values(date)

    return df


def load(path, date=None):

    if not path.exists():

        st.error(
            f"Missing {path.name}. Check the project folder "
            "and run the earlier phases."
        )

        st.stop()

    return read(
        path,
        path.stat().st_mtime_ns,
        date
    )


# ==========================================
# 3. LOAD PROJECT DATASETS
# ==========================================

risk = load(
    DATA / "predictions.csv",
    "timestamp"
)

logs = load(
    DATA / "incidents_cleaned.csv",
    "incident_time"
)

telemetry = load(
    DATA / "telemetry_cleaned.csv",
    "timestamp"
)

cpu = load(
    DATA / "cpu_forecast.csv",
    "timestamp"
)

models = load(
    REPORTS / "all_models_comparison.csv"
)

scores = load(
    REPORTS / "final_test_results.csv"
).iloc[0]

errors = load(
    REPORTS / "forecast_metrics.csv"
)

config = joblib.load(
    ROOT / "models" / "risk_config.pkl"
)


# ==========================================
# 4. PROFESSIONAL DASHBOARD DESIGN
# ==========================================

st.html("""
<style>

.stApp [role="tab"] .react-aria-SelectionIndicator {
    background:#305ae6 !important;
}

.stApp [data-testid="stSelectbox"]
.react-aria-ComboBox [role="group"] {
    background:white !important;
    border-color:#d6dfec !important;
}

.stApp [data-testid="stSelectbox"]
.react-aria-ComboBox [role="group"] button,
.stApp [data-testid="stSelectbox"]
.react-aria-ComboBox [role="group"] svg {
    color:#456085 !important;
}

.stApp [data-testid="stSelectbox"] input {
    background:transparent !important;
}

.stApp [data-testid="stSelectbox"]
[role="group"]:focus-within {
    outline:2px solid #355dea;
}

[data-testid="stHeader"],
[data-testid="stToolbar"] {
    display:none;
}

.stApp {
    background:#f4f7fb;
    color:#15223b;
}

[data-testid="stMainBlockContainer"] {
    padding:1.25rem 3.5% 2rem;
    max-width:1420px;
}

.stApp,
.stApp p,
.stApp button,
.stApp input,
.sa {
    font-family:Inter,'Segoe UI',Arial,sans-serif;
}

.sa {
    color:#17263e;
    font-size:14px;
    line-height:1.45;
    font-variant-numeric:tabular-nums;
}

.sa * {
    box-sizing:border-box;
}

.row,
.brand,
.middle {
    display:flex;
    align-items:center;
    gap:10px;
}

.row {
    justify-content:space-between;
    flex-wrap:wrap;
}

.brand {
    font-size:23px;
    font-weight:750;
    letter-spacing:-1px;
    height:43px;
}

.brand b {
    color:#355dea;
}

.logo {
    display:grid;
    place-items:center;
    background:#305ae6;
    border-radius:11px;
    height:38px;
    width:38px;
    color:white;
}

.pill {
    display:inline-flex;
    align-items:center;
    gap:7px;
    padding:5px 10px;
    background:#e6edff;
    color:#3253ad;
    border-radius:30px;
    font-size:12px;
    line-height:1.25;
    font-weight:600;
    letter-spacing:0;
}

.dot {
    width:7px;
    height:7px;
    display:inline-block;
    border-radius:50%;
    background:currentColor;
}

.brand .pill {
    margin-left:8px;
}

.sa .sub,
.sa small {
    font-size:13px;
    color:#576984;
    letter-spacing:0;
    font-weight:400;
}

.sa .title {
    font-weight:680;
    font-size:23px;
    letter-spacing:-.65px;
}

.sa .head {
    font-weight:650;
    font-size:16px;
    letter-spacing:-.2px;
}

.sa .unit {
    font-size:17px;
    letter-spacing:0;
    color:#657793;
    font-weight:450;
}


/* Dropdown design */

.stApp [data-baseweb="select"] > div {
    background:white;
    color:#192943;
    border:1px solid #d8e0ec;
    border-radius:10px;
    min-height:42px;
}

.stApp [data-baseweb="select"] svg {
    color:#53627b;
}

.stApp [data-testid="stSelectbox"]
[role="combobox"] {
    color:#1b2f49;
}

.stApp [data-testid="stSelectbox"]
div:has(>input[role="combobox"]) {
    color:#1b2f49;
}

.stApp [data-testid="stSelectbox"]
[data-baseweb="select"] > div {
    background:#fff !important;
}


/* Navigation tabs */

.stApp [data-baseweb="tab-list"] {
    gap:28px;
    overflow-x:auto;
}

.stApp [role="tab"] p {
    font-size:14px;
    font-weight:600;
    color:#5d6e88;
}

.stApp [role="tab"][aria-selected="true"] p {
    color:#264fd8;
}

.stApp [data-baseweb="tab-highlight"] {
    background:#335eea !important;
    height:3px;
}

[data-testid="stTabs"] {
    --st-primary-color:#345eef;
    --primary-color:#345eef;
}

.stApp [role="tab"][aria-selected="true"] {
    border-color:#345eef !important;
}

.stApp [role="tablist"] {
    gap:26px;
}

.stApp [data-baseweb="tab-border"] {
    background:#dce3ed;
    height:1px;
}

.stApp [role="tabpanel"] {
    padding-top:18px;
}


/* Metric cards */

.tiles {
    display:grid;
    grid-template-columns:repeat(4,minmax(0,1fr));
    gap:15px;
}

.tiles.three {
    grid-template-columns:repeat(3,minmax(0,1fr));
}

.tile,
.panel,
.st-key-trend,
.st-key-riskbox,
.st-key-forecast {
    background:#fff;
    border:1px solid #dfe6f0;
    border-radius:15px;
    box-shadow:0 2px 4px #13275004;
}

.tile {
    padding:16px 18px;
    min-width:0;
}

.tile .label {
    font-size:14px;
    font-weight:550;
    color:#53647e;
}

.tile .number,
.score {
    font-size:30px;
    font-weight:660;
    letter-spacing:-1.1px;
    line-height:1.2;
}

.tile .readout {
    display:flex;
    align-items:center;
    justify-content:space-between;
    margin-top:11px;
    gap:6px;
}

.tile .spark {
    width:40%;
    height:39px;
    overflow:visible;
}

.tile .glyph {
    display:grid;
    place-items:center;
    height:30px;
    width:30px;
    border-radius:9px;
    background:var(--shade);
    color:var(--ink);
}

.panel,
.st-key-trend,
.st-key-riskbox,
.st-key-forecast {
    padding:19px 21px;
}


/* Risk panel */

.st-key-riskbox button {
    background:#2c56da !important;
    color:white !important;
    border:0 !important;
    border-radius:9px !important;
    min-height:40px !important;
    font-weight:600;
}

.st-key-riskbox button:hover {
    background:#1e43b9 !important;
}

.st-key-riskbox button p {
    color:white !important;
    font-weight:600;
    font-size:14px;
}

.score {
    font-size:41px;
    margin:17px 0 10px;
}

.High {
    color:#bc2839;
    background:#ffebee;
}

.Medium {
    color:#915609;
    background:#fff3d6;
}

.Low {
    color:#04775c;
    background:#dcf7ed;
}

.scale {
    position:relative;
    display:flex;
    gap:3px;
    height:8px;
    margin:12px 0 8px;
}

.scale div {
    border-radius:3px;
}

.pin {
    position:absolute;
    top:-4px;
    width:4px;
    height:16px;
    border-radius:4px;
    background:#17263e;
    box-shadow:0 0 0 2px white;
    transform:translateX(-50%);
}

.advice {
    border-top:1px solid #e8ecf4;
    margin-top:14px;
    padding-top:12px;
    font-weight:650;
    font-size:15px;
}


/* Incident history */

.listrow {
    display:grid;
    grid-template-columns:1.4fr 1fr 1fr;
    align-items:center;
    gap:8px;
    padding:12px 0;
    border-top:1px solid #edf0f5;
}

.listrow:last-child {
    padding-bottom:0;
}

.listrow .date {
    text-align:right;
    color:#566985;
    font-size:13px;
}

.listrow .tag {
    color:#60718b;
    font-size:13px;
}


/* Tables */

.scroll {
    overflow:auto;
}

.sa table {
    width:100%;
    border-collapse:collapse;
    font-size:14px;
    white-space:nowrap;
}

.sa table th,
.sa table td {
    border:0;
    border-bottom:1px solid #e7ecf3;
    text-align:left;
    padding:13px 12px;
    color:#2c3e56;
}

.sa table th {
    font-size:12px;
    background:#f5f7fb;
    color:#526580;
    font-weight:600;
}

.sa table tr:last-child td {
    border:0;
}

.sa table tbody tr:hover {
    background:#f4f7ff;
}

.foot {
    text-align:center;
    color:#65758d;
    font-size:12px;
    margin-top:6px;
}


/* Responsive design */

@media(max-width:1000px) {

    .tiles {
        grid-template-columns:repeat(2,minmax(0,1fr));
    }

    .brand .pill {
        display:none;
    }

    .tile .number {
        font-size:25px;
    }

}

@media(max-width:700px) {

    [data-testid="stMainBlockContainer"] {
        padding:12px 14px;
    }

    .brand .pill {
        display:flex;
    }

    .tiles {
        gap:9px;
    }

    .tile {
        padding:12px;
    }

    .tile .number {
        font-size:22px;
    }

    .tile .label {
        font-size:12px;
    }

    .sa .unit {
        font-size:13px;
    }

    .tile .spark {
        display:none;
    }

    .panel,
    .st-key-trend,
    .st-key-riskbox,
    .st-key-forecast {
        padding:15px;
    }

    .stApp [role="tablist"],
    .stApp [data-baseweb="tab-list"] {
        gap:13px;
    }

    .three .tile {
        padding:10px 7px;
    }

    .three .number {
        font-size:20px;
    }

    .stApp [role="tab"] p {
        font-size:12px;
    }

    .listrow {
        grid-template-columns:1fr auto;
    }

    .listrow .tag {
        display:none;
    }

    .listrow .date {
        font-size:12px;
    }

    .sa .title {
        font-size:20px;
    }

}

</style>
""")


# ==========================================
# 5. REUSABLE DESIGN COMPONENTS
# ==========================================

def safe(value):
    return escape(str(value))


def svg_image(match):

    raw = match.group(0)

    size = (
        'class="spark"'
        if 'class="spark"' in raw
        else 'width="26" height="26"'
        if 'width="26"' in raw
        else 'width="18" height="18"'
    )

    raw = raw.replace(
        "<svg ",
        '<svg xmlns="http://www.w3.org/2000/svg" ',
        1
    )

    encoded = b64encode(raw.encode()).decode()

    return (
        f'<img {size} alt="" '
        f'src="data:image/svg+xml;base64,{encoded}">'
    )


def html(body):

    body = re.sub(
        r"<svg .*?</svg>",
        svg_image,
        body,
        flags=re.S
    )

    st.html(
        f'<div class="sa">{body}</div>'
    )


def badge(level):

    return (
        f'<span class="pill {safe(level)}">'
        f'<i class="dot"></i>'
        f'{safe(level)} risk</span>'
    )


def heading(title, detail):

    html(f"""
        <div class="row">
            <div class="title">{safe(title)}</div>
            <div class="sub">{safe(detail)}</div>
        </div>
    """)


def table(frame):

    markup = frame.to_html(
        index=False,
        border=0,
        escape=True
    )

    if "Risk" in frame:

        for level in ("High", "Medium", "Low"):

            markup = markup.replace(
                f"<td>{level}</td>",
                f"<td>{badge(level)}</td>"
            )

    html(
        '<div class="panel scroll">'
        + markup
        + "</div>"
    )


def figures(items):

    tiles = "".join(

        f"""
        <div class="tile">
            <div class="label">{safe(k)}</div>
            <div class="readout">
                <div class="number">{safe(v)}</div>
            </div>
        </div>
        """

        for k, v in items
    )

    grid = "tiles three" if len(items) == 3 else "tiles"

    html(
        f'<div class="{grid}">{tiles}</div>'
    )


# ==========================================
# 6. INCIDENT TIMELINE
# ==========================================

def timeline(events, title):

    lines = ""

    for event in events.itertuples():

        server_name = safe(
            event.server_id.replace("_", " ")
        )

        lines += f"""
        <div class="listrow">

            <strong>
                {safe(event.incident_type)}
            </strong>

            <span class="tag">
                {server_name}
            </span>

            <span class="date">
                {event.incident_time:%d %b %Y · %H:%M} UTC
            </span>

        </div>
        """

    if not lines:

        lines = """
        <span class="sub">
            No incidents recorded in this window.
        </span>
        """

    html(f"""
        <div class="panel">

            <div class="head" style="margin-bottom:12px">
                {safe(title)}
            </div>

            {lines}

        </div>
    """)


# ==========================================
# 7. INTERACTIVE LINE CHART
# ==========================================

def line(
    data,
    field,
    unit,
    color="#345eef",
    height=228
):

    x = (
        data.timestamp
        .dt.tz_convert("UTC")
        .dt.tz_localize(None)
    )

    y = data[field]

    fill_color = (
        "rgba(52,94,239,.09)"
        if color == "#345eef"
        else "rgba(9,139,128,.09)"
    )

    fig = go.Figure(

        go.Scatter(

            x=x,

            y=y,

            mode="lines+markers",

            cliponaxis=False,

            fill="tozeroy",

            line=dict(
                color=color,
                width=2.6
            ),

            fillcolor=fill_color,

            marker=dict(
                size=[4] * (len(x) - 1) + [9],
                color=color
            ),

            hovertemplate=(
                "%{x|%d %b · %H:%M} UTC"
                "<br><b>%{y:.2f} "
                + unit
                + "</b><extra></extra>"
            )
        )
    )

    fig.update_layout(

        height=height,

        margin=dict(
            l=56,
            r=17,
            t=12,
            b=30
        ),

        paper_bgcolor="white",

        plot_bgcolor="white",

        showlegend=False,

        font=dict(
            family="Arial",
            size=12,
            color="#607490"
        ),

        hovermode="x unified",

        xaxis=dict(
            showgrid=False,
            tickformat="%H:%M",
            nticks=7,
            fixedrange=True
        ),

        yaxis=dict(
            gridcolor="#e9eef6",
            zeroline=False,
            rangemode="tozero",
            ticksuffix=" " + unit,
            nticks=5,
            fixedrange=True
        )
    )

    st.plotly_chart(

        fig,

        theme=None,

        config={
            "displayModeBar": False,
            "scrollZoom": False
        }
    )


# ==========================================
# 8. METRIC CARDS WITH MINI GRAPHS
# ==========================================

def sensor(
    label,
    value,
    unit,
    series,
    ink,
    shade,
    path
):

    lo = series.min()
    hi = series.max()

    points = " ".join(

        f"{i*106/max(1,len(series)-1):.1f},"
        f"{33-28*(v-lo)/max(hi-lo,.001):.1f}"

        for i, v in enumerate(series)
    )

    return f"""
    <div class="tile"
        style="--ink:{ink};--shade:{shade}">

        <div class="middle label">

            <span class="glyph">

                <svg viewBox="0 0 24 24"
                    width="18"
                    height="18"
                    fill="none"
                    stroke="{ink}"
                    stroke-width="1.8"
                    stroke-linecap="round"
                    stroke-linejoin="round">

                    <path d="{path}"/>

                </svg>

            </span>

            {label}

        </div>

        <div class="readout">

            <div class="number">

                {value:.1f}<span class="unit">{unit}</span>

            </div>

            <svg class="spark"
                viewBox="0 0 106 38"
                preserveAspectRatio="none"
                aria-hidden="true">

                <polygon
                    points="0,38 {points} 106,38"
                    fill="{shade}"
                />

                <polyline
                    points="{points}"
                    fill="none"
                    stroke="{ink}"
                    stroke-width="2"
                    stroke-linecap="round"
                    stroke-linejoin="round"
                />

            </svg>

        </div>

    </div>
    """


# ==========================================
# 9. HEADER AND SERVER SELECTION
# ==========================================

brand, select, mode = st.columns(
    [2.7, 1, 1.12],
    vertical_alignment="center"
)

with brand:

    html("""
        <div class="brand">

            <span class="logo">

                <svg width="26"
                    height="26"
                    viewBox="0 0 26 26"
                    fill="none"
                    stroke="#ffffff"
                    stroke-width="2.3"
                    stroke-linejoin="round"
                    stroke-linecap="round">

                    <path d="M3 14h4l3-8 5 15 3-10 2 3h3"/>

                </svg>

            </span>

            <span>Server<b>Ahead</b></span>

            <span class="pill">
                Simulated data
            </span>

        </div>
    """)


servers = sorted(
    risk.server_id.unique()
)

sid = select.selectbox(

    "Server",

    servers,

    index=(
        servers.index("Server_08")
        if "Server_08" in servers
        else 0
    ),

    format_func=lambda s: s.replace("_", " "),

    label_visibility="collapsed"
)


choice = mode.selectbox(

    "Snapshot for overview and fleet",

    [
        "Highest risk",
        "Latest available"
    ],

    label_visibility="collapsed"
)


# ==========================================
# 10. SELECT SERVER DATA
# ==========================================

history = risk[
    risk.server_id == sid
]

if choice == "Highest risk":

    row = history.loc[
        history.risk_score.idxmax()
    ]

else:

    row = history.iloc[-1]

now = row.timestamp

stamp = now.strftime(
    "%d %b %Y · %H:%M UTC"
)

events = logs[
    logs.server_id == sid
]

recent = telemetry[
    (telemetry.server_id == sid) &
    (telemetry.timestamp <= now)
].tail(24)


# ==========================================
# 11. DASHBOARD NAVIGATION
# ==========================================

overview, fleet, forecast, results = st.tabs([

    "Overview",

    "All servers",

    "CPU forecast",

    "Model results"

])


# ==========================================
# 12. OVERVIEW DASHBOARD
# ==========================================

with overview:

    heading(

        sid.replace("_", " ") + " overview",

        f"{choice} snapshot   ·   {stamp}"
    )

    cards = [

        (
            "CPU usage",
            "cpu_pct",
            "%",
            "#305ee9",
            "#eaf0ff",
            "M5 5h14v14H5z M9 9h6v6H9z "
            "M9 2v3m6-3v3M9 19v3m6-3v3"
            "M2 9h3m-3 6h3M19 9h3m-3 6h3"
        ),

        (
            "Memory",
            "memory_pct",
            "%",
            "#8051da",
            "#f2ecff",
            "M3 6h18v11H3z M6 17v2m4-2v2"
            "m4-2v2m4-2v2M7 10v3m5-3v3m5-3v3"
        ),

        (
            "Disk usage",
            "disk_pct",
            "%",
            "#098b80",
            "#ddf8f3",
            "M4 6c0-5 16-5 16 0s-16 5-16 0"
            "v12c0 5 16 5 16 0V6M4 12c0 5 16 5 16 0"
        ),

        (
            "Network latency",
            "latency_ms",
            " ms",
            "#c2760b",
            "#fff3d9",
            "M2 12h5l3-9 4 18 3-9h5"
        )
    ]

    html(

        '<div class="tiles">'

        + "".join(

            sensor(
                name,
                row[col],
                unit,
                recent[col],
                ink,
                shade,
                icon
            )

            for name, col, unit, ink, shade, icon in cards
        )

        + "</div>"
    )


    # ======================================
    # 13. NETWORK LATENCY GRAPH
    # ======================================

    trend, alert = st.columns([1.87, 1])

    with trend, st.container(key="trend"):

        html("""
            <div class="row">

                <span class="head">
                    Network latency
                </span>

                <span class="sub">
                    Last 24 hours · UTC
                </span>

            </div>
        """)

        line(
            recent,
            "latency_ms",
            "ms",
            height=222
        )


    # ======================================
    # 14. FAILURE RISK PANEL
    # ======================================

    with alert, st.container(key="riskbox"):

        low = config["medium_threshold"]

        high = config["high_threshold"]

        value = row.risk_score

        meter = ""

        if config["score_method"] == "predict_proba":

            meter = f"""

            <div class="scale">

                <div style="
                    flex:{low};
                    background:#41c7a1">
                </div>

                <div style="
                    flex:{high-low};
                    background:#ffc75e">
                </div>

                <div style="
                    flex:{1-high};
                    background:#f36371">
                </div>

                <span class="pin"
                    style="left:{value*100}%">
                </span>

            </div>

            """

        html(f"""

            <div class="row">

                <span class="head">
                    Failure risk · next 6h
                </span>

                {badge(row.risk_level)}

            </div>

            <div class="score">

                {value:.3f}

                <span class="unit">
                    risk score
                </span>

            </div>

            {meter}

            <div class="row sub">

                <span>
                    Medium ≥ {low:.3f}
                </span>

                <span>
                    High ≥ {high:.3f}
                </span>

            </div>

            <div class="advice">

                {safe(row.recommended_action)}

            </div>

            <div class="sub">
                Model score, not a probability.
            </div>

        """)


        # ==================================
        # 15. INTERACTIVE INCIDENT REPLAY
        # ==================================

        key = f"reveal-{sid}-{choice}"

        revealed = st.session_state.get(
            key,
            False
        )

        def flip(k):

            st.session_state[k] = not st.session_state.get(
                k,
                False
            )

        st.button(

            "Hide outcome"
            if revealed
            else "Reveal next 6 hours →",

            on_click=flip,

            args=(key,),

            width="stretch"
        )


    if revealed:

        future = events[

            (events.incident_time > now) &

            (
                events.incident_time <=
                now + pd.Timedelta(hours=6)
            )

        ]

        timeline(
            future,
            "What happened in the next 6 hours"
        )


    # Recent incidents

    timeline(

        events[
            events.incident_time <= now
        ].tail(5).iloc[::-1],

        "Recent incidents"
    )


# ==========================================
# 16. ALL SERVERS DASHBOARD
# ==========================================

with fleet:

    heading(

        "All servers",

        f"Same snapshot as "
        f"{sid.replace('_', ' ')} · {stamp}"
    )

    snap = risk[
        risk.timestamp == now
    ].sort_values(
        "risk_score",
        ascending=False
    )

    figures([

        (
            f"{level} risk",

            int(
                (snap.risk_level == level).sum()
            )
        )

        for level in ["High", "Medium", "Low"]

    ])

    listing = snap[

        [
            "server_id",
            "risk_level",
            "risk_score",
            "cpu_pct",
            "memory_pct",
            "latency_ms",
            "recommended_action"
        ]

    ].round(3).copy()

    listing["server_id"] = (
        listing["server_id"]
        .str.replace("_", " ")
    )

    listing.columns = [

        "Server",
        "Risk",
        "Score",
        "CPU (%)",
        "Memory (%)",
        "Latency (ms)",
        "Action"

    ]

    table(listing)


# ==========================================
# 17. CPU FORECAST DASHBOARD
# ==========================================

with forecast:

    fc = cpu[
        cpu.server_id == sid
    ]

    peak = fc.loc[
        fc.forecast_cpu.idxmax()
    ]

    heading(

        f"{sid.replace('_', ' ')} · 24-hour CPU forecast",

        f"{fc.timestamp.min():%d %b %Y} · UTC"
    )

    html(f"""
        <div class="sub">

            {safe(fc.model.iloc[0])} uses all 90 days
            of history. The forecast date stays fixed
            when you change the replay.

        </div>
    """)

    figures([

        (
            "Mean CPU",
            f"{fc.forecast_cpu.mean():.1f}%"
        ),

        (
            "Peak CPU",
            f"{peak.forecast_cpu:.1f}%"
        ),

        (
            "Peak time",
            peak.timestamp.strftime("%H:%M")
        )

    ])

    with st.container(key="forecast"):

        line(

            fc,

            "forecast_cpu",

            "%",

            "#098b80",

            245
        )

    html("""
        <div class="head">
            Test errors in CPU percentage points
        </div>
    """)

    table(

        errors.loc[

            errors.split == "test",

            ["model", "MAE", "RMSE"]

        ].rename(

            columns={
                "model": "Forecast method"
            }

        ).round(3)

    )


# ==========================================
# 18. MACHINE LEARNING MODEL RESULTS
# ==========================================

with results:

    heading(

        f"{scores['Model']} · Test results",

        "6-hour prediction window"
    )

    figures([

        (
            k,
            f"{scores[k]:.2%}"
        )

        for k in [
            "Precision",
            "Recall",
            "F1 Score",
            "Average Precision"
        ]

    ])

    html(f"""

        <div class="panel">

            <div class="head">
                At the high-risk threshold
            </div>

            <div style="margin-top:8px">

                {int(scores['True Positives'])}
                correct alerts ·

                {int(scores['False Positives'])}
                false alerts ·

                {int(scores['False Negatives'])}
                missed positive hours

            </div>

            <div class="sub">

                Each prediction covers one server-hour.
                A single incident can trigger several alerts.

            </div>

        </div>

    """)

    html("""

        <div class="head">
            Validation comparison
        </div>

        <div class="sub">
            Ranked by average precision on the
            validation period.
        </div>

    """)

    cols = [

        "Model",

        "Precision",

        "Recall",

        "F1 Score",

        "ROC-AUC",

        "Average Precision"

    ]

    table(

        models[cols].sort_values(

            "Average Precision",

            ascending=False

        ).round(4)

    )


# ==========================================
# 19. FOOTER
# ==========================================

html("""

    <div class="foot">

        ServerAhead &nbsp; · &nbsp;

        Bharanidharan V &nbsp; · &nbsp;

        Simulated infrastructure data

    </div>

""")