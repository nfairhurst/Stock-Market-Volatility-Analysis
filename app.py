
# S&P 500 Multiple Linear Regression Dashboard
# Keep sp500_working.csv in the same folder as app.py.
# Run in PyCharm Terminal: py -m streamlit run app.py

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan
import streamlit as st


# ============================================================
# THEME AND SETTINGS
# ============================================================

st.set_page_config(
    page_title="S&P 500 | Regression Research",
    page_icon="📈",
    layout="wide"
)

CREAM = "#F6F2EA"
PAPER = "#FFFCF7"
INK = "#202020"
ORANGE = "#E78029"
TEAL = "#087F78"
MUTED = "#5A6166"
LINE = "#DED7CB"

TECH = "Information Technology"
Y = "avg_daily_price_range_pct"
VOL = "previous_year_avg_volume_millions"

DAYS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday"
]

W = 'C(weekday, Treatment(reference="Friday"))'
S = 'C(sector, Treatment(reference="Information Technology"))'

HEAT = LinearSegmentedColormap.from_list(
    "PriceRange",
    [
        "#FFF2DB",
        "#F7C080",
        "#E98A39",
        "#B44C23",
        "#57281F"
    ]
)


# ============================================================
# DASHBOARD STYLING
# ============================================================

st.markdown("""
<style>

.stApp,
[data-testid="stAppViewContainer"] {
    background: #F6F2EA !important;
    color: #202020 !important;
}

[data-testid="stHeader"],
[data-testid="stToolbar"] {
    background: #F6F2EA !important;
}

.block-container {
    max-width: 1290px !important;
    padding-top: 2.55rem !important;
    padding-bottom: 1rem !important;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: #202020 !important;
    border-right: 3px solid #E78029;
}

[data-testid="stSidebar"] * {
    color: #FFF9F0 !important;
}

[data-testid="stSidebar"]
[role="radiogroup"] label:has(input:checked) {
    background: #43352A !important;
    border-left: 4px solid #E78029;
    border-radius: 6px;
}

/* HEADINGS */

h1, h2, h3 {
    color: #202020 !important;
    letter-spacing: -.025em;
}

h1 {
    font-size: 2.05rem !important;
    border-bottom: 3px solid #E78029;
    padding-bottom: .36rem !important;
}

h3 {
    font-size: 1.08rem !important;
}

/* METRICS */

[data-testid="stMetric"] {
    background: #FFFCF7;
    border: 1px solid #DED7CB;
    border-top: 4px solid #E78029;
    border-radius: 11px;
    padding: .6rem .8rem;
}

[data-testid="stMetricValue"] {
    color: #202020 !important;
    font-weight: 800;
    font-size: 1.40rem;
    overflow-wrap: anywhere;
}

[data-testid="stMetricLabel"] {
    color: #5A6166 !important;
}

/* CONTENT CARDS */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFCF7;
    border-radius: 11px;
}

/* TABLES */

[data-testid="stTable"] table {
    background: #FFFCF7 !important;
    width: 100%;
}

[data-testid="stTable"] table th {
    background: #F1E2CD !important;
    color: #202020 !important;
}

[data-testid="stTable"] table td {
    color: #202020 !important;
    overflow-wrap: anywhere;
    white-space: normal !important;
}

/* ============================================================
   TEAL TABS — OLD AND NEW STREAMLIT COMPATIBILITY
   ============================================================ */

/* Tab text: older Streamlit versions */

button[data-baseweb="tab"],
button[data-baseweb="tab"] *,
button[data-baseweb="tab"] p {
    color: #086A64 !important;
    -webkit-text-fill-color: #086A64 !important;
    opacity: 1 !important;
    font-weight: 750 !important;
}

/* Tab text: newer Streamlit versions */

[data-testid="stTab"],
[data-testid="stTab"] *,
[data-testid="stTab"] p,
[data-testid="stTabs"] [role="tab"],
[data-testid="stTabs"] [role="tab"] * {
    color: #086A64 !important;
    -webkit-text-fill-color: #086A64 !important;
    opacity: 1 !important;
    font-weight: 750 !important;
}

/* All tab buttons */

button[data-baseweb="tab"],
[data-testid="stTab"],
[data-testid="stTabs"] [role="tab"] {
    background: transparent !important;
    border-radius: 8px 8px 0 0 !important;
    padding: 0.55rem 0.9rem !important;
}

/* Hover effects */

button[data-baseweb="tab"]:hover,
[data-testid="stTab"]:hover,
[data-testid="stTabs"] [role="tab"]:hover {
    background: #E3F2EE !important;
}

/* Selected tab backgrounds */

button[data-baseweb="tab"][aria-selected="true"],
[data-testid="stTab"][aria-selected="true"],
[data-testid="stTab"][data-selected="true"],
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    background: #D9EDE7 !important;
    border-radius: 8px 8px 0 0 !important;
}

/* Selected tab text */

button[data-baseweb="tab"][aria-selected="true"],
button[data-baseweb="tab"][aria-selected="true"] *,
button[data-baseweb="tab"][aria-selected="true"] p,
[data-testid="stTab"][aria-selected="true"],
[data-testid="stTab"][aria-selected="true"] *,
[data-testid="stTab"][data-selected="true"],
[data-testid="stTab"][data-selected="true"] *,
[data-testid="stTabs"] [role="tab"][aria-selected="true"],
[data-testid="stTabs"] [role="tab"][aria-selected="true"] * {
    color: #064F4B !important;
    -webkit-text-fill-color: #064F4B !important;
    font-weight: 850 !important;
    opacity: 1 !important;
}

/* Selected tab underline */

div[data-baseweb="tab-highlight"] {
    background: #087F78 !important;
}

[data-testid="stTab"][aria-selected="true"],
[data-testid="stTab"][data-selected="true"] {
    border-bottom: 3px solid #087F78 !important;
}

/* Tab divider */

div[data-baseweb="tab-border"] {
    background: #C6D8D1 !important;
}

/* ============================================================
   END OF TAB STYLING
   ============================================================ */

/* CHARTS */

[data-testid="stPlotlyChart"],
[data-testid="stPyplotGlobalFigure"] {
    background: #FFFCF7;
    border-radius: 11px;
}

/* ALERTS */

[data-testid="stAlert"],
[data-testid="stAlert"] > div {
    background: #FFF0DB !important;
    border-color: #E78029 !important;
    border-radius: 10px !important;
}

[data-testid="stAlert"] *,
[data-testid="stAlert"] p {
    color: #202020 !important;
}

/* DOWNLOAD BUTTON */

[data-testid="stDownloadButton"] button {
    background: #087F78 !important;
    color: white !important;
    border: 0 !important;
}

/* EXPANDERS */

[data-testid="stExpander"] {
    background: #FFFCF7;
}

/* EQUATIONS */

.katex-display {
    font-size: .93em;
}

</style>
""", unsafe_allow_html=True)

plt.rcParams.update({
    "figure.facecolor": PAPER,
    "axes.facecolor": PAPER,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK
})


# ============================================================
# REGRESSION ANALYSIS
# ============================================================

@st.cache_resource(show_spinner=False)
def run_analysis(file_name, modified_time):

    df = pd.read_csv(file_name)

    needed = [
        "year",
        "sector",
        "weekday",
        Y,
        VOL,
        "year_minus_2001"
    ]

    missing = set(needed) - set(df.columns)

    if missing:
        raise ValueError(
            "Missing columns: "
            + ", ".join(sorted(missing))
        )

    if (
        df[needed].isna().any().any()
        or (df[Y] <= 0).any()
    ):
        raise ValueError(
            "The cleaned dataset contains missing "
            "or invalid regression values."
        )

    train = df[
        df.year.between(2001, 2024)
    ].copy()

    test = df[
        df.year == 2025
    ].copy()

    if train.empty or test.empty:
        raise ValueError(
            "Expected 2001–2024 training observations "
            "and 2025 testing observations."
        )

    train["inverse_range"] = 1 / train[Y]

    sectors = [TECH] + sorted(
        sector
        for sector in df.sector.unique()
        if sector != TECH
    )

    # Original regression
    rhs = (
        f"{W} * {S} "
        f"+ year_minus_2001 + {VOL}"
    )

    # Expanded regression
    rhs_extended = (
        rhs + f" + {S}:year_minus_2001"
    )

    specifications = {
        "Original":
            f"{Y} ~ {rhs}",

        "Reciprocal":
            f"inverse_range ~ {rhs}",

        "Original + Sector × Year":
            f"{Y} ~ {rhs_extended}",

        "Reciprocal + Sector × Year":
            f"inverse_range ~ {rhs_extended}"
    }

    models = {
        name: smf.ols(
            formula,
            data=train,
            eval_env=-1
        ).fit()

        for name, formula in specifications.items()
    }

    # Reduced regressions for hypothesis tests
    def reduced(response, formula):

        return smf.ols(
            f"{response} ~ {formula}",
            data=train,
            eval_env=-1
        ).fit()

    tests = {}

    for kind, response in [
        ("Original", Y),
        ("Reciprocal", "inverse_range")
    ]:

        additive = reduced(
            response,
            f"{W} + {S} + year_minus_2001 + {VOL}"
        )

        tests[
            kind + ": Weekday × Sector"
        ] = models[kind].compare_f_test(additive)

        tests[
            kind + ": Weekday"
        ] = additive.compare_f_test(
            reduced(
                response,
                f"{S} + year_minus_2001 + {VOL}"
            )
        )

        tests[
            kind + ": Sector"
        ] = additive.compare_f_test(
            reduced(
                response,
                f"{W} + year_minus_2001 + {VOL}"
            )
        )

        tests[
            kind + ": Year"
        ] = additive.compare_f_test(
            reduced(
                response,
                f"{W} + {S} + {VOL}"
            )
        )

        tests[
            kind + ": Previous-Year Volume"
        ] = additive.compare_f_test(
            reduced(
                response,
                f"{W} + {S} + year_minus_2001"
            )
        )

        tests[
            kind + ": Sector × Year"
        ] = models[
            kind + " + Sector × Year"
        ].compare_f_test(models[kind])

    # ========================================================
    # 2025 PREDICTIONS
    # ========================================================

    predictions = test[
        ["year", "sector", "weekday", Y]
    ].copy()

    predictions = predictions.rename(
        columns={Y: "Actual"}
    )

    scores = {}

    for name, model in models.items():

        fitted = np.asarray(
            model.predict(test),
            dtype=float
        )

        if name.startswith("Reciprocal"):

            if (fitted <= 0).any():
                raise ValueError(
                    "The reciprocal model produced "
                    "a nonpositive predicted inverse value."
                )

            fitted = 1 / fitted

        predictions[name] = fitted

        difference = (
            fitted - predictions.Actual.to_numpy()
        )

        scores[name] = {
            "MAE": float(
                np.abs(difference).mean()
            ),

            "RMSE": float(
                np.sqrt(np.square(difference).mean())
            )
        }

    # ========================================================
    # DIAGNOSTICS
    # ========================================================

    checks = {}

    for name, model in models.items():

        sw, shapiro_p = stats.shapiro(
            model.resid
        )

        bp, bp_p, _, _ = het_breuschpagan(
            model.resid,
            sm.add_constant(model.fittedvalues),
            robust=False
        )

        checks[name] = {
            "Shapiro W": sw,
            "Shapiro p": shapiro_p,
            "BP": bp,
            "BP p": bp_p
        }

    # ========================================================
    # BOX-COX
    # ========================================================

    def boxcox_peak(model):

        # Create a writable response copy.
        response = np.array(
            model.model.endog,
            dtype=float,
            copy=True
        )

        response = response / np.exp(
            np.log(response).mean()
        )

        log_response = np.log(response)

        q, _ = np.linalg.qr(
            model.model.exog,
            mode="reduced"
        )

        grid = np.linspace(-2, 2, 100)

        likelihood = []

        for lam in grid:

            if abs(lam) > 1e-9:

                transformed = (
                    np.expm1(lam * log_response) / lam
                )

            else:

                transformed = log_response

            residual = (
                transformed - q @ (q.T @ transformed)
            )

            likelihood.append(
                -len(response) / 2
                * np.log(residual @ residual)
            )

        return float(
            grid[np.argmax(likelihood)]
        )

    lambdas = {
        "Original":
            boxcox_peak(models["Original"]),

        "Expanded":
            boxcox_peak(
                models["Original + Sector × Year"]
            )
    }

    # ========================================================
    # WEEKDAY × SECTOR INTERACTION MAGNITUDES
    # ========================================================

    impacts = []

    for sector in sectors:

        values = []

        for day in DAYS[:4]:

            coefficient = (
                f"{W}[T.{day}]:{S}[T.{sector}]"
            )

            value = models[
                "Original"
            ].params.get(coefficient, 0)

            values.append(
                abs(float(value))
            )

        impacts.append({
            "Sector": sector,
            "Magnitude": float(
                np.mean(values)
            )
        })

    impacts = (
        pd.DataFrame(impacts)
        .sort_values(
            "Magnitude",
            ascending=False
        )
    )

    # ========================================================
    # SECTOR-SPECIFIC YEAR SLOPES
    # ========================================================

    expanded_model = models[
        "Original + Sector × Year"
    ]

    tech_slope = float(
        expanded_model.params["year_minus_2001"]
    )

    slopes = []

    for sector in sectors:

        coefficient = (
            f"{S}[T.{sector}]:year_minus_2001"
        )

        adjustment = float(
            expanded_model.params.get(
                coefficient,
                0
            )
        )

        slopes.append({
            "Sector": sector,
            "Annual Slope": tech_slope + adjustment
        })

    slopes = pd.DataFrame(slopes)

    return (
        df,
        train,
        test,
        sectors,
        models,
        tests,
        predictions,
        scores,
        checks,
        lambdas,
        impacts,
        slopes
    )


# ============================================================
# DISPLAY HELPERS
# ============================================================

def p_format(p):

    if p < 0.001:
        return "< 0.001"

    if p > 0.99995:
        return "≈ 1.000"

    return f"{p:.4f}"


def heading(title, subtitle):

    st.title(title)
    st.caption(subtitle)


def key(*pairs):

    with st.container(border=True):

        text = "　•　".join(
            f"**{name.upper()}** = {meaning}"
            for name, meaning in pairs
        )

        st.markdown(text)


def significance(items):

    rows = []

    for label, reference in items:

        f_value, p, df = tests[reference]

        rows.append({
            "Test": label,
            "F": f"{f_value:.3f}",
            "p-value": p_format(p),
            "Decision": (
                "Significant"
                if p < 0.05
                else "Not significant"
            )
        })

    st.table(
        pd.DataFrame(rows).set_index("Test")
    )


# ============================================================
# HEATMAPS
# ============================================================

def chart_heatmap(pivot, by_year=False):

    fig, ax = plt.subplots(
        figsize=(10.8, 4.45),
        dpi=135
    )

    image = ax.imshow(
        pivot.to_numpy(dtype=float),
        cmap=HEAT,
        aspect="auto",
        interpolation="nearest"
    )

    ax.set_yticks(
        range(len(pivot.index))
    )

    ax.set_yticklabels(
        pivot.index,
        fontsize=9
    )

    if by_year:

        positions = list(
            range(0, len(pivot.columns), 3)
        )

        if positions[-1] != len(pivot.columns) - 1:
            positions.append(
                len(pivot.columns) - 1
            )

        ax.set_xticks(positions)

        ax.set_xticklabels(
            [
                str(pivot.columns[i])
                for i in positions
            ],
            fontsize=9
        )

        ax.set_xlabel("Year")

    else:

        ax.set_xticks(
            range(len(pivot.columns))
        )

        ax.set_xticklabels(
            pivot.columns,
            fontsize=9
        )

        ax.set_xlabel("Weekday")

    ax.tick_params(
        length=0,
        pad=5
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    colorbar = fig.colorbar(
        image,
        ax=ax,
        fraction=0.034,
        pad=0.02
    )

    colorbar.set_label(
        "Average Daily Price Range (%)",
        fontsize=9
    )

    colorbar.ax.tick_params(
        labelsize=9
    )

    fig.subplots_adjust(
        left=0.265,
        right=0.94,
        top=0.98,
        bottom=0.14
    )

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)


# ============================================================
# HORIZONTAL BAR CHARTS
# ============================================================

def horizontal_bars(
    names,
    values,
    colors,
    xlabel,
    show_percent=False
):

    values = np.asarray(
        values,
        dtype=float
    )

    ordered = np.argsort(values)

    names = np.asarray(names)[ordered]
    values = values[ordered]
    colors = np.asarray(colors)[ordered]

    fig, ax = plt.subplots(
        figsize=(10.3, 4.6),
        dpi=135
    )

    ax.barh(
        names,
        values,
        color=colors,
        height=0.65
    )

    if show_percent:

        ax.set_xlim(
            0,
            max(values) * 1.17
        )

        for i, value in enumerate(values):

            ax.text(
                value + max(values) * 0.012,
                i,
                f"{value:.2f}%",
                va="center",
                fontsize=9
            )

    ax.set_xlabel(xlabel)

    ax.grid(
        axis="x",
        color=LINE
    )

    ax.set_axisbelow(True)

    ax.tick_params(
        axis="y",
        length=0,
        labelsize=9
    )

    ax.spines[
        ["top", "right", "left"]
    ].set_visible(False)

    fig.subplots_adjust(
        left=0.315,
        right=0.97,
        top=0.98,
        bottom=0.15
    )

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)


# ============================================================
# DIAGNOSTIC Q-Q PLOTS
# ============================================================

def qq_plots():

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10.5, 4),
        dpi=135
    )

    for ax, name, color in zip(
        axes,
        ["Original", "Reciprocal"],
        [ORANGE, TEAL]
    ):

        residuals = np.sort(
            np.asarray(models[name].resid)
        )

        normal = stats.norm.ppf(
            (
                np.arange(1, len(residuals) + 1)
                - 0.5
            ) / len(residuals)
        )

        slope, intercept = np.polyfit(
            normal,
            residuals,
            1
        )

        ax.scatter(
            normal,
            residuals,
            color=color,
            s=9,
            alpha=0.65
        )

        endpoints = normal[[0, -1]]

        ax.plot(
            endpoints,
            slope * endpoints + intercept,
            color=INK,
            linewidth=1.7
        )

        ax.set_title(name)

        ax.set_xlabel(
            "Theoretical Quantiles"
        )

        ax.set_ylabel(
            "Residual Quantiles"
        )

        ax.grid(
            color=LINE,
            alpha=0.65
        )

        ax.spines[
            ["top", "right"]
        ].set_visible(False)

    fig.subplots_adjust(
        left=0.10,
        right=0.98,
        top=0.90,
        bottom=0.16,
        wspace=0.28
    )

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)


# ============================================================
# INTERACTIVE SECTOR TRENDS
# ============================================================

def sector_trends():

    years = np.arange(2001, 2025)

    palette = [
        INK,
        ORANGE,
        TEAL,
        "#9A4F9C",
        "#4B7FA7",
        "#BB543A",
        "#6C8E3D",
        "#BE7C35",
        "#B35F88",
        "#5D7589",
        "#997B4E"
    ]

    fig = go.Figure()

    model = models[
        "Original + Sector × Year"
    ]

    for i, sector in enumerate(sectors):

        frame = pd.DataFrame({
            "year_minus_2001":
                years - 2001,

            "weekday":
                ["Friday"] * len(years),

            "sector":
                [sector] * len(years),

            VOL:
                [float(train[VOL].mean())] * len(years)
        })

        fitted = model.predict(frame)

        fig.add_trace(
            go.Scatter(
                x=years,
                y=fitted,
                name=sector,
                mode="lines",

                visible=(
                    True
                    if sector in [TECH, "Energy"]
                    else "legendonly"
                ),

                line=dict(
                    color=palette[i],
                    width=4 if sector == TECH else 3
                ),

                hovertemplate=(
                    "Year: %{x}<br>"
                    "Fitted Range: %{y:.2f}%"
                    "<extra>"
                    + sector +
                    "</extra>"
                )
            )
        )

    fig.update_layout(
        template="plotly_white",

        paper_bgcolor=PAPER,
        plot_bgcolor=PAPER,

        font=dict(
            family="Arial",
            color=INK,
            size=12
        ),

        height=510,

        margin=dict(
            l=65,
            r=245,
            t=45,
            b=55
        ),

        xaxis=dict(
            title="Year",
            tickfont=dict(color=INK),
            title_font=dict(color=INK),
            gridcolor=LINE,

            tickvals=[
                2001,
                2005,
                2009,
                2013,
                2017,
                2021,
                2024
            ]
        ),

        yaxis=dict(
            title="Fitted Daily Range (%)",
            tickfont=dict(color=INK),
            title_font=dict(color=INK),
            gridcolor=LINE
        ),

        legend=dict(
            x=1.01,
            y=1,
            xanchor="left",

            title=dict(
                text="Click a Sector",
                font=dict(color=INK)
            ),

            font=dict(
                color=INK,
                size=11
            ),

            bgcolor=PAPER,

            itemclick="toggle",
            itemdoubleclick="toggleothers"
        ),

        hoverlabel=dict(
            bgcolor=PAPER,
            font=dict(color=INK)
        ),

        hovermode="x",
        uirevision="sector-trends"
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        theme=None,
        config={"displayModeBar": False}
    )


# ============================================================
# LOAD DATASET
# ============================================================

csv = (
    Path(__file__)
    .resolve()
    .with_name("sp500_working.csv")
)

if not csv.exists():

    st.error(
        "Put sp500_working.csv in "
        "the same folder as app.py."
    )

    st.stop()

try:

    (
        df,
        train,
        test,
        sectors,
        models,
        tests,
        forecasts,
        scores,
        diagnostics,
        lambdas,
        impacts,
        slopes
    ) = run_analysis(
        str(csv),
        csv.stat().st_mtime
    )

except Exception as error:

    st.error(
        f"Could not run the analysis: {error}"
    )

    st.stop()


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

pages = [
    "Overview",
    "Data & Methodology",
    "Weekday × Sector",
    "Diagnostics & Revision",
    "Sector × Year",
    "Predictions & Conclusions"
]

st.sidebar.title(
    "S&P 500 Research"
)

st.sidebar.caption(
    "Multiple Linear Regression | 2001–2025"
)

page = st.sidebar.radio(
    "Navigation",
    pages,
    key="main_sidebar"
)

st.sidebar.divider()

st.sidebar.caption(
    "Training: 2001–2024 | Testing: 2025"
)

st.sidebar.caption(
    "Reference Groups: Friday and Technology"
)


# ============================================================
# PAGE 1 — OVERVIEW
# ============================================================

if page == "Overview":

    heading(
        "S&P 500: How Do Daily Price Ranges Differ?",
        "Multiple Linear Regression | "
        "Weekdays, Sectors, and Historical Trends"
    )

    st.caption(
        "Authors: Nathan Fairhurst, Aleksandre Japaridze, Dave Thomas"
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Sectors",
        len(sectors)
    )

    b.metric(
        "Trading Weekdays",
        len(DAYS)
    )

    c.metric(
        "Training Observations",
        f"{len(train):,}"
    )

    d.metric(
        "2025 Test Observations",
        len(test)
    )

    left, right = st.columns(
        2,
        gap="large"
    )

    with left:

        with st.container(border=True):

            st.subheader(
                "Research Questions"
            )

            st.write(
                "**Primary:** Do daily price ranges "
                "differ by weekday and sector? "
                "Does the weekday pattern depend on sector?"
            )

            st.write(
                "**Secondary:** Do historical price-range "
                "trends differ across sectors?"
            )

        with st.container(border=True):

            st.subheader(
                "Our Approach"
            )

            st.write(
                "Clean historical prices, fit multiple "
                "linear regressions on 2001–2024, "
                "check assumptions, and compare predictions "
                "against 2025 observations."
            )

            key(
                ("Lower Range", "smaller daily swings"),
                ("Higher Range", "larger daily swings")
            )

    with right:

        with st.container(border=True):

            st.subheader(
                "Main Findings"
            )

            significance([
                (
                    "Sector",
                    "Original: Sector"
                ),
                (
                    "Weekday",
                    "Original: Weekday"
                ),
                (
                    "Weekday × Sector",
                    "Original: Weekday × Sector"
                ),
                (
                    "Sector × Year",
                    "Original: Sector × Year"
                )
            ])

            st.markdown(
                "**Best 2025 RMSE:** Original regression "
                f"({scores['Original']['RMSE']:.3f} "
                "percentage points)."
            )

    st.caption(
        "High–low daily price range is an intraday "
        "movement proxy, not the standard deviation "
        "of returns."
    )


# ============================================================
# PAGE 2 — DATA & METHODOLOGY
# ============================================================

elif page == "Data & Methodology":

    heading(
        "Data & Methodology",
        "Original Kaggle Data → Cleaning → "
        "Regression-Ready Dataset"
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Raw Stock Rows",
        "2,959,733"
    )

    b.metric(
        "Company Records",
        "503"
    )

    c.metric(
        "Final Model Rows",
        f"{len(df):,}"
    )

    d.metric(
        "Missing Model Values",
        int(df.isna().sum().sum())
    )

    left, right = st.columns(
        [1.08, 1],
        gap="medium"
    )

    # --------------------------------------------------------
    # LEFT — SOURCE, CLEANING, AND RESPONSE
    # --------------------------------------------------------

    with left:

        with st.container(border=True):

            st.subheader(
                "1. Original Kaggle Dataset"
            )

            st.write(
                "**S&P 500 Stocks (Kaggle):** "
                "Historical stock prices and company "
                "sector classifications."
            )

            st.markdown(
                "**`sp500_stocks.csv`:** "
                "Date, stock symbol, Open, High, Low, "
                "and trading volume."
            )

            st.markdown(
                "**`sp500_companies.csv`:** "
                "Stock symbol and sector."
            )

            st.markdown(
                "[View the S&P 500 dataset on Kaggle]"
                "(https://www.kaggle.com/datasets/"
                "andrewmvd/sp-500-stocks)"
            )

            st.caption(
                "Source counts are from the original "
                "downloaded archive. The regression "
                "uses the cleaned CSV."
            )

        with st.container(border=True):

            st.subheader(
                "2. Cleaning Steps and Reasons"
            )

            cleaning_steps = pd.DataFrame([
                [
                    "Join stocks to sectors",
                    "Identify each stock's sector"
                ],
                [
                    "Remove duplicate stock–date rows",
                    "Avoid counting observations twice"
                ],
                [
                    "Keep valid trading records",
                    "Exclude weekends, missing sectors, "
                    "and invalid prices or volume"
                ],
                [
                    "Restrict the years",
                    "Keep 2000–2025; exclude incomplete 2026"
                ],
                [
                    "Calculate each stock's daily range",
                    "Measure price movement before averaging"
                ],
                [
                    "Aggregate by sector, weekday, and year",
                    "Match the level of our research questions"
                ],
                [
                    "Match previous-year volume",
                    "Use earlier trading activity "
                    "for the same sector and weekday"
                ],
            ], columns=[
                "Cleaning Step",
                "Why We Did It"
            ])

            st.table(
                cleaning_steps.set_index("Cleaning Step")
            )

        with st.container(border=True):

            st.subheader(
                "3. Response and Final Dataset"
            )

            st.latex(
                r"\mathrm{Daily\ Range\ (\%)}="
                r"100\frac{\mathrm{High}-\mathrm{Low}}"
                r"{\mathrm{Open}}"
            )

            key(
                (
                    "One Row",
                    "one Sector × Weekday × Year"
                ),
                (
                    "2001–2024",
                    "training"
                ),
                (
                    "2025",
                    "testing"
                )
            )

            st.caption(
                "Year 2000 supplies the previous-year "
                "volume for 2001; it is not used "
                "as a regression year."
            )

    # --------------------------------------------------------
    # RIGHT — VARIABLES AND MODELS
    # --------------------------------------------------------

    with right:

        with st.container(border=True):

            st.subheader(
                "4. Variable Selection and Justification"
            )

            st.markdown(
                "**Y — Price Range (%):** "
                "Daily price movement we want to explain."
            )

            st.markdown(
                "**X₁ — Weekday:** "
                "Test differences from Monday to Friday."
            )

            st.markdown(
                "**X₂ — Sector:** "
                "Compare industry groups."
            )

            st.markdown(
                "**X₃ — Year − 2001:** "
                "Account for historical trends."
            )

            st.markdown(
                "**X₄ — Previous-Year Volume:** "
                "Prior trading activity, known in advance."
            )

            st.markdown(
                "**X₁ × X₂:** "
                "Test whether weekday effects depend on sector."
            )

            st.markdown(
                "**X₂ × X₃:** "
                "Test whether yearly slopes depend on sector."
            )

        with st.container(border=True):

            st.subheader(
                "5. Regression Models"
            )

            st.caption(
                "Original Model"
            )

            st.latex(
                r"\begin{aligned}"
                r"\hat Y={}&"
                r"\beta_0+\beta_1X_1+\beta_2X_2"
                r"+\beta_3X_3\\"
                r"&+\beta_4X_4+\beta_5(X_1X_2)"
                r"\end{aligned}"
            )

            st.caption(
                "Reciprocal Model — "
                "response transformed after Box-Cox"
            )

            st.latex(
                r"\begin{aligned}"
                r"\widehat{(1/Y)}={}&"
                r"\beta_0+\beta_1X_1+\beta_2X_2"
                r"+\beta_3X_3\\"
                r"&+\beta_4X_4+\beta_5(X_1X_2)"
                r"\end{aligned}"
            )

            st.caption(
                "Expanded Model — Added Sector × Year"
            )

            st.latex(
                r"\begin{aligned}"
                r"\hat Y={}&"
                r"\beta_0+\beta_1X_1+\beta_2X_2"
                r"+\beta_3X_3\\"
                r"&+\beta_4X_4+\beta_5(X_1X_2)"
                r"+\beta_6(X_2X_3)"
                r"\end{aligned}"
            )

            st.caption(
                "Compact β-and-X notation: Categorical "
                "variables expand into multiple dummy-variable "
                "coefficients. Reference groups are Friday "
                "and Information Technology."
            )


# ============================================================
# PAGE 3 — WEEKDAY × SECTOR
# ============================================================

elif page == "Weekday × Sector":

    heading(
        "Weekday × Sector",
        "Do Weekday Patterns Differ "
        "Across S&P 500 Sectors?"
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Heatmap",
        "Sector Comparison",
        "Interaction Size",
        "Statistical Tests"
    ])

    with tab1:

        key(
            ("Darker", "larger daily swings"),
            ("Lighter", "smaller daily swings")
        )

        pivot = train.pivot_table(
            index="sector",
            columns="weekday",
            values=Y,
            aggfunc="mean"
        ).reindex(
            index=sectors,
            columns=DAYS
        )

        chart_heatmap(pivot)

        st.caption(
            "Observed 2001–2024 averages. "
            "Color represents range size, "
            "not statistical significance."
        )

    with tab2:

        key(
            ("Shorter Bar", "smaller daily swings"),
            ("Teal", "significant vs. Technology"),
            ("Orange", "not significant")
        )

        example = pd.DataFrame({
            "weekday":
                ["Friday"] * len(sectors),

            "sector":
                sectors,

            "year_minus_2001":
                [train.year_minus_2001.mean()]
                * len(sectors),

            VOL:
                [train[VOL].mean()]
                * len(sectors)
        })

        fitted = models[
            "Original"
        ].predict(example)

        significant = {
            sector: (
                sector != TECH
                and models["Original"].pvalues[
                    f"{S}[T.{sector}]"
                ] < 0.05
            )

            for sector in sectors
        }

        colors = [
            "#9FA3A6"
            if sector == TECH

            else TEAL
            if significant[sector]

            else ORANGE

            for sector in sectors
        ]

        horizontal_bars(
            sectors,
            fitted,
            colors,
            "Fitted Friday Daily Range (%)",
            show_percent=True
        )

        st.caption(
            "Friday comparison; Year and previous-year "
            "volume are held at their training means. "
            "Technology is the reference."
        )

    with tab3:

        key(
            (
                "Longer Bar",
                "larger estimated weekday interaction "
                "vs. Technology"
            )
        )

        horizontal_bars(
            impacts.Sector,
            impacts.Magnitude,
            [ORANGE] * len(impacts),
            "Mean Absolute Weekday × Sector Coefficient"
        )

        leaders = ", ".join(
            impacts.head(3).Sector.tolist()
        )

        with st.container(border=True):

            st.markdown(
                f"**Largest estimates:** {leaders}. "
                "The overall interaction was "
                "**not statistically significant**, "
                "so these are not confirmed differences."
            )

    with tab4:

        significance([
            (
                name,
                "Original: " + name
            )

            for name in [
                "Weekday × Sector",
                "Weekday",
                "Sector",
                "Year",
                "Previous-Year Volume"
            ]
        ])

        st.markdown(
            "**Takeaway:** Sector and Year were significant. "
            "Weekday, previous-year volume, "
            "and Weekday × Sector were not."
        )

        st.caption(
            "Overall main effects are from the additive model. "
            "Conventional OLS p-values."
        )


# ============================================================
# PAGE 4 — DIAGNOSTICS & REVISION
# ============================================================

elif page == "Diagnostics & Revision":

    heading(
        "Diagnostics & Model Revision",
        "What Did the Residual Checks "
        "and Box-Cox Suggest?"
    )

    tab1, tab2, tab3 = st.tabs([
        "Residual Q–Q Plots",
        "Box-Cox & Equation",
        "Diagnostic Results"
    ])

    with tab1:

        key(
            (
                "Closer to Line",
                "residuals closer to normal"
            )
        )

        qq_plots()

        st.markdown(
            "**Finding:** The reciprocal model has "
            "residuals closer to normal, "
            "but assumptions remain violated."
        )

    with tab2:

        a, b = st.columns(2)

        a.metric(
            "Original Box-Cox λ",
            f"{lambdas['Original']:.3f}"
        )

        b.metric(
            "Expanded Box-Cox λ",
            f"{lambdas['Expanded']:.3f}"
        )

        key(
            (
                "λ Near −1",
                "try a reciprocal response (1/Y)"
            )
        )

        st.latex(
            r"\begin{aligned}"
            r"\widehat{(1/Y)}={}&"
            r"\beta_0+\beta_1X_1+\beta_2X_2"
            r"+\beta_3X_3\\"
            r"&+\beta_4X_4+\beta_5(X_1X_2)"
            r"\end{aligned}"
        )

        st.caption(
            "Same predictors; only the response changes."
        )

    with tab3:

        diagnostic_table = pd.DataFrame([
            {
                "Model": name,

                "Shapiro p": p_format(
                    diagnostics[name]["Shapiro p"]
                ),

                "Breusch–Pagan p": p_format(
                    diagnostics[name]["BP p"]
                )
            }

            for name in models
        ])

        st.table(
            diagnostic_table.set_index("Model")
        )

        significance([
            (
                "Weekday: Original",
                "Original: Weekday"
            ),
            (
                "Weekday: Reciprocal",
                "Reciprocal: Weekday"
            ),
            (
                "Weekday × Sector: Reciprocal",
                "Reciprocal: Weekday × Sector"
            )
        ])

        with st.container(border=True):

            st.markdown(
                "**Important:** Residual normality and "
                "equal-variance tests still reject "
                "after transformation."
            )


# ============================================================
# PAGE 5 — SECTOR × YEAR
# ============================================================

elif page == "Sector × Year":

    heading(
        "Sector × Year",
        "Did Historical Daily Price-Range "
        "Trends Differ by Sector?"
    )

    tab1, tab2, tab3 = st.tabs([
        "Heatmap",
        "Interactive Slopes",
        "Tests & Annual Slopes"
    ])

    with tab1:

        key(
            ("Darker", "larger daily swings"),
            ("Lighter", "smaller daily swings")
        )

        pivot = train.pivot_table(
            index="sector",
            columns="year",
            values=Y,
            aggfunc="mean"
        ).reindex(
            index=sectors
        )

        chart_heatmap(
            pivot,
            by_year=True
        )

        st.caption(
            "Observed 2001–2024 averages "
            "across weekdays."
        )

    with tab2:

        key(
            ("Higher Line", "larger price swings"),
            ("Lower Line", "smaller price swings")
        )

        key(
            (
                "Downward Slope",
                "price swings decreased over time"
            ),
            (
                "Upward Slope",
                "price swings increased over time"
            )
        )

        st.caption(
            "Click a sector to show or hide it; "
            "double-click to isolate it. "
            "Technology and Energy start visible."
        )

        sector_trends()

    with tab3:

        significance([
            (
                "Sector × Year: Original",
                "Original: Sector × Year"
            ),
            (
                "Sector × Year: Reciprocal",
                "Reciprocal: Sector × Year"
            )
        ])

        key(
            (
                "Negative Slope",
                "price range decreased per year"
            ),
            (
                "Positive Slope",
                "price range increased per year"
            )
        )

        formatted = slopes.sort_values(
            "Annual Slope",
            ascending=False
        ).copy()

        formatted["Annual Slope"] = (
            formatted["Annual Slope"].map(
                lambda value: (
                    f"{value:+.4f} pp/year"
                )
            )
        )

        st.table(
            formatted.set_index("Sector")
        )

        st.caption(
            "Slope measures yearly change in fitted "
            "price range, not the overall level "
            "of volatility."
        )


# ============================================================
# PAGE 6 — PREDICTIONS & CONCLUSIONS
# ============================================================

elif page == "Predictions & Conclusions":

    heading(
        "Predictions & Conclusions",
        "How Close Were the Four Models "
        "to 2025 Observations?"
    )

    tab1, tab2 = st.tabs([
        "2025 Prediction Accuracy",
        "Final Findings"
    ])

    with tab1:

        best_mae = min(
            scores,
            key=lambda name: scores[name]["MAE"]
        )

        best_rmse = min(
            scores,
            key=lambda name: scores[name]["RMSE"]
        )

        a, b, c = st.columns(3)

        a.metric(
            "Closest on Average",
            best_mae
        )

        b.metric(
            "Average Miss (MAE)",
            f"{scores[best_mae]['MAE']:.3f} pp"
        )

        c.metric(
            "Lowest RMSE",
            f"{scores[best_rmse]['RMSE']:.3f} pp"
        )

        key(
            ("Shorter Bar", "closer predictions"),
            ("MAE", "average absolute error")
        )

        labels = list(scores)

        horizontal_bars(
            labels,

            [
                scores[name]["MAE"]
                for name in labels
            ],

            [
                TEAL if name == best_mae else ORANGE
                for name in labels
            ],

            "Average Absolute Prediction Error "
            "(Percentage Points)"
        )

        with st.expander(
            "Show MAE and RMSE for All Models"
        ):

            output = pd.DataFrame([
                {
                    "Model": name,
                    "MAE": f"{scores[name]['MAE']:.5f}",
                    "RMSE": f"{scores[name]['RMSE']:.5f}"
                }

                for name in scores
            ])

            st.table(
                output.set_index("Model")
            )

        st.download_button(
            "Download 2025 Predictions",

            forecasts.to_csv(
                index=False
            ),

            file_name="sp500_predictions_2025.csv",
            mime="text/csv"
        )

    with tab2:

        rows = [
            (
                name,
                "Original: " + name
            )

            for name in [
                "Weekday × Sector",
                "Weekday",
                "Sector",
                "Year",
                "Previous-Year Volume"
            ]
        ]

        rows.extend([
            (
                "Weekday: Reciprocal",
                "Reciprocal: Weekday"
            ),
            (
                "Sector × Year: Original",
                "Original: Sector × Year"
            ),
            (
                "Sector × Year: Reciprocal",
                "Reciprocal: Sector × Year"
            )
        ])

        significance(rows)

        st.markdown(
            "**Conclusion:** Sector differences and "
            "historical trends were significant, "
            "but Weekday × Sector was not. "
            "The original model had the lowest 2025 RMSE."
        )

        st.caption(
            "Limitations: Aggregated observations, "
            "remaining unequal variance, and a high–low "
            "price-range proxy rather than return-based "
            "volatility. Conventional OLS p-values "
            "should be interpreted cautiously."
        )
