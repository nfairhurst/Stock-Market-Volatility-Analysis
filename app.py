"""S&P 500 intraday-range study | Streamlit classroom presentation.

Two PRE-SPECIFIED full models only: original response and reciprocal response.
All descriptive charts and regression results are calculated from the included CSV.
Run: streamlit run app.py
"""
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan
import streamlit as st

st.set_page_config(page_title="S&P 500 | Volatility Study", page_icon="📊", layout="wide", initial_sidebar_state="expanded")

Y = "avg_daily_price_range_pct"
VOLUME = "previous_year_avg_volume_millions"
YEAR = "year_minus_2001"
WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
NAVY = "#202A42"
BLUE = "#3273D9"
TEAL = "#12A997"
CORAL = "#F07565"
MUTED = "#63758D"
BG = "#F3F5F8"
GRID = "#E5EAF0"
SECTOR_PALETTE = ["#3273D9", "#12A997", "#F07565", "#F4AE46", "#9066CE", "#6699BF", "#61AF71", "#B57A49", "#E36C9D", "#596886", "#84B9C5"]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, .stApp {font-family:'DM Sans',sans-serif;}
[data-testid="stAppViewContainer"] {background:#F3F5F8;}
[data-testid="stHeader"] {background:transparent;}
[data-testid="stSidebar"] {background:#E9EDF4; border-right:1px solid #DEE4EB;}
[data-testid="stSidebar"] * {color:#25334A;}
[data-testid="stSidebar"] [role="radiogroup"] label {border-radius:8px; padding:7px 9px;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#DDE5F0;}
.block-container {max-width:1410px; padding-top:1.5rem; padding-bottom:2rem;}
h1,h2,h3 {font-family:'Manrope',sans-serif; letter-spacing:-.03em;}
.stPlotlyChart {background:#FFFFFF; border:1px solid #E5EAF0; border-radius:14px; padding:8px 10px 3px; box-shadow:0 3px 15px rgba(27,44,75,.03);}
div[data-testid="stMetric"] {background:#FFFFFF; border:1px solid #E5EAF0; border-radius:12px; padding:15px 17px; min-height:114px;}
div[data-testid="stMetricLabel"] {color:#6F7E91; font-size:13px;}
div[data-testid="stMetricValue"] {color:#24334B; font-weight:800;}
.eyebrow {font-size:11px; font-weight:800; letter-spacing:.16em; color:#0C9789; text-transform:uppercase; margin-bottom:7px;}
.big-title {color:#26344B; font-size:clamp(28px,3.2vw,45px); font-weight:800; font-family:'Manrope',sans-serif; line-height:1.17; letter-spacing:-.05em;}
.lead {color:#728095; max-width:940px; line-height:1.65; margin:11px 0 25px; font-size:15px;}
.section-head {font-family:'Manrope',sans-serif; font-size:20px; letter-spacing:-.04em; font-weight:800; color:#26344B; margin:25px 0 8px;}
.soft-card {background:#FFFFFF; border:1px solid #E5EAF0; border-radius:14px; padding:19px 21px; margin-bottom:14px;}
.soft-card strong {color:#23314A;}
.soft-card p {color:#67788E; line-height:1.65; font-size:14px; margin:8px 0 0;}
.brand {font-size:22px; font-weight:800; font-family:'Manrope',sans-serif; color:#26344B; letter-spacing:-.055em; line-height:1.2; margin:17px 0 5px;}
.brand-caption {color:#758499; font-size:12px; margin-bottom:24px;}
.note {font-size:12px; color:#7B8797; line-height:1.6;}
.top-rule {height:4px; width:55px; background:#12A997; border-radius:9px; margin-bottom:18px;}
.stDataFrame {border-radius:12px; overflow:hidden;}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)


def header(label, title, subtitle):
    st.markdown(f'<div class="eyebrow">{escape(label)}</div><div class="big-title">{escape(title)}</div><p class="lead">{escape(subtitle)}</p>', unsafe_allow_html=True)


def section(title):
    st.markdown(f'<div class="section-head">{escape(title)}</div>', unsafe_allow_html=True)


def card(title, desc):
    st.markdown(f'<div class="soft-card"><strong>{escape(title)}</strong><p>{escape(desc)}</p></div>', unsafe_allow_html=True)


def style_plot(fig, height=365, legend=True):
    fig.update_layout(
        height=height, margin=dict(l=17, r=16, t=33, b=18),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="DM Sans, sans-serif", size=12, color="#40506A"),
        hoverlabel=dict(bgcolor="#23314A", font_color="white"),
        legend=dict(orientation="h", y=1.13, x=0, font=dict(size=11)) if legend else dict(visible=False),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#C8D2E0", showline=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


@st.cache_data(show_spinner=False)
def load_data():
    base = Path(__file__).resolve().parent
    for name in ("sp500_working.csv", "SP500_Working_Cleaned.csv"):
        path = base / name
        if path.exists():
            df = pd.read_csv(path)
            required = {"year", "sector", "weekday", Y, VOLUME, YEAR}
            missing = required - set(df.columns)
            if missing:
                raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
            df = df.dropna(subset=list(required)).copy()
            if (df[Y] <= 0).any():
                raise ValueError("The reciprocal model requires positive daily price ranges.")
            df["inverse_range"] = 1 / df[Y]
            df["weekday"] = pd.Categorical(df["weekday"], categories=WEEKDAY_ORDER, ordered=True)
            return df
    raise FileNotFoundError("Place sp500_working.csv next to app.py in your GitHub branch.")


@st.cache_resource(show_spinner=False)
def fit_models(path_marker):
    # Always use pre-2025 training observations for estimation.
    df = load_data()
    train = df.loc[df["year"] <= 2024].copy()
    w = 'C(weekday, Treatment(reference="Friday"))'
    s = 'C(sector, Treatment(reference="Information Technology"))'
    base = f"{w} * {s} + {YEAR} + {VOLUME}"
    f_original = f"{Y} ~ {base}"
    f_reciprocal = f"inverse_range ~ {base}"
    original = smf.ols(f_original, data=train).fit()
    reciprocal = smf.ols(f_reciprocal, data=train).fit()
    return original, reciprocal


def model_stats(model):
    resid = np.asarray(model.resid)
    w, shp = stats.shapiro(resid)
    # 1-degree-of-freedom fitted-value BP test: matches the olsrr output format.
    fitted_exog = sm.add_constant(np.asarray(model.fittedvalues))
    bp_chi, bp_p, _, _ = het_breuschpagan(resid, fitted_exog, robust=False)
    return {"r2":model.rsquared, "adj":model.rsquared_adj,
            "shapiro_w":w, "shapiro_p":shp, "bp_chi":bp_chi, "bp_p":bp_p}


def joint_tests(model, training, target):
    w = 'C(weekday, Treatment(reference="Friday"))'
    s = 'C(sector, Treatment(reference="Information Technology"))'
    # The interaction test compares two nested 2001–2024 models.
    no_interaction = smf.ols(f"{target} ~ {w} + {s} + {YEAR} + {VOLUME}", data=training).fit()
    no_weekday = smf.ols(f"{target} ~ {s} + {YEAR} + {VOLUME}", data=training).fit()
    interaction_f, interaction_p, interaction_df = model.compare_f_test(no_interaction)
    weekday_f, weekday_p, weekday_df = model.compare_f_test(no_weekday)
    return {"interaction":(interaction_f, interaction_p, interaction_df),
            "weekday_all":(weekday_f, weekday_p, weekday_df)}


def weekday_coefficients(model):
    rows = []
    for day in ("Monday", "Tuesday", "Wednesday", "Thursday"):
        match = [k for k in model.params.index if k.startswith("C(weekday") and ":" not in k and f"[T.{day}]" in k]
        if match:
            p = match[0]
            rows.append({"Weekday":day, "Coefficient":model.params[p], "p-value":model.pvalues[p]})
    return pd.DataFrame(rows)


def annual_chart(df):
    annual = df.groupby("year", as_index=False, observed=True)[Y].mean()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=annual.year, y=annual[Y], mode="lines+markers", name="Annual mean",
                             line=dict(color=BLUE, width=3), marker=dict(size=6), hovertemplate="%{x}: %{y:.2f}%<extra></extra>"))
    if 2025 in annual.year.values:
        y25 = annual.loc[annual.year == 2025, Y].iloc[0]
        fig.add_trace(go.Scatter(x=[2025], y=[y25], mode="markers", name="2025 holdout",
                                 marker=dict(color=CORAL, size=13, line=dict(color="white", width=2))))
        fig.add_vline(x=2024.5, line_dash="dot", line_color="#AEC0D4")
    fig.update_xaxes(title="Year", dtick=4)
    fig.update_yaxes(title="Mean daily range (%)", ticksuffix="%")
    return style_plot(fig)


def sector_bars(df):
    means = df.groupby("sector", observed=True)[Y].mean().sort_values()
    fig = go.Figure(go.Bar(y=means.index, x=means.values, orientation="h",
                            marker_color=[TEAL if k == "Information Technology" else BLUE for k in means.index],
                            text=[f"{v:.2f}%" for v in means.values], textposition="outside",
                            hovertemplate="%{y}<br>%{x:.2f}%<extra></extra>"))
    fig.update_xaxes(title="Mean intraday range (%)", ticksuffix="%", range=[0, means.max() * 1.2])
    return style_plot(fig, 420, legend=False)


def weekday_bars(df):
    means = df.groupby("weekday", observed=True)[Y].mean().reindex(WEEKDAY_ORDER)
    fig = go.Figure(go.Bar(x=means.index, y=means.values,
                           marker_color=[BLUE, BLUE, TEAL, TEAL, BLUE],
                           text=[f"{v:.2f}%" for v in means.values], textposition="outside",
                           hovertemplate="%{x}<br>%{y:.3f}%<extra></extra>"))
    fig.update_yaxes(title="Mean daily range (%)", ticksuffix="%", range=[0, means.max() * 1.17])
    return style_plot(fig, 350, legend=False)


def sector_weekday_heatmap(df):
    tab = df.pivot_table(index="sector", columns="weekday", values=Y, aggfunc="mean", observed=True)
    tab = tab.reindex(columns=WEEKDAY_ORDER).sort_values(by="Friday", ascending=False)
    fig = go.Figure(go.Heatmap(z=tab.values, x=tab.columns.tolist(), y=tab.index.tolist(),
            colorscale=[[0,"#EAF2FA"],[.4,"#91BEDD"],[.75,"#3373D9"],[1,"#152C63"]],
            text=np.round(tab.values, 2), texttemplate="%{text:.2f}", textfont=dict(size=10),
            hovertemplate="%{y} · %{x}<br>%{z:.3f}%<extra></extra>",
            colorbar=dict(title="Range %")))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="top")
    return style_plot(fig, 455, legend=False)


def sector_lines(df, selected):
    grouped = df[df.sector.isin(selected)].groupby(["year","sector"], observed=True, as_index=False)[Y].mean()
    fig = px.line(grouped, x="year", y=Y, color="sector", markers=True,
                  color_discrete_sequence=SECTOR_PALETTE, labels={"year":"Year",Y:"Mean daily range (%)", "sector":"Sector"})
    fig.update_traces(line=dict(width=2.4), marker=dict(size=5))
    fig.update_yaxes(ticksuffix="%")
    return style_plot(fig, 400)


def volume_scatter(df, color_by):
    fig = px.scatter(df, x=VOLUME, y=Y, color=color_by,
              color_discrete_sequence=SECTOR_PALETTE, opacity=.6,
              hover_data={"sector":True,"year":True,"weekday":True, VOLUME:":.2f",Y:":.2f"},
              labels={VOLUME:"Prior-year average daily volume (millions)", Y:"Mean intraday range (%)", "sector":"Sector", "weekday":"Weekday"})
    fig.update_traces(marker=dict(size=7))
    fig.update_yaxes(ticksuffix="%")
    return style_plot(fig, 410, legend=(color_by=="sector"))


def year_scatter(df):
    fig = px.scatter(df, x="year", y=Y, color="sector", opacity=.48,
                     color_discrete_sequence=SECTOR_PALETTE,
                     hover_data=["weekday"], labels={"year":"Year",Y:"Mean intraday range (%)", "sector":"Sector"})
    fig.update_traces(marker=dict(size=6))
    fig.update_yaxes(ticksuffix="%")
    return style_plot(fig, 410)


def numeric_corr(df):
    subset = df[[YEAR, VOLUME, Y, "inverse_range"]].rename(columns={YEAR:"Year − 2001",VOLUME:"Lagged volume",Y:"Daily range", "inverse_range":"1 / Daily range"})
    corr = subset.corr()
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index,
                colorscale=[[0,CORAL],[.5,"#F7F8FB"],[1,BLUE]], zmid=0, zmin=-1, zmax=1,
                text=np.round(corr.values, 2), texttemplate="%{text:.2f}",
                colorbar=dict(title="Pearson r")))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return style_plot(fig, 350, legend=False)


def sector_box(df):
    fig = px.box(df, x="sector", y=Y, color="sector", points=False,
                 color_discrete_sequence=SECTOR_PALETTE,
                 labels={"sector":"Sector",Y:"Mean intraday range (%)"})
    fig.update_layout(showlegend=False)
    fig.update_xaxes(tickangle=-35)
    fig.update_yaxes(ticksuffix="%")
    return style_plot(fig, 445, legend=False)


def plot_residuals(model, name, color):
    fit = np.asarray(model.fittedvalues)
    resid = np.asarray(model.resid)
    fig = go.Figure(go.Scatter(x=fit, y=resid, mode="markers", name=name,
                        marker=dict(color=color, size=6, opacity=.50), hovertemplate="Fitted: %{x:.3f}<br>Residual: %{y:.3f}<extra></extra>"))
    fig.add_hline(y=0, line_dash="dash", line_color="#97A5BA")
    fig.update_xaxes(title=f"Fitted values ({name})")
    fig.update_yaxes(title="Residual")
    return style_plot(fig, 345, legend=False)


def qq_plot(model, color):
    theo, ordered = stats.probplot(np.asarray(model.resid), dist="norm", fit=False)
    fig = go.Figure(go.Scatter(x=theo, y=ordered, mode="markers", marker=dict(color=color, size=6, opacity=.5)))
    line_x = np.array([min(theo), max(theo)])
    slope, intercept, *_ = stats.linregress(theo, ordered)
    fig.add_trace(go.Scatter(x=line_x, y=intercept + slope * line_x, mode="lines",
                             line=dict(color="#73829A", dash="dash", width=2)))
    fig.update_xaxes(title="Theoretical normal quantiles")
    fig.update_yaxes(title="Observed residual quantiles")
    return style_plot(fig, 330, legend=False)


def coefficient_chart(model, title):
    c = weekday_coefficients(model)
    fig = go.Figure(go.Bar(x=c["Weekday"], y=c["Coefficient"],
                           marker_color=[TEAL if v<0 else BLUE for v in c["Coefficient"]],
                           customdata=c["p-value"], hovertemplate="%{x}<br>β = %{y:.5f}<br>p = %{customdata:.3f}<extra></extra>"))
    fig.add_hline(y=0, line_color="#9AA8BA")
    fig.update_yaxes(title=title)
    return style_plot(fig, 340, legend=False)


def rmse(actual, prediction):
    return float(np.sqrt(np.mean((np.asarray(actual)-np.asarray(prediction))**2)))


def forecast_plot(test, orig_pred, reciprocal_pred):
    plot_data = test.copy()
    plot_data["Original"] = orig_pred
    plot_data["Reciprocal"] = reciprocal_pred
    plot_data["Actual"] = plot_data[Y]
    df = plot_data.groupby("sector", observed=True)[["Actual","Original","Reciprocal"]].mean().reset_index()
    df = df.sort_values("Actual", ascending=False)
    fig = go.Figure()
    for label, color in [("Actual",NAVY),("Original",BLUE),("Reciprocal",TEAL)]:
        fig.add_trace(go.Bar(x=df.sector, y=df[label], name=label, marker_color=color,
                             hovertemplate="%{x}<br>%{y:.2f}%<extra></extra>"))
    fig.update_layout(barmode="group")
    fig.update_xaxes(tickangle=-35)
    fig.update_yaxes(title="2025 mean daily range (%)", ticksuffix="%")
    return style_plot(fig, 410)


st.sidebar.markdown('<div class="brand">MARKET / RANGE<br>RESEARCH</div><div class="brand-caption">S&P 500 · Multiple linear regression</div>', unsafe_allow_html=True)
PAGES = ["Overview", "Associations", "Original model", "Reciprocal model", "Diagnostics", "2025 predictions", "Conclusion"]
page = st.sidebar.radio("EXPLORE", PAGES)
st.sidebar.markdown('<div class="note">Training: 2001–2024<br>Testing: 2025<br>11 sectors · 5 weekdays<br><br>Two full models. No automatic variable selection.</div>', unsafe_allow_html=True)

try:
    data = load_data()
    training = data[data.year <= 2024].copy()
    testing = data[data.year == 2025].copy()
    original, reciprocal = fit_models(str(Path(__file__).parent / "sp500_working.csv"))
except (FileNotFoundError, ValueError) as exc:
    st.error(str(exc))
    st.info("Upload app.py, sp500_working.csv, and requirements.txt to the same GitHub branch.")
    st.stop()

sector_choices = sorted(training.sector.unique())

if page == "Overview":
    header("S&P 500 / RESEARCH PROJECT", "Does the weekday affect stock volatility? 📈",
           "Exploring how intraday stock-price ranges relate to weekday, market sector, year, and prior-year trading volume. Visual evidence first; regression analysis second.")
    a,b,c,d = st.columns(4)
    a.metric("Training observations", f"{len(training):,}", "2001–2024")
    b.metric("Market sectors", str(training.sector.nunique()), "S&P 500 groups")
    c.metric("Weekdays", str(training.weekday.nunique()), "Monday–Friday")
    d.metric("Held-out observations", str(len(testing)), "2025")
    section("Historical overview")
    a,b = st.columns([1.34, 1])
    with a:
        st.caption("Annual mean price range · training and 2025 holdout")
        st.plotly_chart(annual_chart(data), use_container_width=True)
    with b:
        st.caption("Sectors ranked by historical intraday range · 2001–2024")
        st.plotly_chart(sector_bars(training), use_container_width=True)
    section("The analysis in one sentence")
    a,b,c = st.columns(3)
    with a: card("Association", "Explore relationships and patterns visually across sectors, weekdays, year, and volume.")
    with b: card("Original model", "Model mean daily price range (%) with weekday × sector interactions and two numerical predictors.")
    with c: card("Reciprocal model", "Refit the same explanatory variables using 1 / daily price range as the response.")
    st.caption("Volatility here means intraday price range, 100 × (High − Low) / Open, not standard deviation of returns.")

elif page == "Associations":
    header("EXPLORE THE DATA", "What variables move together? 🔎",
           "Interactive visual comparisons show associations in the historical training data. These patterns do not establish causation.")
    with st.sidebar:
        st.markdown("---")
        st.caption("ASSOCIATION FILTERS")
        years = st.slider("Year range", 2001, 2024, (2001, 2024))
        sectors = st.multiselect("Sectors", sector_choices, default=sector_choices)
        days = st.multiselect("Weekdays", WEEKDAY_ORDER, default=WEEKDAY_ORDER)
    filtered = training[training.year.between(*years) & training.sector.isin(sectors) & training.weekday.isin(days)].copy()
    if filtered.empty:
        st.warning("No observations match those filters. Select at least one sector and weekday.")
        st.stop()
    a,b,c = st.columns(3)
    a.metric("Filtered rows", f"{len(filtered):,}")
    b.metric("Mean daily range", f"{filtered[Y].mean():.3f}%")
    c.metric("Mean lagged volume", f"{filtered[VOLUME].mean():.1f}M shares")
    section("Weekday and sector patterns")
    a,b = st.columns([1,1.2])
    with a:
        st.caption("Average intraday range by day")
        st.plotly_chart(weekday_bars(filtered), use_container_width=True)
    with b:
        st.caption("Sector × weekday association heatmap")
        st.plotly_chart(sector_weekday_heatmap(filtered), use_container_width=True)
    section("How do the sectors compare?")
    a,b = st.columns([1,1.4])
    with a:
        st.caption("Sector ranking")
        st.plotly_chart(sector_bars(filtered), use_container_width=True)
    with b:
        st.caption("Distribution of sector–weekday–year averages")
        st.plotly_chart(sector_box(filtered), use_container_width=True)
    section("Year and volume associations")
    options = [s for s in sector_choices if s in sectors]
    defaults = [s for s in ["Information Technology","Utilities","Energy"] if s in options]
    selected_lines = st.multiselect("Sectors to compare over time", options, default=(defaults or options[:3]), key="line_sectors")
    if selected_lines:
        st.plotly_chart(sector_lines(filtered, selected_lines), use_container_width=True)
    a,b = st.columns(2)
    with a:
        st.caption("Year versus mean price range · each point is a sector / weekday / year")
        st.plotly_chart(year_scatter(filtered), use_container_width=True)
    with b:
        st.caption("Lagged trading volume versus daily range")
        st.plotly_chart(volume_scatter(filtered, "sector"), use_container_width=True)
    section("Correlation matrix")
    a,b = st.columns([1.1,1])
    with a:
        st.plotly_chart(numeric_corr(filtered), use_container_width=True)
    with b:
        card("What does Pearson correlation mean?", "Values near +1 or −1 indicate stronger linear association. Values near zero indicate little linear association. Correlation does not prove causation.")
        st.caption("Pearson correlations across the numeric columns in the filtered data. Year and sector effects are not separated by this chart.")
        st.dataframe(filtered[[YEAR,VOLUME,Y]].corr().round(3), use_container_width=True)
    with st.expander("View the observations used in these graphs"):
        st.dataframe(filtered, use_container_width=True, hide_index=True)

elif page == "Original model":
    header("REGRESSION / MODEL 01", "Original multiple linear regression",
           "Predict average daily price range directly from weekday, sector, their interactions, year, and previous-year average daily volume.")
    st.latex(r"\widehat{Y}=\beta_0+\mathrm{Weekday}+\mathrm{Sector}+\mathrm{Weekday}\times\mathrm{Sector}+\beta_1\mathrm{Year}+\beta_2\mathrm{Volume}")
    info = model_stats(original)
    a,b,c,d = st.columns(4)
    a.metric("R²", f"{info['r2']:.3f}")
    b.metric("Adjusted R²", f"{info['adj']:.3f}")
    c.metric("Estimated coefficients", str(len(original.params)))
    d.metric("Training rows", str(int(original.nobs)))
    section("Which variables are associated with the response?")
    a,b = st.columns(2)
    with a:
        st.caption("Weekday coefficients · relative to Friday in Information Technology")
        st.plotly_chart(coefficient_chart(original, "Change in daily range (percentage points)"),use_container_width=True)
    with b:
        st.caption("Historical weekday averages · not adjusted for sector or year")
        st.plotly_chart(weekday_bars(training),use_container_width=True)
    tests = joint_tests(original, training, Y)
    p_int = tests["interaction"][1]
    p_week = tests["weekday_all"][1]
    card("Joint F-tests", f"Weekday × sector interaction: p = {p_int:.4g}. All weekday terms together (main effects + interactions): p = {p_week:.4g}. These are different questions from individual weekday coefficient tests.")
    section("Model coefficients")
    coef = pd.DataFrame({"Term":original.params.index,"Estimate":original.params.values,"p-value":original.pvalues.values})
    with st.expander("Show all 57 fitted coefficients"):
        st.dataframe(coef.style.format({"Estimate":"{:.5f}","p-value":"{:.4g}"}), use_container_width=True, hide_index=True)
    card("How to interpret", "With interactions included, the weekday coefficients compare weekdays to Friday within Information Technology. A sector coefficient compares that sector to Information Technology on Friday. These are conditional comparisons, not overall weekday differences.")

elif page == "Reciprocal model":
    header("REGRESSION / MODEL 02", "Reciprocal-transformed regression",
           "Use the exact same explanatory variables and interaction terms as the original model; only the response changes to 1 / daily price range.")
    st.latex(r"Y^*=\frac{1}{Y},\qquad \widehat{Y^*}=\beta_0+\mathrm{Weekday}+\mathrm{Sector}+\mathrm{Weekday}\times\mathrm{Sector}+\beta_1\mathrm{Year}+\beta_2\mathrm{Volume}")
    info = model_stats(reciprocal)
    a,b,c,d = st.columns(4)
    a.metric("R² (reciprocal scale)", f"{info['r2']:.3f}")
    b.metric("Adjusted R²", f"{info['adj']:.3f}")
    c.metric("Estimated coefficients", str(len(reciprocal.params)))
    d.metric("Shapiro–Wilk W", f"{info['shapiro_w']:.4f}")
    section("Weekday associations on the reciprocal scale")
    a,b = st.columns(2)
    with a:
        st.caption("Weekday coefficients · relative to Friday in Information Technology")
        st.plotly_chart(coefficient_chart(reciprocal, "Change in 1 / daily range"),use_container_width=True)
    with b:
        st.caption("Sector–weekday raw averages · original percentage scale")
        st.plotly_chart(sector_weekday_heatmap(training),use_container_width=True)
    tests = joint_tests(reciprocal, training, "inverse_range")
    card("Joint F-tests", f"Weekday × sector interaction: p = {tests['interaction'][1]:.4g}. All weekday terms together: p = {tests['weekday_all'][1]:.4g}. Individual weekday p-values in the full reciprocal model are not significant; don't confuse them with results from a reduced model.")
    section("All fitted coefficients")
    coef = pd.DataFrame({"Term":reciprocal.params.index,"Estimate":reciprocal.params.values,"p-value":reciprocal.pvalues.values})
    with st.expander("Show all 57 fitted coefficients"):
        st.dataframe(coef.style.format({"Estimate":"{:.6f}","p-value":"{:.4g}"}), use_container_width=True, hide_index=True)
    card("Why the sign changes", "A negative coefficient on 1 / range generally corresponds to a larger predicted original range if fitted reciprocal values stay positive. R² values from the two models use different response scales and cannot be compared as if they measured the same outcome.")

elif page == "Diagnostics":
    header("MODEL CHECKS", "Which model fits the assumptions better?",
           "Visualize residual patterns, normality, and unequal variance. These checks help us judge the regression, not just its p-values.")
    old = model_stats(original)
    new = model_stats(reciprocal)
    table = pd.DataFrame({
      "Metric":["R² (different scales)","Shapiro–Wilk W", "Shapiro p-value", "Breusch–Pagan p-value (fitted-value test)"],
      "Original":[f"{old['r2']:.4f}",f"{old['shapiro_w']:.4f}",f"{old['shapiro_p']:.3g}",f"{old['bp_p']:.3g}"],
      "Reciprocal":[f"{new['r2']:.4f}",f"{new['shapiro_w']:.4f}",f"{new['shapiro_p']:.3g}",f"{new['bp_p']:.3g}"],
    })
    st.dataframe(table, use_container_width=True, hide_index=True)
    section("Residual versus fitted")
    a,b = st.columns(2)
    with a:
        st.caption("Original model residuals")
        st.plotly_chart(plot_residuals(original,"daily range",BLUE),use_container_width=True)
    with b:
        st.caption("Reciprocal model residuals")
        st.plotly_chart(plot_residuals(reciprocal,"1 / range",TEAL),use_container_width=True)
    section("Normal Q–Q plots")
    a,b = st.columns(2)
    with a:
        st.caption("Original model")
        st.plotly_chart(qq_plot(original,BLUE),use_container_width=True)
    with b:
        st.caption("Reciprocal model")
        st.plotly_chart(qq_plot(reciprocal,TEAL),use_container_width=True)
    card("What to say", "The reciprocal response moves residuals closer to normality (Shapiro–Wilk W closer to 1), but formal tests still detect non-normality. Check the Breusch–Pagan p-values for both models. Repeated measurements across the same years and sectors may also violate error independence.")

elif page == "2025 predictions":
    header("OUT-OF-SAMPLE CHECK", "How well do the models predict 2025?",
           "Both models were estimated using 2001–2024 only. Reciprocal predictions are converted back by taking 1 / predicted reciprocal value.")
    if testing.empty:
        st.warning("No 2025 observations were found.")
        st.stop()
    pred_orig = np.asarray(original.predict(testing))
    pred_inverse = np.asarray(reciprocal.predict(testing))
    if np.any(pred_inverse <= 0):
        st.error("Some reciprocal predictions are not positive and cannot safely be inverted.")
        st.stop()
    pred_rec = 1 / pred_inverse
    err_orig = rmse(testing[Y],pred_orig)
    err_rec = rmse(testing[Y],pred_rec)
    a,b,c = st.columns(3)
    a.metric("Original model RMSE", f"{err_orig:.4f}", "percentage points")
    b.metric("Reciprocal model RMSE", f"{err_rec:.4f}", "percentage points")
    c.metric("2025 mean actual range", f"{testing[Y].mean():.3f}%")
    section("What happened across the 11 sectors?")
    st.plotly_chart(forecast_plot(testing,pred_orig,pred_rec),use_container_width=True)
    section("Actual versus predicted")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=testing[Y], y=pred_orig, mode="markers", name="Original",marker=dict(color=BLUE,size=8,opacity=.65)))
    fig.add_trace(go.Scatter(x=testing[Y], y=pred_rec, mode="markers", name="Reciprocal",marker=dict(color=TEAL,size=8,opacity=.65)))
    lo = min(testing[Y].min(),pred_orig.min(),pred_rec.min())
    hi = max(testing[Y].max(),pred_orig.max(),pred_rec.max())
    fig.add_trace(go.Scatter(x=[lo,hi],y=[lo,hi],name="Perfect prediction",mode="lines",line=dict(color=NAVY,dash="dash")))
    fig.update_xaxes(title="Actual 2025 range (%)", ticksuffix="%")
    fig.update_yaxes(title="Predicted 2025 range (%)", ticksuffix="%")
    st.plotly_chart(style_plot(fig,420),use_container_width=True)
    with st.expander("Explore 2025 individual predictions"):
        values = testing[["sector","weekday",Y]].copy()
        values["Original prediction"] = pred_orig
        values["Reciprocal prediction"] = pred_rec
        st.dataframe(values, use_container_width=True, hide_index=True)
    card("Prediction caveat", "The reciprocal model uses simple 1 / fitted-value back-transformation, which can introduce bias. Since 2025 has already been examined while developing the analysis, treat this comparison as exploratory rather than completely untouched validation.")

elif page == "Conclusion":
    header("PRESENTATION / TAKEAWAYS", "What did we learn?",
           "Our goal was to test whether intraday price ranges differ by weekday, and whether that weekday pattern differs across S&P 500 sectors.")
    a,b,c = st.columns(3)
    with a: card("Sectors differ", "Descriptive charts and the regression indicate sizeable associations between industry sector and intraday price range.")
    with b: card("Weekday effects are weak", "In the full models, individual weekday contrasts are not significant for the reference sector, and weekday × sector interactions show little evidence of improvement.")
    with c: card("Transformation helps shape", "The reciprocal model substantially improves residual normality, but it does not guarantee superior 2025 predictions.")
    section("Bring the story back to the data")
    a,b = st.columns(2)
    with a:
        st.caption("Sector differences")
        st.plotly_chart(sector_bars(training),use_container_width=True)
    with b:
        st.caption("Weekday comparisons")
        st.plotly_chart(weekday_bars(training),use_container_width=True)
    card("Limitations", "Intraday price range is a volatility proxy, not returns standard deviation. Residual tests may reject key assumptions, and the data repeatedly measure sectors and years. Ordinary regression p-values may be overconfident if errors are dependent or heteroskedastic.")
    card("Next step", "For stronger inference, examine year/sector dependence and use appropriate robust uncertainty estimates. For stronger forecasts, validate models across several earlier rolling test years.")

st.markdown('<div class="note" style="border-top:1px solid #DDE4EC; padding-top:15px; margin-top:25px;">S&P 500 Intraday Range Study  ·  2001–2024 training / 2025 holdout  ·  Original + Reciprocal full regression</div>',unsafe_allow_html=True)
