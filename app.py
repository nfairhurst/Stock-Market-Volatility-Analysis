import streamlit as st

st.set_page_config(
    page_title="S&P 500 Volatility Project",
    page_icon="📈",
    layout="wide",
)

st.title("📈 S&P 500 Volatility Analysis")
st.caption("Multiple Linear Regression Project | 2001–2025")

st.sidebar.title("Presentation")
page = st.sidebar.radio(
    "Choose a section",
    ["Overview", "Data", "Models", "Results", "Diagnostics", "Conclusion"],
)

if page == "Overview":
    st.header("Research Question")
    st.write("Are certain weekdays more volatile, and do weekday patterns differ by S&P 500 sector?")
    st.info("Add a short introduction and why this question matters.")

elif page == "Data":
    st.header("About the Data")
    st.write("Source: S&P 500 stock price data")
    st.write("Training period: 2001–2024 | Test period: 2025")
    st.info("Add a chart, dataset description, or sample table here.")

elif page == "Models":
    st.header("Regression Models")
    st.subheader("Original Model")
    st.write("Average daily price range (%) as the response variable.")
    st.subheader("Reciprocal Model")
    st.latex(r"Y_{\mathrm{new}} = \frac{1}{\mathrm{Average\ Daily\ Price\ Range\ (\%)}}")
    st.info("Add model equations and explain variable selection here.")

elif page == "Results":
    st.header("Main Results")
    st.info("Add coefficient tables, weekday comparisons, and model results here.")
    left, right = st.columns(2)
    with left:
        st.subheader("Original Model")
        st.write("Add your key results.")
    with right:
        st.subheader("Reciprocal Model")
        st.write("Add your key results.")

elif page == "Diagnostics":
    st.header("Model Diagnostics")
    st.write("Residual plots, normality tests, and constant variance tests.")
    st.info("Add diagnostic charts and test results here.")

elif page == "Conclusion":
    st.header("Conclusion")
    st.info("Add your findings, limitations, and future research here.")

st.divider()
st.caption("S&P 500 Multiple Linear Regression Presentation")
