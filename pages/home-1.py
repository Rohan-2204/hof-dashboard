import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from streamlit_extras.metric_cards import style_metric_cards

from utils.utils import (
    clean_data,
    add_status_features,
    calculate_kpi_df,
    calculate_heart_health_risk,
    plot_australia_risk_map_with_toggle,
    plot_cvd_risk_pie_chart,
)

# =============================================================================
# 1. Page Configuration & Constants
# =============================================================================

st.set_page_config(page_title="Home Page", layout="wide")

DATASET_CSV_URL = (
    "https://docs.google.com/spreadsheets/d/1rdfUUo-19JxreZzbKiIRDSkP67jTTAiW/"
    "export?format=csv&gid=1524552419"
)

SUMMARY_CSV_URL = (
    "https://docs.google.com/spreadsheets/d/1rdfUUo-19JxreZzbKiIRDSkP67jTTAiW/"
    "export?format=csv&gid=1964310496"
)

POA_GEOJSON_PATH = "data/raw/POA_2021_AUST_GDA2020.geojson"
LGA_GEOJSON_PATH = "data/raw/LGA_2025_AUST_GDA2020.geojson"
POA_TO_LGA_CSV_PATH = "data/raw/CG_POA_2021_LGA_2021.csv"

RISK_STATUS_DICT = {
    "cholesterol": ["Elevated", "High"],
    "systolic": ["Elevated", "HP Stage 1", "HP Stage 2"],
    "diastolic": ["HP Stage 1", "HP Stage 2"],
    "blood_sugar": ["Elevated", "High"],
}

CVD_CATEGORY_ORDER = [
    "Low (<5%)",
    "Intermediate (5% to <10%)",
    "High (>=10%)",
]

CVD_CATEGORY_COLORS = {
    "Low (<5%)": "#2E8B57",
    "Intermediate (5% to <10%)": "#F4A261",
    "High (>=10%)": "#E63946",
}

FILTER_GROUPS =  {
        "Demographics": {
            "columns": [
                "year",
                "age_group",
                'self_identify',
                'event_code',
                "ethnic_background",
                "state",
            ],
            "aliases": [
                "Test Year",
                "Age Group",
                'Gender',
                'Zip Code',
                "Ethnicity",
                "State",
            ],
        },

        "Medical History": {
            "columns": [
                "father_or_brother_with_a_history_of_heart_disease_under_55",
                "mum_or_sister_with_a_history_of_heart_disease_under_65",
                "smoking",
                "vaping",
            ],
            "aliases": [
                "Family Heart History (Male <55)",
                "Family Heart History (Female <65)",
                "Smoking",
                "Vaping",
            ],
        },

        "Test Day": {
            "columns": [
                "fasted",
            ],
            "aliases": [
                "Fasted",
            ],
        },
    }



if "initialized" not in st.session_state:
    st.session_state.update(
        {
            "initialized": True,
            "master_df": None,
            "summary_df": None,
            "status_filled_df": None,
            "close_dialog": False,
        }
    )


# =============================================================================
# 2. Cached Data Processing & Chart Builders
# =============================================================================

@st.cache_data(show_spinner="Cleaning and enriching screening dataset...")
def process_screening_data(raw_df: pd.DataFrame, raw_summary_df: pd.DataFrame) -> pd.DataFrame:
    """Cleans raw dataset, attaches clinical status tiers, parses dates, and maps age groups."""
    cleaned_data = clean_data(raw_df)
    summary = raw_summary_df.copy()
    summary.columns = [col.lower() for col in summary.columns]

    df = add_status_features(summary_df=summary, df=cleaned_data)

    df["date"] = pd.to_datetime(
        df["date"].replace("unknown", pd.NA),
        format="%d/%m/%Y",
        errors="coerce",
    )
    df["year"] = df["date"].dt.year.fillna(2023).astype(int)
    df["blood_pressure_known"] = df["blood_pressure_known"].astype(str).str.lower().str.strip()
    df["ever_had_high_cholesterol"] = df["ever_had_high_cholesterol"].astype(str).str.lower().str.strip()

    df = pd.merge(
        df,
        summary[["age", "age group"]].dropna(),
        on="age",
        how="left",
    ).rename(columns={"age group": "age_group"})

    df["age_group"] = df["age_group"].fillna("unknown")
    return df


@st.cache_data(show_spinner=False)
def cached_cvd_risk(df: pd.DataFrame) -> pd.DataFrame:
    """Caches 5-year Australian CVD risk calculation for the active filtered cohort."""
    return calculate_heart_health_risk(df)


@st.cache_data(show_spinner="Generating regional risk map...")
def cached_australia_map(df: pd.DataFrame) -> go.Figure:
    """Caches choropleth figure generation with LGA/Postcode toggle."""
    map_df = df.copy()
    map_df["is_risk"] = np.where(map_df["refer_to_gp"].eq("yes"), 1, 0)
    return plot_australia_risk_map_with_toggle(
        data=map_df,
        zipcode_col="event_code",
        target_col="is_risk",
        poa_geojson_path=POA_GEOJSON_PATH,
        lga_geojson_path=LGA_GEOJSON_PATH,
        poa_to_lga_csv=POA_TO_LGA_CSV_PATH,
        agg_func="sum",
        colorbar_title="CVD Risk Number",
    )


# =============================================================================
# 3. Data Ingestion Dialog
# =============================================================================

@st.dialog("Feed your dataset to the app", width="small")
def data_ingestion():
    tab_upload, tab_gsheets = st.tabs(["Connect Data by File Upload", "Connect Data via Google Sheets"])
    inp_file = None
    summary_file = None

    with tab_upload:
        uploaded_csv = st.file_uploader("Upload Dataset", type="csv", key="master_uploader")
        if uploaded_csv is not None:
            inp_file = pd.read_csv(uploaded_csv)

        summary_file = st.file_uploader("Upload Summary Range Values", type="csv", key="summary_uploader")
    
    with tab_gsheets:
        if st.button("Get Data", type="secondary", use_container_width=True, key="gsheet-data-button"):
            inp_file = pd.read_csv(DATASET_CSV_URL)

        if st.button("Get Summary", type="secondary", use_container_width=True, key="summary-data-button"):


            summary_file = pd.read_csv(SUMMARY_CSV_URL)


    if inp_file is not None:
        st.session_state.master_df = inp_file.copy()
        st.success("Dataset read. Proceed with summary range values.")

    if summary_file is not None:
        st.session_state.summary_df = summary_file.copy() # type: ignore
        st.success("Summary Range Values read. Click Proceed.")
        

    if st.session_state.master_df is not None and st.session_state.summary_df is not None:
        if st.button("Proceed", type="primary", use_container_width=True):
            st.session_state.status_filled_df = None
            st.session_state.close_dialog = True
            st.rerun()


# =============================================================================
# 4. UI Section Renderers & Interactive Fragments
# =============================================================================

def render_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Renders sidebar/expander multiselect filters and returns the filtered dataframe."""
    with st.expander("Data Filters", expanded=False):
        st.markdown("### Filter Data")
        group_cols = st.columns([2, 2, 1])

        for group_col, (group_name, group) in zip(group_cols, FILTER_GROUPS.items()):
            with group_col:
                st.markdown(f"**{group_name}**")
                cols_list = group["columns"]
                aliases_list = group["aliases"]

                for i in range(0, len(cols_list), 2):
                    pair_cols = st.columns(2)
                    for f_col, data_col, alias in zip(pair_cols, cols_list[i:i + 2], aliases_list[i:i + 2]):
                        options = sorted(df[data_col].unique().tolist())
                        with f_col:
                            st.multiselect(
                                alias,
                                options=options,
                                default=options,
                                key=f"filter_{data_col}",
                            )

    filtered = df
    for group in FILTER_GROUPS.values():
        for col in group["columns"]:
            selected = st.session_state.get(f"filter_{col}", [])
            if selected:
                filtered = filtered[filtered[col].isin(selected)]

    return filtered.reset_index(drop=True)


def render_executive_overview(filtered_df: pd.DataFrame, kpi_df: pd.DataFrame):
    """Renders top-level population metrics and overall high-risk gauge."""
    total_tested = len(filtered_df)
    status_cols = ["status_total_chol", "status_sys", "status_dia", "status_blood_sugar"]

    if all(col in filtered_df.columns for col in status_cols) and total_tested > 0:
        high_risk_mask = (
            filtered_df["status_total_chol"].isin(RISK_STATUS_DICT["cholesterol"])
            | filtered_df["status_sys"].isin(RISK_STATUS_DICT["systolic"])
            | filtered_df["status_dia"].isin(RISK_STATUS_DICT["diastolic"])
            | filtered_df["status_blood_sugar"].isin(RISK_STATUS_DICT["blood_sugar"])
        )
        overall_high_risk_pct = (high_risk_mask.sum() / total_tested) * 100
    else:
        overall_high_risk_pct = 0.0

    st.markdown("# Executive Population Overview")
    metrics_col, gauge_col = st.columns([2, 3])

    with metrics_col:
        m1, m2 = st.columns(2)
        with m1:
            st.metric(
                label="Total People Tested",
                value=f"{total_tested:,}",
                help="Total individuals matching the selected filter criteria.",
            )
            avg_age = filtered_df["age"].mean() if "age" in filtered_df.columns and total_tested > 0 else 0
            st.metric(
                label="Average Cohort Age",
                value=f"{avg_age:.1f} yrs" if avg_age > 0 else "N/A",
                help="Mean age of individuals within the active filter selection.",
            )

        with m2:
            states_count = filtered_df["state"].nunique() if "state" in filtered_df.columns else 0
            st.metric(
                label="States / Regions Represented",
                value=f"{states_count}",
                help="Number of geographic states/regions included in current filter selection.",
            )
            high_chol_pct = (
                kpi_df["refer_to_gp_given_high_cholesterol_%"].iloc[0]
                if "refer_to_gp_given_high_cholesterol_%" in kpi_df.columns
                else np.nan
            )
            st.metric(
                label="High Cholesterol GP Referral",
                value=f"{high_chol_pct:.1f}%" if pd.notna(high_chol_pct) else "N/A",
                help="Percentage of cohort with high/elevated cholesterol advised to visit a GP.",
            )

    with gauge_col:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=overall_high_risk_pct,
                number={"suffix": "%", "valueformat": ".1f"},
                title={"text": "Overall High Risk %", "font": {"size": 16, "weight": "bold"}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#4B5563"},
                    "bar": {"color": "#1F2937"},
                    "bgcolor": "white",
                    "borderwidth": 1,
                    "bordercolor": "#E5E7EB",
                    "steps": [
                        {"range": [0, 15], "color": "#D1FAE5"},
                        {"range": [15, 30], "color": "#FEF3C7"},
                        {"range": [30, 100], "color": "#FEE2E2"},
                    ],
                    "threshold": {
                        "line": {"color": "#DC2626", "width": 3},
                        "thickness": 0.75,
                        "value": overall_high_risk_pct,
                    },
                },
            )
        )
        fig_gauge.update_layout(height=220, margin=dict(l=20, r=20, t=50, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)


@st.fragment
def render_gp_referrals_tab(filtered_df: pd.DataFrame, kpi_df: pd.DataFrame):
    """Isolated fragment so toggling between Numbers and Map does not rerun the whole page."""
    header_col, _, mode_col = st.columns([2, 1, 1])
    with header_col:
        st.markdown("### GP Referral Outcomes")
    with mode_col:
        mode_chooser = st.radio(
            "Show Data Using:",
            options=["Numbers", "Map"],
            horizontal=True,
            key="map-to-numbers-radio",
        )

    if mode_chooser == "Numbers":
        referral_metrics = [
            ("refer_to_gp_given_high_cholesterol_%", "High Cholesterol → GP", "Elevated/high cholesterol GP referral rate."),
            ("refer_to_gp_given_high_bp_%", "High BP → GP", "Elevated/high blood pressure GP referral rate."),
            ("refer_to_gp_given_high_blood_sugar_%", "High Blood Sugar → GP", "Elevated/high blood sugar GP referral rate."),
            ("refer_to_gp_given_any_medication_%", "Any Ongoing Medications → GP", "Individuals taking relevant medication referred to GP."),
        ]

        metric_cols = st.columns(4)
        for col, (metric_key, label, tooltip) in zip(metric_cols, referral_metrics):
            with col:
                val = kpi_df[metric_key].iloc[0] if metric_key in kpi_df.columns else np.nan
                st.metric(label, f"{val:.1f}%" if pd.notna(val) else "N/A", help=tooltip)

        breakdowns = [
            ("status_total_chol", "Cholesterol Status"),
            ("status_sys", "Systolic Blood Pressure Status"),
            ("status_dia", "Diastolic Blood Pressure Status"),
            ("status_blood_sugar", "Blood Sugar Status"),
        ]

        breakdown_cols = st.columns(len(breakdowns))
        for col_container, (col_name, display_label) in zip(breakdown_cols, breakdowns):
            with col_container:
                summary_tbl = (
                    filtered_df.groupby(col_name)
                    .size()
                    .reset_index(name="Count")
                    .assign(**{"% Referral to GP": lambda x: (x["Count"] / x["Count"].sum() * 100).round(1)})
                    .drop(columns="Count")
                    .rename(columns={col_name: display_label})
                    .rename(columns={"Percentage": "% Referrals to GP" })
                )
                st.dataframe(summary_tbl, hide_index=True, use_container_width=True)
    else:
        fig_map = cached_australia_map(filtered_df)
        with st.container(height=600, border=True):
            st.plotly_chart(fig_map, height=550, use_container_width=True)

            


@st.fragment
def render_cvd_model_tab(filtered_df: pd.DataFrame):
    """Isolated fragment for 2023 Australian CVD risk stratification pie charts."""
    risk_prob_df = cached_cvd_risk(filtered_df)

    guideline_eligible_mask = (
        (risk_prob_df["diabetes"].eq("yes") & risk_prob_df["age"].between(35, 79))
        | (
            risk_prob_df["first_nation__aboriginal_or_tores_strait_islander"].eq("yes")
            & risk_prob_df["age"].between(30, 79)
        )
        | risk_prob_df["age"].between(45, 79)
    )

    col_all, col_eligible = st.columns(2)

    with col_all:
        pie_all = plot_cvd_risk_pie_chart(
            risk_prob_df,
            color_order=CVD_CATEGORY_COLORS,
            category_order=CVD_CATEGORY_ORDER,
        )
        st.plotly_chart(pie_all, use_container_width=True, key="pie_chart_cvd_risk_complete_data")

    with col_eligible:
        pie_eligible = plot_cvd_risk_pie_chart(
            df=risk_prob_df.loc[guideline_eligible_mask],
            color_order=CVD_CATEGORY_COLORS,
            category_order=CVD_CATEGORY_ORDER,
        )
        st.plotly_chart(pie_eligible, use_container_width=True, key="restricted_pie_chart_cvd_risk")


@st.fragment
def render_risk_relationships_tab(filtered_df: pd.DataFrame, kpi_df: pd.DataFrame):
    """Isolated fragment so changing the relationship selector updates only the bar chart."""
    st.info(
        f"**Risk Factor Co-occurrence:** Conditional risk probabilities for **{len(filtered_df):,}** "
        "participants across metabolic and cardiovascular metrics."
    )
    st.markdown("### Risk Relationships")

    relationship_map = {
        "High Cholesterol | Blood Sugar History": "high_cholesterol_given_blood_sugar_history",
        "High Cholesterol | High BP": "high_cholesterol_given_high_bp",
        "High BP | Cholesterol History": "high_bp_given_high_cholesterol_history",
        "High Blood Sugar | Cholesterol History": "high_sugar_given_high_cholesterol_history",
        "High BP | Blood Sugar History": "high_bp_given_high_sugar_history",
        "High Blood Sugar | BP History": "high_sugar_given_bp_history",
    }

    relationships = list(relationship_map.keys())
    percentages = [float(kpi_df[col].iloc[0]) for col in relationship_map.values()]

    select_col, chart_col = st.columns([1, 2])
    with select_col:
        selected_rel = st.selectbox(
            "Select relationship",
            options=relationships,
            key="relationship_selector",
        )

    selected_idx = relationships.index(selected_rel)
    max_pct = max(percentages) if percentages else 100

    fig_bar = go.Figure(
        go.Bar(
            x=percentages,
            y=relationships,
            orientation="h",
            text=[f"{p:.1f}%" for p in percentages],
            textposition="outside",
            marker_color=[
                "#2563EB" if i == selected_idx else "#D1D5DB"
                for i in range(len(relationships))
            ],
            hovertemplate="<b>%{y}</b><br>Percentage: %{x:.1f}%<extra></extra>",
        )
    )
    fig_bar.update_layout(
        xaxis=dict(title="Percentage (%)", range=[0, min(100, max_pct * 1.15)], showgrid=False),
        yaxis=dict(title=None, showgrid=False, autorange="reversed"),
        showlegend=False,
        height=400,
        margin=dict(l=20, r=60, t=20, b=20),
    )

    with chart_col:
        st.plotly_chart(fig_bar, use_container_width=True)


# =============================================================================
# 5. Main App Execution Flow
# =============================================================================

if not st.session_state.get("close_dialog", False):
    data_ingestion()

if st.session_state.master_df is not None and st.session_state.summary_df is not None:
    if st.session_state.status_filled_df is None:
        st.session_state.status_filled_df = process_screening_data(
            st.session_state.master_df,
            st.session_state.summary_df,
        )

    status_filled_df = st.session_state.status_filled_df
    filtered_df = render_filters(status_filled_df)
    kpi_df = calculate_kpi_df(filtered_df, RISK_STATUS_DICT)

    render_executive_overview(filtered_df, kpi_df)

    tab_referral, tab_medication, tab_relationships = st.tabs(
        ["GP Referrals", "CVD Model Insights", "Risk Relationships"]
    )

    with tab_referral:
        render_gp_referrals_tab(filtered_df, kpi_df)

    with tab_medication:
        render_cvd_model_tab(filtered_df)

    with tab_relationships:
        render_risk_relationships_tab(filtered_df, kpi_df)

    style_metric_cards(
        background_color="#bf3031",
        border_radius_px=10,
        border_size_px=3,
        border_left_color = "white",
        box_shadow = True,
    )