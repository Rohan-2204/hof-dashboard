
from dataclasses import dataclass
import pandas as pd
import numpy as np
import streamlit as st
import geopandas as gpd
import plotly.graph_objects as go
import plotly.express as px

def standardize_columns(df):
    """Standardize column names."""
    df = df.copy()

    df.columns = (
        df.columns
        .str.lower()
        .str.strip()
        .str.replace(" ", "_")
        .str.replace("-", "_")
    )



    return df


def clean_age(df):
    """Clean age and convert to numeric."""
    df = df.copy()

    df["age"] = (
        df["age"]
        .replace("Male", np.nan)
        .pipe(pd.to_numeric, errors="coerce")
    )

    return df


def clean_categorical_columns(df):
    """Clean and standardize categorical columns."""

    categorical_cols = df.select_dtypes(include=['string', 'object']).columns
    # df = df[categorical_cols].copy()

    replacements = {

        'self_identify' : {
            'male': 'male',
            'm': 'male',
            'female': 'female',
            'f': 'female',
            'non-binary': 'unknown',
            'n': 'unknown',
            'unknown': 'unknown'
        },

        "cholesterol_result_high": {
            "cholesterol result high": "yes",
            "": np.nan,
        },

        "client": {
            "Heartbeat of Football": "HOF",
            "Heartbeat of Sport": "HOS",
            "Heartbeat of football": "HOF",
        },

        "diabetes_medication": {
            "np": "no",
        },

        "email_consent": {
            "email consent": "yes",
        },

        "fasted": {
            "y": "yes",
            "n": "no",
        },

        "have_you_been_tested_by_hhc_before": {
            "male": np.nan,
        },

        "ever_had_high_blood_pressure": {
            "don't know": np.nan,
        },

        "mum_or_sister_with_a_history_of_heart_disease_under_65": {
            "don't know": np.nan,
            "don’t know": np.nan,
        },

        "history_of_high_blood_sugar": {
            "n": "no",
            "do": "no",
            "type 1": "yes",
            "don't know": np.nan,
            "don’t know": np.nan,
        },

        "first_nation__aboriginal_or_tores_strait_islander": {
            "yes": "yes",
            "yes - aboriginal": "yes",
            "yes - torres strait islander": "yes",
            "yes - both aboriginal and torres strait islander": "yes",
            "no": "no",
            "mo": "no",
            "np": "no",
            "aboriginal": "yes",
            "i do not wish to provide this information": np.nan,
            "": np.nan,
        },
    }

    for col, mapping in replacements.items():

        if col not in df.columns:
            continue

        df[col] = (
            df[col]
            .astype("string")
            .str.strip()
            .str.lower()
            .str.replace("’", "'", regex=False)
            .replace(mapping)
        )

    # Family history quote normalisation
    if "family_history_of_cardiovascular_disease" in df.columns:
        df["family_history_of_cardiovascular_disease"] = (
            df["family_history_of_cardiovascular_disease"]
            .astype("string")
            .str.lower()
            .str.strip()
            .str.replace('"', "'", regex=False)
        )

    # Client needs original case for HOF/HOS
    if "client" in df.columns:
        df["client"] = (
            df["client"]
            .str.strip()
            .replace({
                "Heartbeat of Football": "HOF",
                "Heartbeat of Sport": "HOS",
                "Heartbeat of football": "HOF",
            })
        )


    if 'event_code' in df.columns:
        df['event_code'] = (
            pd.to_numeric(
                df['event_code'].astype(str).str.replace(',', '', regex=False),
                errors='coerce'
            ).astype('Int64')
        )

    df['vaping'] = np.where(
        df['vaping_or_smoking'].str.lower().str.contains('vaping'),
        'yes', 
        'no' 
    )
    df['smoking'] = np.where(
        df['vaping_or_smoking'].str.lower().str.contains('smoking'),
        'yes', 
        'no' 
    )




    return df


def clean_numeric_columns(df):
    """Convert known numeric columns to numeric."""
    df = df.copy()

    numeric_columns = df.select_dtypes(include=['int', 'float']).columns

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def clean_data(df):
    """Run the complete data-cleaning pipeline."""
    df = standardize_columns(df)
    
    df = clean_age(df)
    
    df = clean_categorical_columns(df)
    
    df = clean_numeric_columns(df)
    

    return df



# ================================
# Status Feature Addition
# ================================



def extract_range_bounds(value):
    """Convert a range string into lower and upper bounds."""

    if pd.isna(value):
        return np.nan, np.nan

    value = str(value).strip().lower()

    if value in ["n/a", "na", "nan", "unknown", ""]:
        return np.nan, np.nan

    if value.startswith("<"):
        return np.nan, float(value[1:].strip())

    if value.startswith(">"):
        return float(value[1:].strip()), np.nan

    if "-" in value:
        low, high = value.split("-", 1)
        return float(low.strip()), float(high.strip())

    try:
        value = float(value)
        return value, value

    except ValueError:
        return np.nan, np.nan


def create_range_table(summary_df):
    """Convert summary range/status columns into a normalized range table."""

    summary_df = summary_df.copy()

    summary_df.columns = summary_df.columns.str.lower().str.strip()

    range_cols = [
        col for col in summary_df.columns
        if col.startswith("range")
    ]

    status_cols = [
        col for col in summary_df.columns
        if col.startswith("status")
    ]

    result = pd.DataFrame()

    for col in range_cols:

        prefix = col.replace("range_", "").lower()

        bounds = summary_df[col].apply(extract_range_bounds)

        result[f"{prefix}_low"] = bounds.str[0]
        result[f"{prefix}_high"] = bounds.str[1]

    for col in status_cols:

        prefix = col.replace("status_", "").lower()

        result[f"status_{prefix}"] = summary_df[col]

    return result.drop_duplicates().reset_index(drop=True)


def check_numeric_columns(df, columns):
    """
    Check that feature columns are numeric.
    Returns a dictionary containing invalid values.
    """

    issues = {}

    for col in columns:

        if col not in df.columns:
            issues[col] = "Column missing"
            continue

        invalid = df.loc[
            df[col].notna() &
            pd.to_numeric(df[col], errors="coerce").isna(),
            col
        ].unique()

        if len(invalid):
            issues[col] = invalid.tolist()

    return issues


def check_string_columns(df, columns):
    """
    Check that string columns contain valid string values.
    """

    issues = {}

    for col in columns:

        if col not in df.columns:
            issues[col] = "Column missing"
            continue

        invalid = df.loc[
            df[col].notna() &
            ~df[col].map(lambda x: isinstance(x, str)),
            col
        ].unique()

        if len(invalid):
            issues[col] = invalid.tolist()

    return issues


def map_status(df, ranges, value, low, high, status):

    values = pd.to_numeric(df[value], errors="coerce")

    def get_status(x):

        if pd.isna(x):
            return np.nan

        mask = (
            (ranges[low].isna() | (x >= ranges[low])) &
            (ranges[high].isna() | (x < ranges[high]))
        )

        matches = ranges.loc[mask, status]

        return matches.iloc[0] if not matches.empty else np.nan

    return values.apply(get_status)



def add_status_features(summary_df, df):
    """
    Add health-status features to the cleaned main dataframe.

    Parameters
    ----------
    summary_df : pd.DataFrame
        Range/status reference dataframe.

    df : pd.DataFrame
        Cleaned main dataframe.
    """

    df = df.copy()

    status_cols =[ cols for cols in df.columns if cols.startswith('status')]

    if status_cols:
        return df
    

    ranges = create_range_table(summary_df)

    # --------------------------------
    # Numeric feature checks
    # --------------------------------


    numeric_columns = df.select_dtypes(include = 'float').columns
    df[numeric_columns] = df[numeric_columns].fillna(np.nan)

    string_columns = df.select_dtypes(include=['object', 'string']).columns
    df[string_columns] = df[string_columns].apply(lambda x: x.str.lower().str.strip()).fillna("unknown")

    numeric_issues = check_numeric_columns(
        df,
        numeric_columns
    )

    if numeric_issues:
        print("Numeric column issues:")
        print(numeric_issues)

    # --------------------------------
    # String feature checks
    # --------------------------------


    string_issues = check_string_columns(
        df,
        string_columns
    )

    if string_issues:
        print("String column issues:")
        print(string_issues)

    # --------------------------------
    # Standardise measurement names
    # --------------------------------

    rename = {
        "blood_sugar_result": "blood_sugar",
        "systolic": "sys",
        "diastolic": "dia",
        "total_cholesterol": "total_chol",
    }

    for old, new in rename.items():

        if old in df.columns:
            df[new] = pd.to_numeric(
                df[old],
                errors="coerce"
            )

    # --------------------------------
    # Status mappings
    # --------------------------------

    mappings = {
        "total_chol": (
            "total_chol",
            "total_chol_low",
            "total_chol_high",
            "status_total_chol",
        ),

        "sys": (
            "sys",
            "sys_low",
            "sys_high",
            "status_sys",
        ),

        "dia": (
            "dia",
            "dia_low",
            "dia_high",
            "status_dia",
        ),
    }

    for output, (value, low, high, status) in mappings.items():

        if all(
            col in df.columns or col in ranges.columns
            for col in [value, low, high, status]
        ):
            df[status] = map_status(
                df,
                ranges,
                value,
                low,
                high,
                status,
            )

    # --------------------------------
    # Blood sugar
    # --------------------------------

    

    fasting_status = map_status(
        df,
        ranges,
        "blood_sugar",
        "fasting_low",
        "fasting_high",
        "status_fasting",
    )

    non_fasting_status = map_status(
        df,
        ranges,
        "blood_sugar",
        "non_fasting_low",
        "non_fasting_high",
        "status_non_fasting",
    )


    df["status_blood_sugar"] = np.where(
        df["fasted"].eq("yes"),
        fasting_status,
        non_fasting_status,
    )

    return df


def get_status_breakdown(
    df: pd.DataFrame,
    status_column: str
) -> pd.DataFrame:

    result = (
        df[status_column]
        .dropna()
        .value_counts()
        .reset_index()
    )

    result.columns = ["Status", "Count"]

    total = result["Count"].sum()

    result["Percentage"] = (
        result["Count"] / total * 100
    ).round(1)

    return result[
        ["Status", "Count", "Percentage"]
    ]


def get_gp_referral_breakdown(
    df: pd.DataFrame,
    risk_column: str
) -> pd.DataFrame:

    temp = df.copy()

    temp["risk"] = (
        temp[risk_column]
        .astype("string")
        .str.lower()
    )

    temp["referred"] = (
        temp["refer_to_gp"]
        .astype("string")
        .str.lower()
    )

    result = (
        temp[temp["risk"] == "yes"]
        .groupby("referred")
        .size()
        .reset_index(name="Count")
    )

    total = result["Count"].sum()

    result["Percentage"] = (
        result["Count"] / total * 100
    ).round(1)

    result["GP Referral"] = result["referred"].map({
        "yes": "Referred",
        "no": "Not Referred"
    })

    return result[
        ["GP Referral", "Count", "Percentage"]
    ]



def add_risk_flags(
        df,
        risk_status_dict
    ):
    df = df.copy()

    df["high_chol"] = df["status_total_chol"].isin(
        risk_status_dict["cholesterol"]
    )

    df["high_bp"] = (
        df["status_sys"].isin(risk_status_dict["systolic"])
        | df["status_dia"].isin(risk_status_dict["diastolic"])
    )

    df["high_sugar"] = df["status_blood_sugar"].isin(
        risk_status_dict["blood_sugar"]
    )

    return df



# def calculate_kpi_df(df: pd.DataFrame) -> pd.DataFrame:
#     """
#     Calculate dashboard KPIs for the supplied filtered dataframe.

#     Parameters
#     ----------
#     df : pd.DataFrame
#         Filtered HOF/HHC dataset.

#     Returns
#     -------
#     pd.DataFrame
#         One-row dataframe containing all KPI metrics.
#     """

#     df = df.copy()

#     # ---------------------------------------------------------
#     # Helper functions
#     # ---------------------------------------------------------

#     def yes_mask(column):
#         return df[column].astype("string").str.lower().eq("yes")

#     def percentage(numerator, denominator):
#         if denominator == 0:
#             return np.nan

#         return round((numerator / denominator) * 100, 2)

#     # ---------------------------------------------------------
#     # Risk flags
#     # ---------------------------------------------------------

#     high_chol = yes_mask("cholesterol_result_high")
#     high_bp = yes_mask("high_blood_pressure")
#     high_sugar = yes_mask("high_blood_sugar")

#     # ---------------------------------------------------------
#     # Medication flags
#     # ---------------------------------------------------------

#     diabetes_med = yes_mask("diabetes_medication")
#     bp_med = yes_mask("blood_pressure_medication")
#     chol_med = yes_mask("cholesterol_medication")

#     any_med = (
#         diabetes_med
#         | bp_med
#         | chol_med
#     )

#     # ---------------------------------------------------------
#     # GP referral
#     # ---------------------------------------------------------

#     referred_gp = yes_mask("refer_to_gp")

#     # ---------------------------------------------------------
#     # KPI dictionary
#     # ---------------------------------------------------------

#     kpis = {

#         # =====================================================
#         # GP REFERRALS
#         # =====================================================

#         "refer_to_gp_given_high_cholesterol_%":
#             percentage(
#                 (high_chol & referred_gp).sum(),
#                 high_chol.sum()
#             ),

#         "refer_to_gp_given_high_bp_%":
#             percentage(
#                 (high_bp & referred_gp).sum(),
#                 high_bp.sum()
#             ),

#         "refer_to_gp_given_high_blood_sugar_%":
#             percentage(
#                 (high_sugar & referred_gp).sum(),
#                 high_sugar.sum()
#             ),

#         "refer_to_gp_given_any_medication_%":
#             percentage(
#                 (any_med & referred_gp).sum(),
#                 any_med.sum()
#             ),

#         # =====================================================
#         # MEDICATION PREVALENCE
#         # =====================================================

#         "any_medication_prevalence":
#             percentage(
#                 any_med.sum(),
#                 df.shape[0]
#             ),

#         "diabetes_medication_prevalence":
#             percentage(
#                 diabetes_med.sum(),
#                 df.shape[0]
#             ),

#         "blood_pressure_medication_prevalence":
#             percentage(
#                 bp_med.sum(),
#                 df.shape[0]
#             ),

#         "cholesterol_medication_prevalence":
#             percentage(
#                 chol_med.sum(),
#                 df.shape[0]
#             ),

#         # =====================================================
#         # RISK RELATIONSHIPS
#         # =====================================================

#         "high_cholesterol_given_blood_sugar_history":
#             percentage(
#                 (high_chol & yes_mask(
#                     "history_of_high_blood_sugar"
#                 )).sum(),
#                 yes_mask(
#                     "history_of_high_blood_sugar"
#                 ).sum()
#             ),

#         "high_cholesterol_given_high_bp":
#             percentage(
#                 (high_chol & high_bp).sum(),
#                 high_bp.sum()
#             ),

#         "high_cholestrol_given_any_medication":
#             percentage(
#                 (high_chol & any_med).sum(),
#                 any_med.sum()
#             ),

#         "high_bp_given_high_cholesterol_history":
#             percentage(
#                 (high_bp & yes_mask(
#                     "ever_had_high_cholesterol"
#                 )).sum(),
#                 yes_mask(
#                     "ever_had_high_cholesterol"
#                 ).sum()
#             ),

#         "high_sugar_given_high_cholesterol_history":
#             percentage(
#                 (high_sugar & yes_mask(
#                     "ever_had_high_cholesterol"
#                 )).sum(),
#                 yes_mask(
#                     "ever_had_high_cholesterol"
#                 ).sum()
#             ),

#         "high_bp_given_high_sugar_history":
#             percentage(
#                 (high_bp & yes_mask(
#                     "history_of_high_blood_sugar"
#                 )).sum(),
#                 yes_mask(
#                     "history_of_high_blood_sugar"
#                 ).sum()
#             ),

#         "high_sugar_given_bp_history":
#             percentage(
#                 (high_sugar & yes_mask(
#                     "ever_had_high_blood_pressure"
#                 )).sum(),
#                 yes_mask(
#                     "ever_had_high_blood_pressure"
#                 ).sum()
#             ),
#     }

#     return pd.DataFrame([kpis])


def calc_percentage(numerator, denominator):
    if denominator == 0:
        return np.nan

    return round(numerator / denominator * 100, 2)


def calculate_kpi_df(
        input_df,
        risk_status_dict
    ):

    df = add_risk_flags(
        input_df,
        risk_status_dict
    )

    # st.dataframe(df)

    # Medication flags
    diabetes_med = df["diabetes_medication"].eq("yes")
    bp_med = df["blood_pressure_medication"].eq("yes")
    chol_med = df["cholesterol_medication"].eq("yes")

    any_med = diabetes_med | bp_med | chol_med

    # GP referral
    referred = df["refer_to_gp"].eq("yes")


    kpis = {

        # -----------------------------------------
        # GP REFERRALS
        # -----------------------------------------

        "refer_to_gp_given_high_cholesterol_%":
            calc_percentage(
                (df["high_chol"] & referred).sum(),
                # df["high_chol"].sum()
                referred.sum()
            ),

        "refer_to_gp_given_high_bp_%":
            calc_percentage(
                (df["high_bp"] & referred).sum(),
                referred.sum()
                # df["high_bp"].sum()
            ),

        "refer_to_gp_given_high_blood_sugar_%":
            calc_percentage(
                (df["high_sugar"] & referred).sum(),
                referred.sum()
                # df["high_sugar"].sum()
            ),

        "refer_to_gp_given_any_medication_%":
            calc_percentage(
                (any_med & referred).sum(),
                referred.sum()
                # any_med.sum()
            ),

        # -----------------------------------------
        # MEDICATION PREVALENCE
        # -----------------------------------------

        "any_medication_prevalence":
            calc_percentage(
                any_med.sum(),
                referred.sum()
                # len(df)
            ),

        "diabetes_medication_prevalence":
            calc_percentage(
                diabetes_med.sum(),
                referred.sum()
                # len(df)
            ),

        "blood_pressure_medication_prevalence":
            calc_percentage(
                bp_med.sum(),
                referred.sum()
                # len(df)
            ),

        "cholesterol_medication_prevalence":
            calc_percentage(
                chol_med.sum(),
                referred.sum()
                # len(df)
            ),

        # -----------------------------------------
        # RISK RELATIONSHIPS
        # -----------------------------------------

        "high_cholesterol_given_blood_sugar_history":
            calc_percentage(
                (
                    df["high_chol"]
                    & df["history_of_high_blood_sugar"].eq("yes")
                ).sum(),
                df["history_of_high_blood_sugar"].eq("yes").sum()
            ),

        "high_cholesterol_given_high_bp":
            calc_percentage(
                (
                    df["high_chol"]
                    & df["blood_pressure_known"].eq("yes")
                ).sum(),
                df["blood_pressure_known"].eq("yes").sum()
            ),

        "high_cholesterol_given_any_medication":
            calc_percentage(
                (
                    df["high_chol"]
                    & any_med
                ).sum(),
                any_med.sum()
            ),

        "high_bp_given_high_cholesterol_history":
            calc_percentage(
                (
                    df["high_bp"]
                    & df["ever_had_high_cholesterol"].eq("yes")
                ).sum(),
                df["ever_had_high_cholesterol"].eq("yes").sum()
            ),

        "high_sugar_given_high_cholesterol_history":
            calc_percentage(
                (
                    df["high_sugar"]
                    & df["ever_had_high_cholesterol"].eq("yes")
                ).sum(),
                df["ever_had_high_cholesterol"].eq("yes").sum()
            ),

        "high_bp_given_high_sugar_history":
            calc_percentage(
                (
                    df["high_bp"]
                    & df["history_of_high_blood_sugar"].eq("yes")
                ).sum(),
                df["history_of_high_blood_sugar"].eq("yes").sum()
            ),

        "high_sugar_given_bp_history":
            calc_percentage(
                (
                    df["high_sugar"]
                    & df["ever_had_high_blood_pressure"].eq("yes")
                ).sum(),
                df["ever_had_high_blood_pressure"].eq("yes").sum()
            ),
    }

    return pd.DataFrame([kpis])


def normalize_postcode(series: pd.Series) -> pd.Series:
    """Standardizes postcodes like 2640.0 or 812 into clean 4-digit strings ('2640', '0812')."""
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(4)
    )


def load_geodata(
    geojson_path: str,
    id_col: str,
    zfill_width: int | None = None,
    simplify_tolerance: float | None = 0.003,
) -> gpd.GeoDataFrame:
    """Loads a boundary file, reprojects to WGS84, formats IDs, and simplifies geometry."""
    geo_df = gpd.read_file(geojson_path).to_crs("EPSG:4326")
    geo_df[id_col] = geo_df[id_col].astype(str).str.strip()
    if zfill_width:
        geo_df[id_col] = geo_df[id_col].str.zfill(zfill_width)

    if simplify_tolerance:
        geo_df["geometry"] = geo_df["geometry"].simplify(
            tolerance=simplify_tolerance, preserve_topology=True
        )
    return geo_df


def resolve_lga_geo_columns(
    lga_geo: gpd.GeoDataFrame,
    id_col: str | None = None,
    label_col: str | None = None,
) -> tuple[str, str]:
    """Resolves whether the LGA GeoJSON uses 2022 ('LGA_CODE22') or 2021 ('LGA_CODE21') headers."""
    if id_col and label_col:
        return id_col, label_col

    for year_suffix in ('25',"22", "21"):
        code_candidate = f"LGA_CODE{year_suffix}"
        name_candidate = f"LGA_NAME{year_suffix}"
        if code_candidate in lga_geo.columns and name_candidate in lga_geo.columns:
            return code_candidate, name_candidate

    raise KeyError(
        f"Could not find LGA code/name columns in GeoJSON. Available columns: {list(lga_geo.columns)}"
    )


# =============================================================================
# 2. Postcode-to-LGA Enrichment Module (Built for CG_POA_2021_LGA_2021.csv)
# =============================================================================

def load_poa_to_lga_lookup(
    correspondence_csv: str,
    poa_col: str = "POST_CODE_21",
    lga_code_col: str = "LGA_CODE22",
    lga_name_col: str = "LGA_NAME22",
) -> pd.DataFrame:
    """
    Loads CG_POA_2021_LGA_2021.csv, drops non-geographic rows (e.g. NaN / 'ZZZZZ'),
    formats 4-digit postcodes, and returns a 1-to-1 Postcode -> LGA lookup table.
    """
    corr = pd.read_csv(correspondence_csv)

    # Drop non-spatial rows ('No usual address', 'Migratory', 'Outside Australia' / 'ZZZZZ')
    corr = corr.dropna(subset=[poa_col, lga_code_col]).copy()
    corr[lga_code_col] = corr[lga_code_col].astype(str).str.strip()
    corr = corr[corr[lga_code_col].str.match(r"^\d{5}$")]

    corr["_clean_poa"] = normalize_postcode(corr[poa_col])

    # Deduplicate on postcode so screening counts are not double-counted
    lookup = (
        corr.drop_duplicates(subset=["_clean_poa"])
        [["_clean_poa", lga_code_col, lga_name_col]]
        .rename(
            columns={
                lga_code_col: "lga_code",
                lga_name_col: "lga_name",
            }
        )
    )
    return lookup


def attach_lga_from_correspondence(
    data: pd.DataFrame,
    zipcode_col: str,
    correspondence_csv: str,
    poa_col: str = "POST_CODE_21",
    lga_code_col: str = "LGA_CODE22",
    lga_name_col: str = "LGA_NAME22",
) -> pd.DataFrame:
    """Enriches the screening dataframe with clean 4-digit postcodes, `lga_code`, and `lga_name`."""
    df = data.copy()
    df["_clean_poa"] = normalize_postcode(df[zipcode_col])

    lookup = load_poa_to_lga_lookup(
        correspondence_csv=correspondence_csv,
        poa_col=poa_col,
        lga_code_col=lga_code_col,
        lga_name_col=lga_name_col,
    )
    return df.merge(lookup, on="_clean_poa", how="left")


# =============================================================================
# 3. Map & Choropleth Trace Builders
# =============================================================================

def create_empty_geomap(
    map_style: str = "carto-positron",
    center: dict | None = None,
    zoom: float = 3.5,
    height: int = 750,
) -> go.Figure:
    """Initializes a Plotly MapLibre figure centered on Australia."""
    fig = go.Figure()
    fig.update_layout(
        map=dict(
            style=map_style,
            center=center or dict(lat=-26.5, lon=134.5),
            zoom=zoom,
        ),
        height=height,
        margin=dict(l=0, r=0, t=50, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_choropleth_trace(
    geo_df: gpd.GeoDataFrame,
    data: pd.DataFrame,
    data_id_col: str,
    target_col: str,
    geo_id_col: str,
    geo_label_col: str,
    agg_func: str = "mean",
    colorscale: str = "YlOrRd",
    opacity: float = 0.78,
    colorbar_title: str | None = None,
    visible: bool = True,
    layer_label: str = "Region",
) -> go.Choroplethmap:
    """Aggregates the target metric by region ID and constructs a Plotly Choroplethmap trace."""
    df = data.copy()
    df[data_id_col] = df[data_id_col].astype("string").str.strip()
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")

    aggregated = (
        df.dropna(subset=[data_id_col, target_col])
        .groupby(data_id_col, as_index=False)
        .agg(
            metric_val=(target_col, agg_func),
            screenings_count=(target_col, "count"),
        )
    )

    merged = geo_df.merge(
        aggregated,
        left_on=geo_id_col,
        right_on=data_id_col,
        how="inner",
    )

    return go.Choroplethmap(
        geojson=merged.__geo_interface__,
        locations=merged[geo_id_col],
        z=merged["metric_val"],
        featureidkey=f"properties.{geo_id_col}",
        colorscale=colorscale,
        visible=visible,
        marker=dict(
            opacity=opacity,
            line=dict(width=0.6, color="#333333"),
        ),
        colorbar=dict(title=colorbar_title or target_col),
        customdata=merged[[geo_label_col, "screenings_count"]],
        hovertemplate=(
            f"<b>{layer_label}: %{{customdata[0]}}</b>"
            "<br>Code: %{location}"
            "<br>Value: %{z:,.2f}"
            "<br>Screenings: %{customdata[1]:,}"
            "<extra></extra>"
        ),
    )


# =============================================================================
# 4. Main Orchestrator with Interactive LGA / Postcode Toggle
# =============================================================================

def plot_australia_risk_map_with_toggle(
    data: pd.DataFrame,
    zipcode_col: str,
    target_col: str,
    poa_geojson_path: str,
    lga_geojson_path: str,
    poa_to_lga_csv: str,
    lga_geo_id_col: str | None = None,
    lga_geo_label_col: str | None = None,
    agg_func: str = "mean",
    colorscale: str = "YlOrRd",
    colorbar_title: str | None = None,
    map_style: str = "carto-positron",
    zoom: float = 3.5,
    height: int = 750,
) -> go.Figure:
    """
    Plots an interactive Australian choropleth map with a built-in toggle button
    to switch between Local Government Area (LGA) view and Postcode view.
    """
    # 1. Enrich dataset with clean 4-digit postcodes and primary LGA codes from CSV
    enriched_df = attach_lga_from_correspondence(
        data=data,
        zipcode_col=zipcode_col,
        correspondence_csv=poa_to_lga_csv,
    )

    # 2. Load Postcode and LGA boundary files
    poa_geo = load_geodata(poa_geojson_path, id_col="poa_2021_code", zfill_width=4)
    if "poa_2021_name" not in poa_geo.columns:
        poa_geo["poa_2021_name"] = poa_geo["poa_2021_code"]

    lga_geo_raw = gpd.read_file(lga_geojson_path)
    resolved_lga_id, resolved_lga_label = resolve_lga_geo_columns(
        lga_geo_raw, id_col=lga_geo_id_col, label_col=lga_geo_label_col
    )
    lga_geo = load_geodata(lga_geojson_path, id_col=resolved_lga_id)

    # 3. Create base map & add both layers (LGA visible by default)
    fig = create_empty_geomap(map_style=map_style, zoom=zoom, height=height)

    lga_trace = build_choropleth_trace(
        geo_df=lga_geo,
        data=enriched_df,
        data_id_col="lga_code",
        target_col=target_col,
        geo_id_col=resolved_lga_id,
        geo_label_col=resolved_lga_label,
        agg_func=agg_func,
        colorscale=colorscale,
        colorbar_title=colorbar_title,
        visible=True,
        layer_label="LGA",
    )

    poa_trace = build_choropleth_trace(
        geo_df=poa_geo,
        data=enriched_df,
        data_id_col="_clean_poa",
        target_col=target_col,
        geo_id_col="poa_2021_code",
        geo_label_col="poa_2021_name",
        agg_func=agg_func,
        colorscale=colorscale,
        colorbar_title=colorbar_title,
        visible=False,
        layer_label="Postcode",
    )

    fig.add_trace(lga_trace)
    fig.add_trace(poa_trace)

    fig.update_layout(
            updatemenus=[
                dict(
                    type="buttons",
                    direction="right",
                    x=0.01,
                    y=0.99,
                    xanchor="left",
                    yanchor="top",
                    bgcolor="white",      # Button background color (e.g., dark slate; use "#000000" for black or "#FFFFFF" for white)
                    bordercolor="#334155",  # Button border color
                    borderwidth=1,
                    font=dict(
                        color="black",    # Text color (use "#000000" if you pick a light bgcolor)
                        size=12,
                    ),
                    buttons=[
                        dict(
                            label="LGA View",
                            method="update",
                            args=[
                                {"visible": [True, False]},
                                {"title.text": f"{colorbar_title or target_col} by Local Government Area"},
                            ],
                        ),
                        dict(
                            label="Postcode View",
                            method="update",
                            args=[
                                {"visible": [False, True]},
                                {"title.text": f"{colorbar_title or target_col} by Postcode"},
                            ],
                        ),
                    ],
                )
            ],
            title=dict(
                text=f"{colorbar_title or target_col} by Local Government Area",
                x=0.22,
                y=0.97,
            ),
        )
        
    return fig










# =============================================================================
# 1. Schema & Clinical Constants
# =============================================================================

@dataclass(frozen=True)
class ScreeningColumns:
    """Exact cleaned column names from the screening dataset schema."""
    EVENT_CODE: str = "event_code"
    SELF_IDENTIFY: str = "self_identify"
    AGE: str = "age"

    # Family history
    FAM_HIST_MALE_U55: str = "father_or_brother_with_a_history_of_heart_disease_under_55"
    FAM_HIST_FEMALE_U65: str = "mum_or_sister_with_a_history_of_heart_disease_under_65"
    FAM_HIST_GENERAL: str = "family_history_of_cardiovascular_disease"

    # Lifestyle & Ethnicity
    VAPING_OR_SMOKING: str = "vaping_or_smoking"
    ETHNIC_BACKGROUND: str = "ethnic_background"
    FIRST_NATIONS: str = "first_nation__aboriginal_or_tores_strait_islander"

    # Raw / Legacy Clinical Columns
    HISTORY_HIGH_BLOOD_SUGAR: str = "history_of_high_blood_sugar"
    DIABETES: str = "diabetes"
    DIABETES_MEDICATION: str = "diabetes_medication"
    BLOOD_SUGAR_RESULT: str = "blood_sugar_result"
    HIGH_BLOOD_SUGAR: str = "high_blood_sugar"
    BLOOD_PRESSURE_MEDICATION: str = "blood_pressure_medication"
    SYSTOLIC: str = "systolic"
    DIASTOLIC: str = "diastolic"
    TOTAL_CHOLESTEROL: str = "total_cholesterol"

    # New Cleaned Numeric & Status Columns
    SYS_CLEAN: str = "sys"
    DIA_CLEAN: str = "dia"
    TOTAL_CHOL_CLEAN: str = "total_chol"
    BLOOD_SUGAR_CLEAN: str = "blood_sugar"
    STATUS_SYS: str = "status_sys"
    STATUS_DIA: str = "status_dia"
    STATUS_TOTAL_CHOL: str = "status_total_chol"
    STATUS_BLOOD_SUGAR: str = "status_blood_sugar"


@dataclass(frozen=True)
class RiskModelConstants:
    """Clinical defaults, bounds, and 2023 Australian CVD Guideline parameters."""
    DEFAULT_AGE: float = 50.0
    MIN_MODEL_AGE: float = 30.0
    MAX_MODEL_AGE: float = 85.0

    DEFAULT_SBP: float = 120.0
    MIN_SBP: float = 80.0
    MAX_SBP: float = 240.0

    DEFAULT_DBP: float = 80.0
    MIN_DBP: float = 40.0
    MAX_DBP: float = 150.0

    DEFAULT_TC_MMOL: float = 4.8
    MIN_TC_MMOL: float = 2.0
    MAX_TC_MMOL: float = 15.0
    MMOL_TO_MGDL: float = 38.67

    IMPUTED_HDL_MALE_MGDL: float = 45.0
    IMPUTED_HDL_FEMALE_MGDL: float = 54.0
    AUS_RECALIBRATION_FACTOR: float = 0.72

    # Reclassification multipliers (2023 Guideline)
    MULT_HIGH_RISK_ETH: float = 1.25
    MULT_LOW_RISK_ETH: float = 0.80
    MULT_FAM_HIST: float = 1.15
    MULT_PREDIABETES: float = 1.10

    # Severe single risk-factor clinical override thresholds
    OVERRIDE_SBP: float = 160.0
    OVERRIDE_DBP: float = 100.0
    OVERRIDE_TC_MMOL: float = 7.5
    OVERRIDE_MIN_PROB: float = 0.10


COLS = ScreeningColumns()
CONST = RiskModelConstants()

TRUTHY_TOKENS = frozenset({"yes", "y", "true", "1", "current", "positive"})
SMOKER_TOKENS = frozenset({"yes", "y", "true", "1", "current", "smoker", "smoking", "vaping", "both"})
FEMALE_TOKENS = frozenset({"female", "woman", "f"})
DIABETES_TOKENS = frozenset({"yes", "y", "true", "1", "yes - type 1", "yes - type 2", "yes-type 2"})

HIGH_RISK_ETH_PATTERN = (
    r"maori|māori|pacific|south asian|indian|pakistani|bangladeshi|"
    r"sri lankan|nepali|bhutanese|maldivian|aboriginal|torres strait"
)
LOW_RISK_ETH_PATTERN = r"east asian|chinese|japanese|korean|taiwanese|mongolian"

SEIFA_MULTIPLIERS: dict[int, float] = {1: 1.15, 2: 1.07, 3: 1.00, 4: 0.95, 5: 0.90}


# =============================================================================
# 2. Data Cleaning & Type Parsing Helpers
# =============================================================================

def clean_screening_df(df: pd.DataFrame, drop_unnamed: bool = True) -> pd.DataFrame:
    """Returns a copy of the dataframe, optionally dropping 'Unnamed: 0' and 'unnamed:_*' columns."""
    cleaned = df.copy()
    if drop_unnamed:
        unnamed_cols = [c for c in cleaned.columns if c.lower().startswith("unnamed:")]
        cleaned = cleaned.drop(columns=unnamed_cols)
    return cleaned


def get_column(df: pd.DataFrame, col_name: str, default=np.nan) -> pd.Series:
    """Safely retrieves a column or returns a default-filled Series."""
    if col_name in df.columns:
        return df[col_name]
    return pd.Series(default, index=df.index)


def parse_bool_series(
    series: pd.Series,
    truthy_values: frozenset[str] = TRUTHY_TOKENS,
) -> pd.Series:
    """Converts string, numeric, or boolean series into a clean boolean Series."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(truthy_values)
    )


def parse_normalized_str(series: pd.Series) -> pd.Series:
    """Normalizes a text Series to stripped lowercase strings."""
    return series.fillna("").astype(str).str.strip().str.lower()


def resolve_numeric_series(
    df: pd.DataFrame,
    primary_col: str,
    fallback_col: str | None,
    default: float,
    lower: float | None = None,
    upper: float | None = None,
) -> pd.Series:
    """Coerces primary cleaned numeric column with optional fallback column, imputes, and clips."""
    numeric = pd.to_numeric(get_column(df, primary_col), errors="coerce")
    if fallback_col is not None:
        fallback = pd.to_numeric(get_column(df, fallback_col), errors="coerce")
        numeric = numeric.fillna(fallback)

    numeric = numeric.fillna(default)
    if lower is not None or upper is not None:
        numeric = numeric.clip(lower=lower, upper=upper)
    return numeric


# =============================================================================
# 3. Feature Extraction Modules
# =============================================================================

def extract_core_predictors(df: pd.DataFrame) -> pd.DataFrame:
    """Extracts and normalizes primary clinical predictors using cleaned columns first."""
    age = resolve_numeric_series(
        df, primary_col=COLS.AGE, fallback_col=None, default=CONST.DEFAULT_AGE
    )

    sex_norm = parse_normalized_str(get_column(df, COLS.SELF_IDENTIFY, default=""))
    is_female = sex_norm.isin(FEMALE_TOKENS)

    sbp = resolve_numeric_series(
        df,
        primary_col=COLS.SYS_CLEAN,
        fallback_col=COLS.SYSTOLIC,
        default=CONST.DEFAULT_SBP,
        lower=CONST.MIN_SBP,
        upper=CONST.MAX_SBP,
    )
    dbp = resolve_numeric_series(
        df,
        primary_col=COLS.DIA_CLEAN,
        fallback_col=COLS.DIASTOLIC,
        default=CONST.DEFAULT_DBP,
        lower=CONST.MIN_DBP,
        upper=CONST.MAX_DBP,
    )
    tc = resolve_numeric_series(
        df,
        primary_col=COLS.TOTAL_CHOL_CLEAN,
        fallback_col=COLS.TOTAL_CHOLESTEROL,
        default=CONST.DEFAULT_TC_MMOL,
        lower=CONST.MIN_TC_MMOL,
        upper=CONST.MAX_TC_MMOL,
    )

    is_smoker = parse_bool_series(
        get_column(df, COLS.VAPING_OR_SMOKING, default=""),
        truthy_values=SMOKER_TOKENS,
    )

    bs_status = parse_normalized_str(get_column(df, COLS.STATUS_BLOOD_SUGAR, default=""))
    has_diabetes = (
        parse_bool_series(get_column(df, COLS.DIABETES), truthy_values=DIABETES_TOKENS)
        | parse_bool_series(get_column(df, COLS.DIABETES_MEDICATION))
        | (bs_status == "high")
    )
    on_bp_med = parse_bool_series(get_column(df, COLS.BLOOD_PRESSURE_MEDICATION))

    postcode = (
        get_column(df, COLS.EVENT_CODE, default="")
        .fillna("")
        .astype(str)
        .str.extract(r"(\d{4})")[0]
    )

    return pd.DataFrame(
        {
            "age": age,
            "is_female": is_female,
            "sbp": sbp,
            "dbp": dbp,
            "tc": tc,
            "is_smoker": is_smoker,
            "has_diabetes": has_diabetes,
            "on_bp_med": on_bp_med,
            "postcode": postcode,
        },
        index=df.index,
    )


def extract_reclassification_flags(
    df: pd.DataFrame,
    has_diabetes: pd.Series,
) -> pd.DataFrame:
    """Extracts 2023 Australian CVD Guideline reclassification flags."""
    first_nations = parse_bool_series(get_column(df, COLS.FIRST_NATIONS))
    ethnicity = parse_normalized_str(get_column(df, COLS.ETHNIC_BACKGROUND, default=""))

    is_high_risk_eth = first_nations | ethnicity.str.contains(
        HIGH_RISK_ETH_PATTERN, na=False
    )
    is_low_risk_eth = ethnicity.str.contains(
        LOW_RISK_ETH_PATTERN, na=False
    ) & (~is_high_risk_eth)

    fam_hist = (
        parse_bool_series(get_column(df, COLS.FAM_HIST_MALE_U55))
        | parse_bool_series(get_column(df, COLS.FAM_HIST_FEMALE_U65))
        | parse_bool_series(get_column(df, COLS.FAM_HIST_GENERAL))
    )

    bs_status = parse_normalized_str(get_column(df, COLS.STATUS_BLOOD_SUGAR, default=""))
    high_bs = (
        parse_bool_series(get_column(df, COLS.HIGH_BLOOD_SUGAR))
        | parse_bool_series(get_column(df, COLS.HISTORY_HIGH_BLOOD_SUGAR))
        | (bs_status == "elevated")
    )
    has_prediabetes = high_bs & (~has_diabetes)

    return pd.DataFrame(
        {
            "is_high_risk_eth": is_high_risk_eth,
            "is_low_risk_eth": is_low_risk_eth,
            "fam_hist": fam_hist,
            "has_prediabetes": has_prediabetes,
        },
        index=df.index,
    )


# =============================================================================
# 4. Risk Equation, Multipliers & Categorization Modules
# =============================================================================

def compute_base_5yr_risk(predictors: pd.DataFrame) -> np.ndarray:
    """Computes sex-specific recalibrated 5-year baseline CVD risk probability."""
    if predictors.empty:
        return np.array([], dtype=float)

    log_age = np.log(predictors["age"].clip(CONST.MIN_MODEL_AGE, CONST.MAX_MODEL_AGE))
    log_tc = np.log(predictors["tc"] * CONST.MMOL_TO_MGDL)
    log_sbp = np.log(predictors["sbp"])
    smoker_num = predictors["is_smoker"].astype(float)
    diabetes_num = predictors["has_diabetes"].astype(float)
    on_bp_med = predictors["on_bp_med"]

    xb_male = (
        3.06117 * log_age
        + 1.12370 * log_tc
        - 0.93263 * np.log(CONST.IMPUTED_HDL_MALE_MGDL)
        + np.where(on_bp_med, 1.99881, 1.93303) * log_sbp
        + 0.65451 * smoker_num
        + 0.57367 * diabetes_num
    )
    risk_10_male = 1.0 - (0.88936 ** np.exp(xb_male - 23.9802))
    risk_5_male = (1.0 - (1.0 - risk_10_male) ** 0.5) * CONST.AUS_RECALIBRATION_FACTOR

    xb_female = (
        2.32888 * log_age
        + 1.20904 * log_tc
        - 0.70833 * np.log(CONST.IMPUTED_HDL_FEMALE_MGDL)
        + np.where(on_bp_med, 2.82263, 2.76157) * log_sbp
        + 0.52873 * smoker_num
        + 0.69154 * diabetes_num
    )
    risk_10_female = 1.0 - (0.95012 ** np.exp(xb_female - 26.1931))
    risk_5_female = (1.0 - (1.0 - risk_10_female) ** 0.5) * CONST.AUS_RECALIBRATION_FACTOR

    return np.where(predictors["is_female"], risk_5_female, risk_5_male)


def compute_reclassification_multiplier(
    flags: pd.DataFrame,
    postcode: pd.Series,
    postcode_seifa_map: dict[str, int] | None = None,
) -> np.ndarray:
    """Computes combined guideline reclassification and socioeconomic risk multiplier."""
    multiplier = np.ones(len(flags), dtype=float)
    if flags.empty:
        return multiplier

    multiplier = np.where(flags["is_high_risk_eth"], multiplier * CONST.MULT_HIGH_RISK_ETH, multiplier)
    multiplier = np.where(flags["is_low_risk_eth"], multiplier * CONST.MULT_LOW_RISK_ETH, multiplier)
    multiplier = np.where(flags["fam_hist"], multiplier * CONST.MULT_FAM_HIST, multiplier)
    multiplier = np.where(flags["has_prediabetes"], multiplier * CONST.MULT_PREDIABETES, multiplier)

    if postcode_seifa_map is not None:
        seifa_q = postcode.map(postcode_seifa_map).fillna(3)
        seifa_mult = seifa_q.map(SEIFA_MULTIPLIERS).fillna(1.00).to_numpy()
        multiplier = multiplier * seifa_mult

    return multiplier


def apply_clinical_overrides(adj_prob: np.ndarray, predictors: pd.DataFrame) -> np.ndarray:
    """Applies automatic High-Risk threshold (>=10%) for severe single risk factors."""
    if len(adj_prob) == 0:
        return adj_prob

    severe_single_rf = (
        (predictors["sbp"] >= CONST.OVERRIDE_SBP)
        | (predictors["dbp"] >= CONST.OVERRIDE_DBP)
        | (predictors["tc"] > CONST.OVERRIDE_TC_MMOL)
    )
    return np.where(severe_single_rf, np.maximum(adj_prob, CONST.OVERRIDE_MIN_PROB), adj_prob)


def categorize_cvd_risk(risk_pct: np.ndarray) -> pd.Series:
    """Categorizes 5-year risk percentages into 2023 Australian CVD Guideline tiers."""
    return pd.cut(
        risk_pct,
        bins=[-np.inf, 5.0, 10.0, np.inf],
        labels=["Low (<5%)", "Intermediate (5% to <10%)", "High (>=10%)"],
        right=False,
    ).astype(str)


# =============================================================================
# 5. Main Pipeline Orchestrator
# =============================================================================

def calculate_heart_health_risk(
    df: pd.DataFrame,
    postcode_seifa_map: dict[str, int] | None = None,
    drop_unnamed: bool = True,
) -> pd.DataFrame:
    """
    Calculates an estimated 5-year CVD risk probability (%) and risk category
    aligned with the 2023 Australian CVD Risk Guideline using cleaned dataset columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input screening dataframe with cleaned snake_case columns.
    postcode_seifa_map : dict[str, int], optional
        Optional mapping of 4-digit Australian postcode -> SEIFA quintile (1 to 5,
        where 1 = most disadvantaged, 5 = most advantaged). Defaults to neutral quintile 3.
    drop_unnamed : bool, default True
        Whether to drop 'Unnamed: 0' and trailing 'unnamed:_*' spreadsheet artifact columns.

    Returns
    -------
    pd.DataFrame
        Copy of input dataframe with two added columns:
        - 'heart_health_risk_prob_%' : Estimated 5-year probability (%) of a CVD event
        - 'aus_cvd_risk_category'    : 'Low (<5%)', 'Intermediate (5% to <10%)', or 'High (>=10%)'
    """
    out_df = clean_screening_df(df, drop_unnamed=drop_unnamed)

    predictors = extract_core_predictors(out_df)
    flags = extract_reclassification_flags(out_df, predictors["has_diabetes"])

    base_prob = compute_base_5yr_risk(predictors)
    multiplier = compute_reclassification_multiplier(
        flags, predictors["postcode"], postcode_seifa_map
    )
    final_prob = apply_clinical_overrides(base_prob * multiplier, predictors)

    risk_pct = np.round(np.clip(final_prob * 100.0, 0.1, 99.0), 2)
    out_df["heart_health_risk_prob_%"] = risk_pct
    out_df["aus_cvd_risk_category"] = categorize_cvd_risk(risk_pct)

    return out_df




def summarize_category_distribution(
    df: pd.DataFrame,
    category_col: str = "aus_cvd_risk_category",
    category_order = None ,
) -> pd.DataFrame:
    
    """Aggregates counts and percentages for a categorical column in fixed display order."""
    counts = df[category_col].dropna().astype(str).str.strip().value_counts()

    if category_order:
        counts = counts.reindex(category_order).fillna(0).astype(int)

    summary = counts.reset_index()
    summary.columns = ["category", "count"]
    total = summary["count"].sum()
    summary["percentage"] = (summary["count"] / total * 100.0).round(2) if total > 0 else 0.0
    return summary




def plot_cvd_risk_pie_chart(
    df: pd.DataFrame,
    category_col: str = "aus_cvd_risk_category",
    age_group: str | None = None,
    age_group_col: str = "age_group",
    hole: float = 0.45,
    height: int = 480,
    title: str | None = None,
    color_order = None,
    category_order = None
) -> go.Figure:
    """
    Builds an interactive Plotly pie/donut chart of CVD risk categories from `df`.

    Parameters
    ----------
    df : pd.DataFrame
        Screening dataset containing `category_col` (and optionally `age_group_col`).
    category_col : str, default 'aus_cvd_risk_category'
        Column containing risk tier labels.
    age_group : str, optional
        Optional age bracket filter (e.g., '41-50', '51-60', '>70').
    age_group_col : str, default 'age_group'
        Column name for age brackets when `age_group` filtering is used.
    hole : float, default 0.45
        Donut hole ratio (`0.0` for a solid pie chart, `0.45` for a donut chart).
    height : int, default 480
        Figure height in pixels.
    title : str, optional
        Custom chart title; auto-generates title with sample size `n` if None.

    Returns
    -------
    go.Figure
        Interactive Plotly figure ready for `st.plotly_chart(fig, use_container_width=True)`.
    """
    working_df = df.copy()
    if age_group is not None and age_group_col in working_df.columns:
        working_df = working_df[working_df[age_group_col].astype(str).str.strip() == age_group]

    use_default_order = category_col == "aus_cvd_risk_category"
    summary = summarize_category_distribution(
        working_df,
        category_col=category_col,
        category_order=category_order if use_default_order else None,
    )

    colors = [
        color_order.get(cat, "#4C78A8")
        for cat in summary["category"]
    ]
    total_n = int(summary["count"].sum())
    subtitle = f" ({age_group})" if age_group else ""
    chart_title = title or f"2023 Australian CVD Risk Distribution{subtitle} (n = {total_n:,})"

    fig = go.Figure(
        data=[
            go.Pie(
                labels=summary["category"],
                values=summary["count"],
                hole=hole,
                sort=False,
                marker=dict(colors=colors, line=dict(color="white", width=2)),
                textinfo="label+percent",
                textposition="outside",
                hovertemplate=(
                    "<b>%{label}</b>"
                    "<br>Screenings: %{value:,}"
                    "<br>Share: %{percent}"
                    "<extra></extra>"
                ),
            )
        ]
    )

    fig.update_layout(
        title=dict(text=chart_title, x=0.02, y=0.95),
        height=height,
        margin=dict(l=20, r=20, t=60, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
        paper_bgcolor="rgba(0,0,0,0)",
    )

    return fig








