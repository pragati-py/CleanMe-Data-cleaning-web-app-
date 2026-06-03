import pandas as pd
import numpy as np
import re
import streamlit as st

from sklearn.impute import KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

from difflib import get_close_matches

# =====================================================
# REMOVE DUPLICATES
# =====================================================

def remove_duplicates(df):

    return df.drop_duplicates()

# =====================================================
# HANDLE MISSING VALUES
# =====================================================

def handle_missing_values(
    df,
    column,
    method,
    custom_value=None,
    n_neighbors=5
):

    # ---------------- DROP ROWS ----------------

    if method == "Drop Rows":

        df = df.dropna(
            subset=[column]
        )

    # ---------------- DROP COLUMNS ----------------

    elif method == "Drop Columns":

        df = df.drop(
            columns=[column]
        )

    # ---------------- FILL MEAN ----------------

    elif method == "Fill Mean":

        df[column] = (
            df[column]
            .fillna(
                df[column].mean()
            )
        )

    # ---------------- FILL MEDIAN ----------------

    elif method == "Fill Median":

        df[column] = (
            df[column]
            .fillna(
                df[column].median()
            )
        )

    # ---------------- FILL MODE ----------------

    elif method == "Fill Mode":

        if not df[column].mode().empty:

            df[column] = (
                df[column]
                .fillna(
                    df[column].mode()[0]
                )
            )

    # ---------------- CUSTOM VALUE ----------------

    elif method == "Custom Value":

        df[column] = (
            df[column]
            .fillna(custom_value)
        )

    # ---------------- FORWARD FILL ----------------

    elif method == "Forward Fill":

        df[column] = (
            df[column].ffill()
        )

    # ---------------- BACKWARD FILL ----------------

    elif method == "Backward Fill":

        df[column] = (
            df[column].bfill()
        )

    # ---------------- KNN IMPUTER ----------------

    elif method == "KNN Imputer":

        numeric_cols = list(
            df.select_dtypes(
                include=np.number
            ).columns
        )

        if column in numeric_cols:

            imputer = KNNImputer(
                n_neighbors=n_neighbors
            )

            df[numeric_cols] = (
                imputer.fit_transform(
                    df[numeric_cols]
                )
            )

    # ---------------- ITERATIVE IMPUTER ----------------

    elif method == "Iterative Imputer":

        numeric_cols = list(
            df.select_dtypes(
                include=np.number
            ).columns
        )

        if column in numeric_cols:

            imputer = IterativeImputer()

            df[numeric_cols] = (
                imputer.fit_transform(
                    df[numeric_cols]
                )
            )

    return df

# =====================================================
# TEXT CLEANING
# =====================================================

def clean_text(
    df,
    column,
    lowercase=False,
    remove_spaces=False,
    remove_punctuation=False
):

    df[column] = (
        df[column]
        .astype(str)
    )

    # ---------------- LOWERCASE ----------------

    if lowercase:

        df[column] = (
            df[column]
            .str.lower()
        )

    # ---------------- REMOVE EXTRA SPACES ----------------

    if remove_spaces:

        df[column] = (
            df[column]
            .str.strip()
        )

    # ---------------- REMOVE PUNCTUATION ----------------

    if remove_punctuation:

        df[column] = (
            df[column]
            .str.replace(
                r'[^\w\s]',
                '',
                regex=True
            )
        )

    return df

# =====================================================
# REMOVE WHITESPACE NULLS
# =====================================================

def clean_whitespace_nulls(df):

    df = df.replace(
        r'^\s*$',
        np.nan,
        regex=True
    )

    return df

# =====================================================
# DATE STANDARDIZATION
# =====================================================

def standardize_date(
    df,
    column,
    format_type
):

    df[column] = pd.to_datetime(
        df[column],
        errors='coerce'
    )

    # ---------------- YYYY-MM-DD ----------------

    if format_type == "YYYY-MM-DD":

        df[column] = (
            df[column]
            .dt.strftime('%Y-%m-%d')
        )

    # ---------------- DD-MM-YYYY ----------------

    elif format_type == "DD-MM-YYYY":

        df[column] = (
            df[column]
            .dt.strftime('%d-%m-%Y')
        )

    # ---------------- MM/DD/YYYY ----------------

    elif format_type == "MM/DD/YYYY":

        df[column] = (
            df[column]
            .dt.strftime('%m/%d/%Y')
        )

    return df

# =====================================================
# DATA TYPE CONVERSION
# =====================================================

def convert_dtype(
    df,
    column,
    dtype
):

    # ---------------- INTEGER ----------------

    if dtype == "int":

        df[column] = (
            df[column]
            .astype(int)
        )

    # ---------------- FLOAT ----------------

    elif dtype == "float":

        df[column] = (
            df[column]
            .astype(float)
        )

    # ---------------- STRING ----------------

    elif dtype == "string":

        df[column] = (
            df[column]
            .astype(str)
        )

    # ---------------- DATETIME ----------------

    elif dtype == "datetime":

        df[column] = pd.to_datetime(
            df[column],
            errors='coerce'
        )

    return df

# =====================================================
# REMOVE OUTLIERS
# =====================================================

def remove_outliers(
    df,
    column
):

    Q1 = df[column].quantile(0.25)

    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR

    upper = Q3 + 1.5 * IQR

    df = df[
        (df[column] >= lower)
        &
        (df[column] <= upper)
    ]

    return df

# =====================================================
# SPELLING MISTAKE SUGGESTIONS
# =====================================================

def spelling_suggestions(
    df,
    column
):

    values = (
        df[column]
        .dropna()
        .astype(str)
        .unique()
    )

    suggestions = {}

    for value in values:

        matches = get_close_matches(
            value,
            values,
            n=3,
            cutoff=0.8
        )

        matches = [
            x for x in matches
            if x != value
        ]

        if len(matches) > 0:

            suggestions[value] = matches

    return suggestions

# =====================================================
# REPLACE VALUES
# =====================================================

def replace_values(
    df,
    column,
    old_value,
    new_value
):

    df[column] = (
        df[column]
        .replace(
            old_value,
            new_value
        )
    )

    return df

# =====================================================
# SEARCH & FILTER
# =====================================================

def search_rows(
    df,
    column,
    value
):

    filtered_df = df[
        df[column]
        .astype(str)
        .str.contains(
            value,
            case=False,
            na=False
        )
    ]

    return filtered_df

# =====================================================
# NULL PERCENTAGE REPORT
# =====================================================

def null_percentage_report(df):

    report = pd.DataFrame({

        "Column": df.columns,

        "Missing Count": (
            df.isnull().sum().values
        ),

        "Missing Percentage": (
            (
                df.isnull().sum()
                / len(df)
            ) * 100
        ).values

    })

    return report

# =====================================================
# CLEANING LOG
# =====================================================

def add_log(message):

    if "logs" not in st.session_state:

        st.session_state.logs = []

    st.session_state.logs.append(message)

# =====================================================
# RENAME COLUMN
# =====================================================

def rename_column(
    df,
    old_name,
    new_name
):

    df = df.rename(
        columns={
            old_name: new_name
        }
    )

    return df

# =====================================================
# QUICK CLEAN
# =====================================================

def quick_clean(df):

    # REMOVE DUPLICATES

    df = df.drop_duplicates()

    # REMOVE WHITESPACE NULLS

    df = df.replace(
        r'^\s*$',
        np.nan,
        regex=True
    )

    # LOWERCASE TEXT

    text_cols = (
        df.select_dtypes(
            include='object'
        ).columns
    )

    for col in text_cols:

        df[col] = (
            df[col]
            .astype(str)
            .str.lower()
            .str.strip()
        )

    return df

