import streamlit as st
import pandas as pd
import numpy as np

from utils.cleaning1 import (
    remove_duplicates,
    handle_missing_values,
    clean_text,
    standardize_date,
    convert_dtype,
    remove_outliers,
    spelling_suggestions,
    replace_values,
    clean_whitespace_nulls,
    null_percentage_report,
    search_rows,
    add_log,
    rename_column,
    quick_clean
)



# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Data Cleaning App",
    layout="wide"
)

st.title("CleanMe")

st.info(
    "Changes are temporary until exported."
)

# =====================================================
# LOAD CSS
# =====================================================

def load_css():

    with open("style.css") as f:

        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css()


# =====================================================
# FILE UPLOAD
# =====================================================

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

# =====================================================
# MAIN APP
# =====================================================

if uploaded_file is not None:

    # SESSION STATE

    if "df" not in st.session_state:

        st.session_state.df = pd.read_csv(
            uploaded_file
        )

    if "original_df" not in st.session_state:

        st.session_state.original_df = (
            st.session_state.df.copy()
        )

    df = st.session_state.df

    original_df = st.session_state.original_df

    # =====================================================
    # SIDEBAR NAVIGATION
    # =====================================================

    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview",
            "Cleaning",
            "Profiling",
            "Export"
        ]
    )

    # =====================================================
    # OVERVIEW
    # =====================================================

    if page == "Overview":

        st.subheader("Dataset Summary")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Rows",
            df.shape[0]
        )

        col2.metric(
            "Columns",
            df.shape[1]
        )

        col3.metric(
            "Missing Values",
            df.isnull().sum().sum()
        )

        col4, col5, col6 = st.columns(3)

        col4.metric(
            "Duplicate Rows",
            df.duplicated().sum()
        )

        col5.metric(
            "Numeric Columns",
            len(
                df.select_dtypes(
                    include=np.number
                ).columns
            )
        )

        col6.metric(
            "Categorical Columns",
            len(
                df.select_dtypes(
                    include='object'
                ).columns
            )
        )

        st.divider()

        st.subheader("Dataset Preview")

        st.dataframe(df.head())

        st.divider()

        # -------------------------------------------------
        # SEARCH & FILTER
        # -------------------------------------------------

        st.subheader("Search Rows")

        search_column = st.selectbox(
            "Select Column",
            df.columns,
            key="search_column"
        )

        search_value = st.text_input(
            "Enter Search Value"
        )

        if search_value:

            filtered_df = (
                search_rows(
                    df,
                    search_column,
                    search_value
                )
            )

            st.dataframe(filtered_df)

    # =====================================================
    # CLEANING
    # =====================================================

    elif page == "Cleaning":
        # =================================================
        # TABS
        # =================================================

        tab1, tab2, tab3, tab4 = st.tabs([
            "Missing Values",
            "Text Cleaning",
            "Column Operations",
            "Advanced Cleaning"
        ])

        # =================================================
        # TAB 1 — MISSING VALUES
        # =================================================

        with tab1:

            with st.expander("Quick Clean"):

                if st.button("Run Quick Clean"):

                    st.session_state.df = quick_clean(df)

                    add_log("Quick clean applied")

                    st.success("Quick clean completed")

            with st.expander("Missing Value Handling"):

                missing_column = st.selectbox(
                    "Select Column",
                    df.columns,
                    key="missing_column"
                )

                missing_method = st.selectbox(
                    "Select Method",
                    [
                        "Drop Rows",
                        "Drop Columns",
                        "Fill Mean",
                        "Fill Median",
                        "Fill Mode",
                        "Custom Value",
                        "Forward Fill",
                        "Backward Fill",
                        "KNN Imputer",
                        "Iterative Imputer"
                    ]
                )

                custom_value = None

                if missing_method == "Custom Value":

                    custom_value = st.text_input(
                        "Enter Custom Value"
                    )

                n_neighbors = 5

                if missing_method == "KNN Imputer":

                    n_neighbors = st.slider(
                        "Select n_neighbors",
                        1,
                        15,
                        5
                    )

                if st.button(
                    "Apply Missing Value Handling"
                ):

                    st.session_state.df = handle_missing_values(
                        df,
                        column=missing_column,
                        method=missing_method,
                        custom_value=custom_value,
                        n_neighbors=n_neighbors
                    )

                    add_log(
                        f"Applied {missing_method} on {missing_column}"
                    )

                    st.success("Missing values handled")

            with st.expander("Clean Empty Spaces"):

                if st.button(
                    "Convert Empty Spaces to Null"
                ):

                    st.session_state.df = (
                        clean_whitespace_nulls(df)
                    )

                    add_log(
                        "Whitespace null cleaning applied"
                    )

                    st.success("Whitespace cleaned")

        # =================================================
        # TAB 2 — TEXT CLEANING
        # =================================================

        with tab2:

            with st.expander("Text Cleaning"):

                text_cols = list(
                    df.select_dtypes(
                        include='object'
                    ).columns
                )

                if len(text_cols) > 0:

                    selected_text_col = st.selectbox(
                        "Select Text Column",
                        text_cols,
                        key="text_column"
                    )

                    lowercase = st.checkbox(
                        "Convert to Lowercase"
                    )

                    remove_spaces = st.checkbox(
                        "Remove Extra Spaces"
                    )

                    remove_punctuation = st.checkbox(
                        "Remove Punctuation"
                    )

                    if st.button(
                        "Apply Text Cleaning"
                    ):

                        st.session_state.df = clean_text(
                            df,
                            selected_text_col,
                            lowercase=lowercase,
                            remove_spaces=remove_spaces,
                            remove_punctuation=remove_punctuation
                        )

                        add_log(
                            "Applied text cleaning"
                        )

                        st.success("Text cleaned")

            with st.expander("Replace Values"):

                replace_col = st.selectbox(
                    "Select Column",
                    df.columns,
                    key="replace_column"
                )

                old_value = st.text_input(
                    "Old Value"
                )

                new_value = st.text_input(
                    "New Value"
                )

                if st.button("Replace Values"):

                    st.session_state.df = replace_values(
                        df,
                        replace_col,
                        old_value,
                        new_value
                    )

                    add_log(
                        f"Replaced {old_value} with {new_value}"
                    )

                    st.success("Values replaced")

            with st.expander("Spelling Suggestions"):

                text_cols = list(
                    df.select_dtypes(
                        include='object'
                    ).columns
                )

                if len(text_cols) > 0:

                    spelling_col = st.selectbox(
                        "Select Column for Spell Check",
                        text_cols,
                        key="spellcheck"
                    )

                    if st.button(
                        "Find Similar Words"
                    ):

                        suggestions = spelling_suggestions(
                            df,
                            spelling_col
                        )

                        if len(suggestions) > 0:

                            for word, matches in suggestions.items():

                                st.warning(
                                    f"{word} → {matches}"
                                )

                        else:

                            st.success(
                                "No spelling suggestions found"
                            )

        # =================================================
        # TAB 3 — COLUMN OPERATIONS
        # =================================================

        with tab3:

            with st.expander("Rename Columns"):

                rename_old = st.selectbox(
                    "Select Column",
                    df.columns,
                    key="rename_old"
                )

                rename_new = st.text_input(
                    "Enter New Column Name"
                )

                if st.button("Rename Column"):

                    st.session_state.df = rename_column(
                        df,
                        rename_old,
                        rename_new
                    )

                    add_log(
                        f"Renamed {rename_old} to {rename_new}"
                    )

                    st.success("Column renamed")

            with st.expander(
                "Remove Irrelevant Columns"
            ):

                remove_cols = st.multiselect(
                    "Select Columns to Remove",
                    df.columns,
                    key="remove_columns"
                )

                if st.button(
                    "Remove Selected Columns"
                ):

                    st.session_state.df = df.drop(
                        columns=remove_cols
                    )

                    add_log(
                        f"Removed columns: {remove_cols}"
                    )

                    st.success(
                        "Selected columns removed"
                    )

            with st.expander(
                "Date Standardization"
            ):

                selected_date_col = st.selectbox(
                    "Select Date Column",
                    df.columns,
                    key="date_column"
                )

                date_format = st.selectbox(
                    "Select Output Format",
                    [
                        "YYYY-MM-DD",
                        "DD-MM-YYYY",
                        "MM/DD/YYYY"
                    ]
                )

                if st.button(
                    "Standardize Date Format"
                ):

                    st.session_state.df = standardize_date(
                        df,
                        selected_date_col,
                        date_format
                    )

                    add_log("Date standardized")

                    st.success("Date standardized")

            with st.expander(
                "Data Type Conversion"
            ):

                selected_dtype_col = st.selectbox(
                    "Select Column",
                    df.columns,
                    key="dtype_column"
                )

                convert_type = st.selectbox(
                    "Convert To",
                    [
                        "int",
                        "float",
                        "string",
                        "datetime"
                    ]
                )

                if st.button(
                    "Convert Data Type"
                ):

                    try:

                        st.session_state.df = convert_dtype(
                            df,
                            selected_dtype_col,
                            convert_type
                        )

                        add_log(
                            f"Converted {selected_dtype_col} to {convert_type}"
                        )

                        st.success(
                            "Data type converted"
                        )

                    except Exception as e:

                        st.error(f"Error: {e}")

        # =================================================
        # TAB 4 — ADVANCED CLEANING
        # =================================================

        with tab4:

            with st.expander(
                "Remove Duplicates"
            ):

                duplicate_count = (
                    df.duplicated().sum()
                )

                st.write(
                    f"Duplicate Rows Found: {duplicate_count}"
                )

                if st.button(
                    "Remove Duplicates"
                ):

                    st.session_state.df = (
                        remove_duplicates(df)
                    )

                    add_log(
                        "Removed duplicate rows"
                    )

                    st.success(
                        "Duplicates removed"
                    )

            with st.expander(
                "Outlier Removal"
            ):

                numeric_cols = list(
                    df.select_dtypes(
                        include=np.number
                    ).columns
                )

                if len(numeric_cols) > 0:

                    selected_outlier_col = st.selectbox(
                        "Select Numeric Column",
                        numeric_cols
                    )

                    if st.button(
                        "Remove Outliers"
                    ):

                        st.session_state.df = remove_outliers(
                            df,
                            selected_outlier_col
                        )

                        add_log(
                            f"Removed outliers from {selected_outlier_col}"
                        )

                        st.success(
                            "Outliers removed"
                        )

            with st.expander(
                "Reset Dataset"
            ):

                if st.button(
                    "Reset to Original Dataset"
                ):

                    st.session_state.df = (
                        st.session_state.original_df.copy()
                    )

                    add_log(
                        "Dataset reset to original"
                    )

                    st.success(
                        "Dataset reset successfully"
                    )
    # =====================================================
    # PROFILING
    # =====================================================

    elif page == "Profiling":

        st.subheader(
            "Data Profiling Dashboard"
        )

        # -------------------------------------------------
        # DATASET INFORMATION
        # -------------------------------------------------

        info_df = pd.DataFrame({

            "Column": df.columns,

            "Data Type": (
                df.dtypes.astype(str)
            ),

            "Missing Values": (
                df.isnull().sum().values
            ),

            "Unique Values": (
                df.nunique().values
            )

        })

        st.dataframe(info_df)

        st.divider()

        # -------------------------------------------------
        # NUMERICAL SUMMARY
        # -------------------------------------------------

        numeric_cols = list(
            df.select_dtypes(
                include=np.number
            ).columns
        )

        if len(numeric_cols) > 0:

            st.subheader(
                "Numerical Summary"
            )

            st.dataframe(
                df[numeric_cols]
                .describe()
                .T
            )

        st.divider()

        # -------------------------------------------------
        # NULL PERCENTAGE REPORT
        # -------------------------------------------------

        st.subheader(
            "Null Percentage Report"
        )

        null_report = (
            null_percentage_report(df)
        )

        st.dataframe(null_report)

        st.divider()

        # -------------------------------------------------
        # AI CLEANING SUGGESTIONS
        # -------------------------------------------------

        st.subheader(
            "AI Cleaning Suggestions"
        )

        suggestions = []

        for col in df.columns:

            missing_percent = (
                df[col].isnull().sum()
                / len(df)
            ) * 100

            if missing_percent > 30:

                suggestions.append(
                    f"Column '{col}' has high missing values."
                )

        duplicate_count = (
            df.duplicated().sum()
        )

        if duplicate_count > 0:

            suggestions.append(
                f"Dataset contains {duplicate_count} duplicate rows."
            )

        for col in (
            df.select_dtypes(
                include='object'
            ).columns
        ):

            unique_ratio = (
                df[col].nunique()
                / len(df)
            )

            if unique_ratio > 0.8:

                suggestions.append(
                    f"Column '{col}' may behave like an ID column."
                )

        if len(suggestions) > 0:

            for suggestion in suggestions:

                st.warning(suggestion)

        else:

            st.success(
                "No major issues detected"
            )

        st.divider()

        # -------------------------------------------------
        # CLEANING HISTORY
        # -------------------------------------------------

        st.subheader(
            "Cleaning History"
        )

        if "logs" in st.session_state:

            for log in st.session_state.logs:

                st.write(
                    f"• {log}"
                )

        else:

            st.info(
                "No cleaning operations performed yet"
            )
        #-------------------------------------------------
        #RESET DATASET
        #-------------------------------------------------

        st.subheader("Reset Dataset")

        if st.button("Reset to Original Dataset"):

            st.session_state.df=(
                st.session_state.original_df.copy()
            )

            add_log(
                "Dataset reset to original"
            )

            st.success(
                "Dataset reset successfully"
            )

        st.divider()
    # =====================================================
    # EXPORT
    # =====================================================

    elif page == "Export":

        st.subheader(
            "Before vs After Comparison"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.write(
                "### Original Dataset"
            )

            st.write(
                f"Rows: {original_df.shape[0]}"
            )

            st.write(
                f"Columns: {original_df.shape[1]}"
            )

        with col2:

            st.write(
                "### Current Dataset"
            )

            st.write(
                f"Rows: {df.shape[0]}"
            )

            st.write(
                f"Columns: {df.shape[1]}"
            )

        st.divider()

        st.subheader(
            "Download Cleaned Dataset"
        )

        csv = (
            df.to_csv(index=False)
        )

        st.download_button(
            label="Download CSV",
            data=csv,
            file_name="cleaned_dataset.csv",
            mime="text/csv"
        )

else:

    st.info(
        "Please upload a CSV file"
    )