"""
Beginner-friendly exploratory data analysis helper.

Use it from Python:

    from simple_eda import simple_eda
    result = simple_eda("my_data.csv")
    result["column_summary"]

Or run it from the terminal:

    python simple_eda.py my_data.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
except ImportError as exc:
    raise ImportError(
        "simple_eda requires pandas, numpy, and matplotlib. "
        "Install them with: pip install -r requirements.txt"
    ) from exc


def simple_eda(
    data,
    output_folder="eda_output",
    date_columns=None,
    target_column=None,
    max_categories=10,
    max_plots=12,
    make_plots=True,
    show_plots=False,
    verbose=True,
):
    """Run a practical first-pass exploratory data analysis.

    Parameters
    ----------
    data : pandas.DataFrame or str/pathlib.Path
        A pandas DataFrame, CSV file path, or Excel file path.
    output_folder : str/pathlib.Path or None
        Where summary CSV files and plots are saved. Use None to skip saving.
    date_columns : str or list[str], optional
        Column name(s) that should be parsed as dates.
    target_column : str, optional
        Optional outcome column. If numeric, correlations with it are reported.
    max_categories : int
        Number of most common values to keep for text/category columns.
    max_plots : int
        Maximum number of numeric and category columns to plot.
    make_plots : bool
        Whether to create basic plots.
    show_plots : bool
        Whether to show plots on screen. False is best for scripts.
    verbose : bool
        Whether to print short progress messages.

    Returns
    -------
    dict
        Contains the loaded data plus summary tables:
        data, overview, column_summary, numeric_summary, category_summary,
        correlations, target_correlations, saved_files, and saved_plots.
    """

    df, source = _load_data(data)
    if df.empty:
        raise ValueError("The data has no rows. Please provide a non-empty table.")

    date_columns = _as_list(date_columns)
    _check_columns_exist(df, date_columns, "date_columns")

    if target_column is not None and target_column not in df.columns:
        raise ValueError(f"target_column '{target_column}' is not in the data.")

    for column in date_columns:
        df[column] = pd.to_datetime(df[column], errors="coerce")

    output_path = _prepare_output_folder(output_folder)
    plots_path = output_path / "plots" if output_path is not None and make_plots else None
    if plots_path is not None:
        plots_path.mkdir(parents=True, exist_ok=True)

    numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
    date_columns_found = df.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns.tolist()
    category_columns = [
        column for column in df.columns
        if column not in numeric_columns and column not in date_columns_found
    ]

    overview = _make_overview(df, source, numeric_columns, date_columns_found, category_columns)
    column_summary = _make_column_summary(df, numeric_columns, date_columns_found)
    numeric_summary = _make_numeric_summary(df, numeric_columns)
    category_summary = _make_category_summary(df, category_columns, max_categories)
    correlations = _make_correlations(df, numeric_columns)
    target_correlations = _make_target_correlations(
        correlations, target_column, numeric_columns
    )

    saved_files = _save_tables(
        output_path,
        {
            "overview": overview,
            "column_summary": column_summary,
            "numeric_summary": numeric_summary,
            "category_summary": category_summary,
            "correlations": correlations,
            "target_correlations": target_correlations,
        },
    )

    saved_plots = []
    if make_plots:
        saved_plots = _make_plots(
            df,
            correlations,
            numeric_columns,
            category_columns,
            plots_path,
            max_categories,
            max_plots,
            show_plots,
            verbose,
        )

    result = {
        "data": df,
        "overview": overview,
        "column_summary": column_summary,
        "numeric_summary": numeric_summary,
        "category_summary": category_summary,
        "correlations": correlations,
        "target_correlations": target_correlations,
        "saved_files": saved_files,
        "saved_plots": saved_plots,
    }

    if verbose:
        print("\nSimple EDA finished.")
        print(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")
        print("Open result['column_summary'] to inspect every column.")
        if output_path is not None:
            print(f"Saved output to: {output_path}")

    return result


def _load_data(data):
    if isinstance(data, pd.DataFrame):
        return data.copy(), "DataFrame"

    data_path = Path(data)
    if not data_path.exists():
        raise FileNotFoundError(f"Could not find the data file: {data_path}")

    suffix = data_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(data_path), str(data_path)
    if suffix in [".xls", ".xlsx"]:
        try:
            return pd.read_excel(data_path), str(data_path)
        except ImportError as exc:
            raise ImportError(
                "Reading Excel files requires openpyxl or xlrd. "
                "Install dependencies with: pip install -r requirements.txt"
            ) from exc

    raise ValueError("Please provide a pandas DataFrame, CSV file, or Excel file.")


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def _check_columns_exist(df, columns, argument_name):
    missing = [column for column in columns if column not in df.columns]
    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(f"{argument_name} contains unknown column(s): {missing_text}")


def _prepare_output_folder(output_folder):
    if output_folder is None:
        return None

    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def _make_overview(df, source, numeric_columns, date_columns, category_columns):
    return pd.DataFrame([{
        "source": source,
        "rows": df.shape[0],
        "columns": df.shape[1],
        "numeric_columns": len(numeric_columns),
        "date_columns": len(date_columns),
        "text_or_category_columns": len(category_columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing_values": int(df.isna().sum().sum()),
    }])


def _make_column_summary(df, numeric_columns, date_columns):
    rows = []

    for column in df.columns:
        non_missing = df[column].dropna()
        row = {
            "column": column,
            "data_type": str(df[column].dtype),
            "missing_count": int(df[column].isna().sum()),
            "missing_percent": round(df[column].isna().mean() * 100, 2),
            "unique_values": int(df[column].nunique(dropna=True)),
            "example_values": ", ".join(non_missing.astype(str).head(3).tolist()),
        }

        if column in numeric_columns:
            row.update({
                "mean": df[column].mean(),
                "median": df[column].median(),
                "minimum": df[column].min(),
                "maximum": df[column].max(),
                "standard_deviation": df[column].std(),
            })
        elif column in date_columns:
            row.update({
                "minimum": df[column].min(),
                "maximum": df[column].max(),
            })

        rows.append(row)

    return pd.DataFrame(rows)


def _make_numeric_summary(df, numeric_columns):
    if not numeric_columns:
        return pd.DataFrame()
    return df[numeric_columns].describe().transpose()


def _make_category_summary(df, category_columns, max_categories):
    rows = []

    for column in category_columns:
        counts = df[column].value_counts(dropna=False).head(max_categories)
        for value, count in counts.items():
            rows.append({
                "column": column,
                "value": value,
                "count": int(count),
                "percent": round(count / len(df) * 100, 2),
            })

    return pd.DataFrame(rows)


def _make_correlations(df, numeric_columns):
    if len(numeric_columns) < 2:
        return pd.DataFrame()
    return df[numeric_columns].corr(numeric_only=True)


def _make_target_correlations(correlations, target_column, numeric_columns):
    if target_column is None or target_column not in numeric_columns or correlations.empty:
        return pd.DataFrame()

    return (
        correlations[target_column]
        .drop(index=target_column)
        .dropna()
        .sort_values(key=lambda values: values.abs(), ascending=False)
        .rename("correlation_with_target")
        .reset_index()
        .rename(columns={"index": "column"})
    )


def _save_tables(output_path, tables):
    if output_path is None:
        return {}

    saved_files = {}
    tables_with_useful_index = {"numeric_summary", "correlations"}
    for name, table in tables.items():
        file_path = output_path / f"{name}.csv"
        table.to_csv(file_path, index=name in tables_with_useful_index)
        saved_files[name] = str(file_path)
    return saved_files


def _make_plots(
    df,
    correlations,
    numeric_columns,
    category_columns,
    plots_path,
    max_categories,
    max_plots,
    show_plots,
    verbose,
):
    if plots_path is None and not show_plots:
        if verbose:
            print("Skipping plots because output_folder is None and show_plots is False.")
        return []

    saved_plots = []
    saved_plots.extend(_plot_missing_values(df, plots_path, show_plots))

    for column in numeric_columns[:max_plots]:
        saved_plots.extend(_plot_numeric_column(df, column, plots_path, show_plots))

    for column in category_columns[:max_plots]:
        saved_plots.extend(
            _plot_category_column(df, column, plots_path, max_categories, show_plots)
        )

    if len(numeric_columns) >= 2:
        saved_plots.extend(_plot_correlations(correlations, plots_path, show_plots))

    return saved_plots


def _plot_missing_values(df, plots_path, show_plots):
    missing_counts = df.isna().sum()
    missing_counts = missing_counts[missing_counts > 0].sort_values(ascending=False)
    if missing_counts.empty:
        return []

    ax = missing_counts.plot(kind="bar", figsize=(10, 5))
    ax.set_title("Missing values per column")
    ax.set_ylabel("Missing values")
    ax.figure.tight_layout()
    return _finish_plot(ax.figure, plots_path, "missing_values.png", show_plots)


def _plot_numeric_column(df, column, plots_path, show_plots):
    values = df[column].dropna()
    if values.empty:
        return []

    ax = values.plot(kind="hist", bins=30, figsize=(8, 5))
    ax.set_title(f"Distribution of {column}")
    ax.set_xlabel(column)
    ax.figure.tight_layout()
    return _finish_plot(ax.figure, plots_path, f"hist_{_safe_file_name(column)}.png", show_plots)


def _plot_category_column(df, column, plots_path, max_categories, show_plots):
    counts = (
        df[column]
        .astype("object")
        .fillna("(missing)")
        .value_counts()
        .head(max_categories)
    )
    if counts.empty:
        return []

    ax = counts.sort_values().plot(kind="barh", figsize=(8, 5))
    ax.set_title(f"Most common values in {column}")
    ax.set_xlabel("Rows")
    ax.figure.tight_layout()
    return _finish_plot(ax.figure, plots_path, f"bar_{_safe_file_name(column)}.png", show_plots)


def _plot_correlations(correlations, plots_path, show_plots):
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(correlations, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(correlations.columns)))
    ax.set_xticklabels(correlations.columns, rotation=90)
    ax.set_yticks(range(len(correlations.index)))
    ax.set_yticklabels(correlations.index)
    ax.set_title("Correlation between numeric columns")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    return _finish_plot(fig, plots_path, "correlations.png", show_plots)


def _finish_plot(figure, plots_path, file_name, show_plots):
    saved = []
    if plots_path is not None:
        plot_path = plots_path / file_name
        figure.savefig(plot_path, dpi=150)
        saved.append(str(plot_path))

    if show_plots:
        plt.show()

    plt.close(figure)
    return saved


def _safe_file_name(value):
    cleaned = []
    for character in str(value):
        if character.isalnum():
            cleaned.append(character)
        else:
            cleaned.append("_")
    return "".join(cleaned).strip("_")[:80] or "column"


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Run simple exploratory data analysis on a CSV or Excel file."
    )
    parser.add_argument("data_file", help="Path to a CSV, XLS, or XLSX file.")
    parser.add_argument(
        "--output-folder",
        default="eda_output",
        help="Folder for summary CSV files and plots. Default: eda_output",
    )
    parser.add_argument(
        "--date-columns",
        nargs="*",
        default=None,
        help="Optional column names to parse as dates.",
    )
    parser.add_argument(
        "--target-column",
        default=None,
        help="Optional numeric target column for correlation ranking.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Create summary CSV files without plots.",
    )
    return parser


if __name__ == "__main__":
    args = _build_parser().parse_args()
    simple_eda(
        args.data_file,
        output_folder=args.output_folder,
        date_columns=args.date_columns,
        target_column=args.target_column,
        make_plots=not args.no_plots,
    )
