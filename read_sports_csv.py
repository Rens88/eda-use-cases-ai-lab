"""
Simple readers for semicolon-separated sports tracking CSV exports.

The functions return pandas DataFrames, so you can immediately inspect,
filter, plot, or pass the data into simple_eda.simple_eda.
"""

from __future__ import annotations

import csv
from pathlib import Path

try:
    import pandas as pd
except ImportError as exc:
    raise ImportError(
        "read_sports_csv requires pandas. Install dependencies with: "
        "pip install -r requirements.txt"
    ) from exc


def read_session_summary_csv(file_path):
    """Read a session summary CSV with one header row.

    This matches files that start like:

        Name;Player ID;Group Id;Group name;League ID;Session ID;...

    Parameters
    ----------
    file_path : str or pathlib.Path
        Path to the CSV file.

    Returns
    -------
    pandas.DataFrame
        The cleaned table.
    """

    df = pd.read_csv(
        file_path,
        sep=";",
        encoding="utf-8-sig",
        na_values=["", "NA", "N/A", "null"],
    )

    df = _clean_column_names(df)
    df = _drop_empty_rows_and_columns(df)
    df = _convert_known_datetime_columns(df)

    return df


def read_event_detail_csv(file_path):
    """Read an event-detail CSV where the actual data starts on row 6.

    This matches files that start like:

        Timestamp (ms);Timestamp in local format;Player ID;Name;Event type;;;;;;;
        ;;;;Hockey Exertions;Duration (s);...
        ;;;;Skating Accelerations;Duration (s);...
        ;;;;Skating Decelerations;Duration (s);...
        ;;;;Sprints;Duration (s);...
        1,77253E+12;03/03/2026, 09:34:15 AM;71;;Sprint;...

    The first five rows describe different event layouts. This function checks
    each row's Event type and uses the matching header row for the detail
    columns.

    Parameters
    ----------
    file_path : str or pathlib.Path
        Path to the CSV file.

    Returns
    -------
    pandas.DataFrame
        The cleaned event table.
    """

    rows = _read_semicolon_rows(file_path)

    if len(rows) < 6:
        raise ValueError("Expected at least 6 rows: 5 header rows and then data.")

    df = _build_event_detail_dataframe(rows)
    df = _drop_empty_rows_and_columns(df)
    df = _convert_number_like_columns(df)

    if "Timestamp in local format" in df.columns:
        df["Timestamp in local format"] = pd.to_datetime(
            df["Timestamp in local format"],
            errors="coerce",
            dayfirst=True,
        )

    return df


def _clean_column_names(df):
    df = df.copy()
    df.columns = [_clean_text(column) for column in df.columns]
    return df


def _drop_empty_rows_and_columns(df):
    df = df.copy()
    df = df.replace("", pd.NA)
    df = df.dropna(axis=0, how="all")
    df = df.dropna(axis=1, how="all")
    return df.reset_index(drop=True)


def _convert_known_datetime_columns(df):
    df = df.copy()

    for column in df.columns:
        lower_column = column.lower()
        is_date_column = "date" in lower_column
        is_datetime_column = (
            ("begin" in lower_column or "end" in lower_column)
            and "time" not in lower_column
        )
        if is_date_column or is_datetime_column:
            converted = pd.to_datetime(df[column], errors="coerce", dayfirst=True)
            if converted.notna().any():
                df[column] = converted

    return df


def _read_semicolon_rows(file_path):
    file_path = Path(file_path)
    with file_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.reader(csv_file, delimiter=";")
        rows = [row for row in reader]

    if not rows:
        raise ValueError(f"The file is empty: {file_path}")

    widest_row = max(len(row) for row in rows)
    return [row + [""] * (widest_row - len(row)) for row in rows]


def _build_event_detail_dataframe(rows):
    first_header = [_clean_text(value) for value in rows[0]]
    detail_headers = rows[1:5]
    data_rows = rows[5:]
    base_column_numbers = [
        column_number
        for column_number, name in enumerate(first_header)
        if name
    ]
    event_type_column_number = _find_event_type_column(first_header)

    records = []
    for data_row in data_rows:
        event_type = _clean_text(data_row[event_type_column_number])
        matching_header = _find_matching_event_header(
            detail_headers,
            event_type_column_number,
            event_type,
        )

        record = {}
        for column_number in base_column_numbers:
            record[first_header[column_number]] = _clean_text(data_row[column_number])

        for column_number, value in enumerate(data_row):
            if column_number in base_column_numbers:
                continue

            detail_name = ""
            if matching_header is not None:
                detail_name = _clean_text(matching_header[column_number])

            if not detail_name:
                detail_name = f"detail_{column_number - len(base_column_numbers) + 1}"

            record[detail_name] = _clean_text(value)

        records.append(record)

    return pd.DataFrame(records)


def _find_event_type_column(first_header):
    for column_number, name in enumerate(first_header):
        if name.lower() == "event type":
            return column_number
    raise ValueError("Could not find an 'Event type' column in the first header row.")


def _find_matching_event_header(detail_headers, event_type_column_number, event_type):
    for header in detail_headers:
        header_event_type = _clean_text(header[event_type_column_number])
        if _event_names_match(header_event_type, event_type):
            return header
    return None


def _event_names_match(header_event_type, data_event_type):
    header_name = _normalise_event_name(header_event_type)
    data_name = _normalise_event_name(data_event_type)
    return header_name == data_name


def _normalise_event_name(value):
    cleaned = "".join(character for character in value.lower() if character.isalnum())
    return cleaned[:-1] if cleaned.endswith("s") else cleaned


def _convert_number_like_columns(df):
    df = df.copy()

    for column in df.columns:
        converted = pd.to_numeric(
            df[column].astype(str).str.replace(",", ".", regex=False),
            errors="coerce",
        )

        has_number = converted.notna().any()
        original_has_text = df[column].notna().any()
        if has_number and original_has_text:
            number_share = converted.notna().sum() / df[column].notna().sum()
            if number_share >= 0.9:
                df[column] = converted

    return df


def _clean_text(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


if __name__ == "__main__":
    fname = 'ai-lab-ssc-export-Training_03032026'
    fname = 'ai-lab-ssc-export-Training_03032026 (1)'
    example_file = Path(f"secret_data/{fname}.csv")
    example_output_file = Path(f"secret_data/{fname}_cleaned.csv")
    if example_file.exists():
        data = read_session_summary_csv(example_file)
        data.to_csv(example_output_file, index=False)
        print(data.head())
    else:
        print("Import this file and call read_session_summary_csv() or read_event_detail_csv().")
