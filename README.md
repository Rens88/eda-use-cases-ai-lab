# EDA Use Cases AI Lab

This repository keeps `legacy_code/` as a historical reference. New code should
live outside that folder.

## Simple EDA

Use `simple_eda.py` when you want a quick first look at a CSV, Excel file, or
pandas DataFrame.

### Install Dependencies

```bash
pip install -r requirements.txt
```

### From Python

```python
from simple_eda import simple_eda

result = simple_eda(
    "my_data.csv",
    output_folder="eda_output",
    date_columns=["start_date"],      # optional
    target_column="performance_score" # optional
)

print(result["overview"])
print(result["column_summary"])
```

### From The Terminal

```bash
python simple_eda.py my_data.csv
python simple_eda.py my_data.csv --date-columns start_date --target-column performance_score
```

The function saves readable CSV summaries and basic plots in `eda_output/` by
default. It also returns pandas DataFrames so you can keep exploring in Python.

## Sports CSV Readers

Use `read_sports_csv.py` for the semicolon-separated exports from the sports
tracking system.

```python
from read_sports_csv import read_session_summary_csv, read_event_detail_csv

summary = read_session_summary_csv("secret_data/session-summary.csv")
events = read_event_detail_csv("secret_data/event-details.csv")

print(summary.head())
print(events.head())
```

`read_session_summary_csv()` is for files with one normal header row.
`read_event_detail_csv()` is for files where rows 1-5 describe event-specific
columns and the actual data starts on row 6.
