import argparse
import csv
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import BadZipFile

OUTPUT_COLUMN = "model_output"
NLI_LABELS = ("entailment", "contradiction", "neutral")
BATCH_SIZE = 32


def score_rows(
    rows: Iterable[Sequence[object]], endpoint: str
) -> tuple[int, dict[int, str]]:
    rows = iter(rows)
    header = list(next(rows, ()))
    for column in ("premise", "hypothesis", "label"):
        if header.count(column) != 1:
            raise ValueError(f"Expected exactly one '{column}' column")
    if header.count(OUTPUT_COLUMN) > 1:
        raise ValueError(f"Found duplicate '{OUTPUT_COLUMN}' columns")

    premise_column = header.index("premise")
    hypothesis_column = header.index("hypothesis")
    output_column = header.index(OUTPUT_COLUMN) if OUTPUT_COLUMN in header else len(header)
    pairs = {}
    for row_number, row in enumerate(rows, start=2):
        if all(value in (None, "") for value in row):
            continue
        if len(row) != len(header):
            raise ValueError(f"Row {row_number} has a different number of columns than the header")
        premise, hypothesis = row[premise_column], row[hypothesis_column]
        if not all(isinstance(text, str) and text.strip() for text in (premise, hypothesis)):
            raise ValueError(f"Row {row_number} requires text in 'premise' and 'hypothesis'")
        pairs[row_number] = {"premise": premise, "hypothesis": hypothesis}

    row_numbers = list(pairs)
    predictions = {}
    for start in range(0, len(row_numbers), BATCH_SIZE):
        batch = row_numbers[start : start + BATCH_SIZE]
        request = Request(
            endpoint,
            data=json.dumps({"pairs": [pairs[row] for row in batch]}, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=120) as response:
            payload = json.load(response)
        labels = payload.get("labels") if isinstance(payload, dict) else None
        if not isinstance(labels, list) or len(labels) != len(batch) or any(
            label not in NLI_LABELS for label in labels
        ):
            raise ValueError(f"Invalid API predictions for rows {batch[0]}–{batch[-1]}")
        predictions.update(zip(batch, labels))
    return output_column, predictions


def score_csv(source: Path, destination: Path, endpoint: str) -> None:
    with source.open(encoding="utf-8-sig", newline="") as stream:
        delimiter = csv.Sniffer().sniff(stream.readline(), delimiters=",\t;").delimiter
        stream.seek(0)
        rows = list(csv.reader(stream, delimiter=delimiter, strict=True))

    column, predictions = score_rows(rows, endpoint)
    rows[0][column : column + 1] = [OUTPUT_COLUMN]
    for row_number, label in predictions.items():
        rows[row_number - 1][column : column + 1] = [label]
    with destination.open("w", encoding="utf-8-sig", newline="") as stream:
        csv.writer(stream, delimiter=delimiter).writerows(rows)


def score_xlsx(source: Path, destination: Path, endpoint: str) -> None:
    try:
        from openpyxl import load_workbook
    except ImportError as error:
        raise SystemExit("XLSX support requires openpyxl. Install it with: python -m pip install openpyxl") from error

    workbook = load_workbook(source)
    sheet = workbook.worksheets[0]
    column, predictions = score_rows(sheet.values, endpoint)
    sheet.cell(1, column + 1, OUTPUT_COLUMN)
    for row_number, label in predictions.items():
        sheet.cell(row_number, column + 1, label)
    workbook.save(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description="Add NLI predictions to a CSV or XLSX dataset.")
    parser.add_argument("input", type=Path, help="File with premise, hypothesis and label columns")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Base URL of the Contra Detect API")
    args = parser.parse_args()

    source = args.input
    scorers = {".csv": score_csv, ".xlsx": score_xlsx}
    scorer = scorers.get(source.suffix.lower())
    if scorer is None:
        parser.error("The input must be a .csv or .xlsx file")

    output = source.with_name(f"{source.stem}_scored{source.suffix}")
    endpoint = f"{args.base_url.rstrip('/')}/api/v1/nli/predict"
    try:
        with TemporaryDirectory(dir=source.parent) as temp_dir:
            staged = Path(temp_dir) / output.name
            scorer(source, staged, endpoint)
            staged.replace(output)
    except (OSError, ValueError, csv.Error, BadZipFile) as error:
        raise SystemExit(f"Could not score {source}: {error}") from error
    print(output)


if __name__ == "__main__":
    main()
