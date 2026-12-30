"""
=============================================================================
MODULE 3: AUTOMATED DATA TYPE FIXER (src/dtype_fixer.py)
=============================================================================
HOW TO UNDERSTAND THIS FILE IN 30 SECONDS:
  CSV files store everything as plain text strings. This module fixes incorrect types:
    1. Booleans: Converts 'yes'/'no', 'true'/'false', 'Y'/'N' into 1 and 0.
    2. Formatted Numbers: Strips '$', '€', '%', commas, and handles accounting brackets like '(100)' -> -100.
    3. Leading Zeros Protection: Keeps ZIP codes like '07030' as text so the zero isn't destroyed!
    4. Deferred Nulls: If a number column has 'NA' or '?' text tokens, we defer it to the missing-value
       step so those tokens are handled properly rather than corrupted into NaNs immediately.
    5. Plan Export: Saves 'dtype_plan.json' and applies identical rules to the test split.
=============================================================================
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from langchain_core.tools import tool

from src_tabular.config import OUT_DIR

# Conversion thresholds
PARSE_MIN = 0.98
DATE_MIN = 0.95

# Do not interpret 0/1 as words representing Boolean values
BOOL_TRUE = {"true", "yes", "y", "t"}
BOOL_FALSE = {"false", "no", "n", "f"}

DISGUISED_NULL_STRINGS = {
    "na", "n/a", "#n/a", "nan", "null", "none",
    "unknown", "missing", "undefined", "not available",
    "tbd", "?", "-", "--"
}

_BASES = [
    "%Y-%m-%d", "%Y/%m/%d",
    "%d/%m/%Y", "%m/%d/%Y",
    "%d-%m-%Y", "%m-%d-%Y",
    "%d.%m.%Y", "%m.%d.%Y",
    "%d %b %Y", "%d %B %Y",
    "%b %d, %Y", "%B %d, %Y"
]

DATE_FORMATS = [
    base + suffix
    for base in _BASES
    for suffix in ("", " %H:%M", " %H:%M:%S")
] + [
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M:%SZ"
]
def read_raw(path: str) -> pd.DataFrame:
    """
    Preserve disguised missing-value tokens.

    Truly empty cells become NaN.
    Values such as 'NA', 'None', '?' remain strings
    for the missing-value module to interpret.
    """

    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(
                path,
                keep_default_na=False,
                na_values=[""],
                encoding=encoding
            )

        except UnicodeDecodeError:
            continue

    raise ValueError(
        "Could not decode file using supported encodings."
    )
# ---------------------------------------------------------------------------
# 1. HELPER: NUMBER CLEANING
# ---------------------------------------------------------------------------
def clean_numeric_text(series: pd.Series, decimal_comma: bool = False) -> pd.Series:
    """
    Cleans formatted number strings:
      - Accounting brackets: '(250.50)' -> '-250.50'
      - Symbols: Strips '$', '€', '£', '₹', '%', and spaces
      - Commas: Strips thousands separators, or handles European decimals ('12,50' -> '12.50')
    """
    text = series.astype(str).str.strip()
    
    # Convert accounting brackets (100) -> -100
    text = text.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    
    # Remove currency symbols, percent signs, and spaces
    text = text.str.replace(r"[\s$€£₹%]", "", regex=True)

    if decimal_comma:
        # European format: '1.250,50' -> remove dots, replace comma with dot
        text = text.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    else:
        # US format: '1,250.50' -> remove commas
        text = text.str.replace(",", "", regex=False)

    return pd.to_numeric(text, errors="coerce").replace([np.inf, -np.inf], np.nan)


def looks_like_id_or_zip(series_text: pd.Series) -> bool:
    """
    Detect identifier-like numeric strings.

    Protects:
    - Leading-zero codes
    - Fixed-width numeric identifiers
    - Highly unique numeric identifiers
    """

    series_text = series_text.dropna().astype(str).str.strip()

    if series_text.empty:
        return False

    # Leading-zero protection
    if series_text.str.match(r"^0\d").mean() >= 0.01:
        return True

    # All values must contain digits only
    digits = series_text.str.fullmatch(r"\d+")

    if not digits.all():
        return False

    fixed_width = (
        series_text.str.len().nunique() == 1
        and series_text.str.len().iloc[0] >= 5
        and series_text.nunique() > 20
    )

    high_uniqueness = (
        series_text.nunique() / len(series_text) > 0.95
    )

    return bool(fixed_width or high_uniqueness)

def detect_decimal_style(series: pd.Series) -> str:
    """
    Detect whether numbers use decimal dots or decimal commas.
    """

    comma_values = series[
        series.str.contains(",", regex=False)
    ]

    if comma_values.empty:
        return "."

    european_pattern = (
        r"^-?\d{1,3}(\.\d{3})*,\d+$"
        r"|^-?\d+,\d{1,2}$"
    )

    european_matches = comma_values.str.match(european_pattern)

    if european_matches.mean() >= 0.5:
        return ","

    return "."


def swap_day_month_format(fmt: str) -> str:
    """
    Generate the equivalent date format with day/month swapped.
    """

    return (
        fmt.replace("%d", "@")
           .replace("%m", "%d")
           .replace("@", "%m")
    )


def best_date_format(
    series: pd.Series,
    sample_size: int = 5000
) -> tuple[str | None, bool]:
    """
    Find the date format that parses the largest share of values.

    Returns:
        best_format
        ambiguous

    Ambiguous means day/month and month/day formats
    explain the data almost equally well.
    """

    sample = series.head(sample_size)

    scores = []

    for fmt in DATE_FORMATS:

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            parsed = pd.to_datetime(
                sample,
                format=fmt,
                errors="coerce"
            )

        score = parsed.notna().mean()

        scores.append((score, fmt))

    scores.sort(reverse=True)

    best_score, best_format = scores[0]
    second_score, second_format = scores[1]

    if best_score < DATE_MIN:
        return None, False

    opposite_format = swap_day_month_format(best_format)

    ambiguous = (
        second_score >= best_score - 0.005
        and second_format == opposite_format
        and second_format != best_format
    )

    return best_format, ambiguous

# ---------------------------------------------------------------------------
# 2. COLUMN TYPE INFERENCE
# ---------------------------------------------------------------------------
def infer_conversion(series: pd.Series) -> dict | None:
    """
    Infer a safe conversion plan from a column.

    Possible outcomes:
    - int: whole-number floats
    - bool: yes/no or true/false strings
    - numeric: formatted numbers
    - datetime: recognized date format
    - flag: suspicious ID or ambiguous date
    - deferred: hidden null tokens
    - None: no conversion needed
    """

    # Already correctly typed
    if (
        pd.api.types.is_bool_dtype(series)
        or pd.api.types.is_datetime64_any_dtype(series)
    ):
        return None

    # Handle native numeric columns
    if pd.api.types.is_numeric_dtype(series):

        values = series.dropna()

        if (
            len(values) > 0
            and not series.isna().any()
            and pd.api.types.is_float_dtype(series)
            and (values % 1 == 0).all()
            and values.abs().max() < 1e15
        ):
            return {
                "kind": "int",
                "why": "all values are whole numbers"
            }

        return None

    # Inspect text columns
    data = series.dropna().astype(str).str.strip()
    data = data[data != ""]

    if len(data) < 5:
        return None

    lowered = data.str.lower()

    is_null_token = lowered.isin(DISGUISED_NULL_STRINGS)

    real_values = data[~is_null_token]
    real_values_low = lowered[~is_null_token]

    if len(real_values) < 5:
        return None

    found_tokens = sorted(set(lowered[is_null_token]))

    def defer_if_null_tokens(plan: dict) -> dict:

        if found_tokens:
            return {
                "kind": "deferred",
                "tokens": found_tokens,
                "target": plan["kind"]
            }

        return plan

    # -------------------------------------------------
    # 1. Boolean detection
    # -------------------------------------------------

    unique_values = set(real_values_low.unique())

    if (
        len(unique_values) == 2
        and unique_values & BOOL_TRUE
        and unique_values & BOOL_FALSE
        and unique_values <= (BOOL_TRUE | BOOL_FALSE)
    ):

        bool_map = {
            value: int(value in BOOL_TRUE)
            for value in unique_values
        }

        return defer_if_null_tokens({
            "kind": "bool",
            "map": bool_map,
            "why": "yes/no or true/false style values"
        })

    # -------------------------------------------------
    # 2. Numeric detection
    # -------------------------------------------------

    decimal_style = detect_decimal_style(real_values)

    cleaned_numbers = clean_numeric_text(
        real_values,
        decimal_comma=(decimal_style == ",")
    )

    numeric_share = cleaned_numbers.notna().mean()

    if numeric_share >= PARSE_MIN:

        if looks_like_id_or_zip(real_values):
            return {
                "kind": "flag",
                "why": "identifier-like values; kept as text"
            }

        bad_values = real_values[cleaned_numbers.isna()]

        return defer_if_null_tokens({
            "kind": "numeric",
            "decimal_comma": decimal_style == ",",
            "n_bad": int(len(bad_values)),
            "bad": sorted(set(bad_values))[:3],
            "why": f"{numeric_share:.1%} of values parse as numbers"
        })

    # -------------------------------------------------
    # 3. Datetime detection
    # -------------------------------------------------

    has_digits = real_values.str.contains(r"\d").mean() >= 0.90

    numeric_share_for_date = (
        pd.to_numeric(real_values, errors="coerce").notna().mean()
    )

    if has_digits and numeric_share_for_date < 0.50:

        date_format, ambiguous = best_date_format(real_values)

        if ambiguous:
            return {
                "kind": "flag",
                "why": "ambiguous day/month date format; kept as text"
            }

        if date_format:

            return defer_if_null_tokens({
                "kind": "datetime",
                "format": date_format,
                "why": f"values parse as dates ({date_format})"
            })

    return None


# ---------------------------------------------------------------------------
# 3. APPLYING TYPE CONVERSIONS
# ---------------------------------------------------------------------------
def apply_conversion(
    series: pd.Series,
    plan: dict
) -> pd.Series:
    """
    Apply a previously inferred conversion plan.
    """

    kind = plan["kind"]

    if kind == "int":
        return series.astype("int64")

    text_series = series.astype(str).str.strip()

    if kind == "bool":

        return (
            text_series
            .str.lower()
            .map(plan["map"])
        )

    if kind == "numeric":

        return clean_numeric_text(
            text_series,
            decimal_comma=plan.get("decimal_comma", False)
        )

    if kind == "datetime":

        return pd.to_datetime(
            text_series,
            format=plan["format"],
            errors="coerce"
        )

    return series


def apply_dtype_plan(
    df: pd.DataFrame,
    plan: dict
) -> pd.DataFrame:
    """
    Replay the training conversion plan on another DataFrame.
    """

    result = df.copy()

    for column, rule in plan.items():

        if column in result.columns:

            result[column] = apply_conversion(
                result[column],
                rule
            )

    return result


def _looks_like_date(series: pd.Series) -> bool:

    sample = series.head(200).astype(str)

    if pd.to_numeric(sample, errors="coerce").notna().mean() > 0.5:
        return False

    if sample.str.contains(r"\d").mean() < 0.9:
        return False

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        return (
            pd.to_datetime(sample, errors="coerce")
            .notna()
            .mean() >= 0.9
        )


def col_type(series: pd.Series) -> str:
    """
    Classify a column for the pipeline configuration.
    """

    n = len(series)
    unique_count = series.nunique(dropna=True)

    if unique_count == 0:
        return "empty"

    if pd.api.types.is_bool_dtype(series) or unique_count <= 2:
        return "binary"

    if pd.api.types.is_numeric_dtype(series):

        if (
            pd.api.types.is_integer_dtype(series)
            and n > 0
            and unique_count / n > 0.95
        ):
            return "id"

        return (
            "numeric_discrete"
            if unique_count <= 10
            else "numeric_continuous"
        )

    data = series.dropna().astype(str)

    if _looks_like_date(data):
        return "datetime"

    if n > 0 and unique_count / n > 0.95:
        return "id"

    if (
        len(data) > 0
        and data.str.len().mean() >= 30
        and unique_count / max(n, 1) > 0.5
    ):
        return "text"

    return (
        "categorical_low"
        if unique_count <= 20
        else "categorical_high"
    )


# ---------------------------------------------------------------------------
# 4. MAIN AGENT TOOL: fix_dtypes
# ---------------------------------------------------------------------------
@tool
def fix_dtypes(path: str, target: str = "") -> str:
    """
    Detect and fix incorrect data types.

    Decisions are made using training data only.
    The same plan is applied to test data.

    Supports:
    - Boolean strings
    - Formatted numeric strings
    - Whole-number floats
    - Explicit date formats
    - Identifier protection
    - Deferred null tokens

    Saves converted train/test files and updated config.
    """

    cfg = None

    # -------------------------------------------------
    # 1. Load input
    # -------------------------------------------------

    if path.endswith(".json"):

        cfg = json.loads(
            Path(path).read_text(encoding="utf-8")
        )

        train = read_raw(cfg["train"])
        test = read_raw(cfg["test"])

        target = cfg.get("target", target)

    else:

        train = read_raw(path)
        test = None

    # -------------------------------------------------
    # 2. Infer conversion plan from training data only
    # -------------------------------------------------

    plan = {}
    flags = []

    for column in train.columns:

        rule = infer_conversion(train[column])

        if rule is None:
            continue

        if rule["kind"] in ("flag", "deferred"):

            flags.append((column, rule))

        elif not (
            column == target
            and rule["kind"] in ("bool", "datetime")
        ):

            plan[column] = rule

    # -------------------------------------------------
    # 3. Apply plan to training data
    # -------------------------------------------------

    log = []

    for column, rule in plan.items():

        before_dtype = str(train[column].dtype)
        missing_before = int(train[column].isna().sum())

        train[column] = apply_conversion(
            train[column],
            rule
        )

        missing_after = int(train[column].isna().sum())

        newly_missing = max(
            0,
            missing_after - missing_before
        )

        message = (
            f"'{column}': {before_dtype} -> "
            f"{train[column].dtype} ({rule['why']})"
        )

        if newly_missing > 0:

            message += (
                f"; {newly_missing} unparseable value(s) "
                f"became NaN; examples: {rule.get('bad', [])}"
            )

        log.append(message)

        # -------------------------------------------------
        # 4. Apply identical plan to test data
        # -------------------------------------------------

        if test is not None and column in test.columns:

            test_non_missing = int(test[column].notna().sum())
            test_missing_before = int(test[column].isna().sum())

            test[column] = apply_conversion(
                test[column],
                rule
            )

            test_missing_after = int(test[column].isna().sum())

            test_conversion_loss = max(
                0,
                test_missing_after - test_missing_before
            )

            if test_conversion_loss > 0.02 * max(test_non_missing, 1):

                log.append(
                    f"WARNING: {test_conversion_loss} test values "
                    f"of '{column}' failed to parse using the "
                    f"training conversion plan."
                )

    # -------------------------------------------------
    # 5. Report flagged and deferred columns
    # -------------------------------------------------

    for column, rule in flags:

        if rule["kind"] == "deferred":

            log.append(
                f"'{column}': appears to be {rule['target']} "
                f"apart from null-like tokens {rule['tokens']}. "
                f"Left unchanged for the missing-value stage."
            )

        else:

            log.append(
                f"'{column}': {rule['why']}"
            )

    # -------------------------------------------------
    # 6. No conversion plan
    # -------------------------------------------------

    if not plan:

        summary = log + ["No type conversions applied."]

        if cfg is not None:
            summary.append(f"Config unchanged: {path}")

        return "\n".join(summary)

    # -------------------------------------------------
    # 7. Save outputs
    # -------------------------------------------------

    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    if cfg is not None:

        stem = Path(cfg["train"]).stem.replace("_train", "")

        train_path = out_dir / f"{stem}_dt_train.csv"
        test_path = out_dir / f"{stem}_dt_test.csv"
        config_path = out_dir / f"{stem}_dt_config.json"

        train.to_csv(train_path, index=False)
        test.to_csv(test_path, index=False)

        # Refresh feature column types
        updated_types = {
            column: col_type(train[column])
            for column in train.columns
            if column != target
        }

        # Update config
        cfg.update({
            "train": str(train_path),
            "test": str(test_path),
            "column_types": updated_types,
            "dtype_plan": plan
        })

        config_path.write_text(
            json.dumps(cfg, indent=2),
            encoding="utf-8"
        )

        paths = (
            f"Train: {train_path}\n"
            f"Test: {test_path}\n"
            f"Config: {config_path}"
        )

    else:

        train_path = out_dir / f"{Path(path).stem}_typed.csv"

        plan_path = out_dir / f"{Path(path).stem}_dtype_plan.json"

        train.to_csv(train_path, index=False)

        plan_path.write_text(
            json.dumps(plan, indent=2),
            encoding="utf-8"
        )

        paths = (
            f"Typed file: {train_path}\n"
            f"Dtype plan: {plan_path}"
        )

    return "\n".join(log) + "\n" + paths