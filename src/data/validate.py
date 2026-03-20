import pandas as pd
import numpy as np
import logging
from dataclasses import dataclass, field
from typing import List, Dict

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    passed: bool
    check_name: str
    message: str
    severity: str = "ERROR"   # ERROR or WARNING


@dataclass
class ValidationReport:
    results: List[ValidationResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        # Report fails only if there are ERROR-level failures
        # WARNING-level failures are logged but don't stop the pipeline
        return all(
            r.passed
            for r in self.results
            if r.severity == "ERROR"
        )

    def add(self, result: ValidationResult):
        self.results.append(result)

    def summary(self) -> str:
        errors   = [r for r in self.results if not r.passed and r.severity == "ERROR"]
        warnings = [r for r in self.results if not r.passed and r.severity == "WARNING"]
        passed   = [r for r in self.results if r.passed]
        lines = [
            "=" * 55,
            "  DATA VALIDATION REPORT",
            "=" * 55,
            f"  PASSED  : {len(passed)}",
            f"  WARNINGS: {len(warnings)}",
            f"  ERRORS  : {len(errors)}",
            "=" * 55,
        ]
        for r in self.results:
            if not r.passed:
                lines.append(f"  [{r.severity}] {r.check_name}: {r.message}")
        return "\n".join(lines)
    

class FraudDataValidator:

    EXPECTED_COLUMNS = (
        ["Time"]
        + [f"V{i}" for i in range(1, 29)]
        + ["Amount", "Class"]
    )

    COLUMN_RANGES = {
        "Amount": (0, 1_000_000),
        "Time":   (0, 200_000),
        "Class":  (0, 1),
    }

    FRAUD_RATE_BOUNDS = (0.0001, 0.05)

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.report = ValidationReport()

    # CHECK 1: Schema - are all columns present?
    def check_schema(self) -> "FraudDataValidator":
        missing = set(self.EXPECTED_COLUMNS) - set(self.df.columns)
        extra   = set(self.df.columns) - set(self.EXPECTED_COLUMNS)
        if missing:
            self.report.add(ValidationResult(
                passed=False,
                check_name="Schema Check",
                message=f"Missing columns: {missing}",
                severity="ERROR"
            ))
        elif extra:
            self.report.add(ValidationResult(
                passed=False,
                check_name="Schema Check",
                message=f"Extra columns found: {extra}",
                severity="WARNING"
            ))
        else:
            self.report.add(ValidationResult(
                passed=True,
                check_name="Schema Check",
                message="All expected columns present."
            ))
        return self   # <-- enables method chaining

    # CHECK 2: Nulls - any missing values?
    def check_nulls(self) -> "FraudDataValidator":
        null_counts = self.df.isnull().sum()
        nulls = null_counts[null_counts > 0]
        if not nulls.empty:
            self.report.add(ValidationResult(
                passed=False,
                check_name="Null Check",
                message=f"Nulls found: {nulls.to_dict()}",
                severity="ERROR"
            ))
        else:
            self.report.add(ValidationResult(
                passed=True,
                check_name="Null Check",
                message="No null values detected."
            ))
        return self


    # CHECK 3: Value ranges
    def check_column_ranges(self) -> "FraudDataValidator":
        for col, (low, high) in self.COLUMN_RANGES.items():
            if col not in self.df.columns:
                continue
            out_of_range = ((self.df[col] < low) | (self.df[col] > high)).sum()
            if out_of_range > 0:
                self.report.add(ValidationResult(
                    passed=False,
                    check_name=f"Range Check: {col}",
                    message=f"{out_of_range} rows outside [{low}, {high}]",
                    severity="ERROR"
                ))
            else:
                self.report.add(ValidationResult(
                    passed=True,
                    check_name=f"Range Check: {col}",
                    message=f"All values within [{low}, {high}]"
                ))
        return self

    # CHECK 4: Class balance
    def check_class_balance(self) -> "FraudDataValidator":
        if "Class" not in self.df.columns:
            return self
        fraud_rate = self.df["Class"].mean()
        lo, hi = self.FRAUD_RATE_BOUNDS
        if not (lo <= fraud_rate <= hi):
            self.report.add(ValidationResult(
                passed=False,
                check_name="Class Balance Check",
                message=f"Fraud rate {fraud_rate:.4%} outside expected [{lo:.2%}, {hi:.2%}]",
                severity="WARNING"
            ))
        else:
            self.report.add(ValidationResult(
                passed=True,
                check_name="Class Balance Check",
                message=f"Fraud rate {fraud_rate:.4%} is within acceptable range."
            ))
        return self

    # CHECK 5: Row count minimum
    def check_row_count(self, min_rows: int = 10_000) -> "FraudDataValidator":
        n = len(self.df)
        if n < min_rows:
            self.report.add(ValidationResult(
                passed=False,
                check_name="Row Count Check",
                message=f"Only {n} rows, minimum is {min_rows}",
                severity="ERROR"
            ))
        else:
            self.report.add(ValidationResult(
                passed=True,
                check_name="Row Count Check",
                message=f"{n} rows found."
            ))
        return self

    # CHECK 6: Duplicates
    def check_duplicate_rows(self) -> "FraudDataValidator":
        n_dupes = self.df.duplicated().sum()
        if n_dupes > 0:
            self.report.add(ValidationResult(
                passed=False,
                check_name="Duplicate Check",
                message=f"{n_dupes} duplicate rows",
                severity="WARNING"
            ))
        else:
            self.report.add(ValidationResult(
                passed=True,
                check_name="Duplicate Check",
                message="No duplicates."
            ))
        return self

    # RUN ALL checks in sequence
    def run_all(self) -> ValidationReport:
        logger.info("Running data validation...")
        (
            self
            .check_schema()
            .check_nulls()
            .check_column_ranges()
            .check_class_balance()
            .check_row_count()
            .check_duplicate_rows()
        )
        logger.info(self.report.summary())
        if not self.report.passed:
            raise ValueError("Data validation FAILED. Check report above.")
        logger.info("Data validation PASSED.")
        return self.report


# Entry point - can also be imported by ingest.py
def validate_raw_data(path: str) -> pd.DataFrame:
    logger.info(f"Loading data from {path}")
    df = pd.read_csv(path)
    FraudDataValidator(df).run_all()
    return df


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/creditcard.csv"
    df = validate_raw_data(path)
    print(f"Validated: {df.shape}")