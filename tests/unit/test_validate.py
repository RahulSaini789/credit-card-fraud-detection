import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import pytest
import pandas as pd
import numpy as np
from src.data.validate import FraudDataValidator, ValidationReport, ValidationResult


# ── FIXTURE: creates reusable valid test DataFrame ─────────────────
@pytest.fixture
def valid_df():
    n = 15000
    np.random.seed(42)
    V = np.random.randn(n, 28)
    df = pd.DataFrame(V, columns=[f"V{i}" for i in range(1, 29)])
    df["Time"]   = np.linspace(0, 100000, n)
    df["Amount"] = np.abs(np.random.lognormal(3, 1.5, n))
    df["Class"]  = np.random.binomial(1, 0.005, n)
    return df


# ── Schema Tests ────────────────────────────────────────────────────
class TestSchemaCheck:

    def test_passes_on_valid_schema(self, valid_df):
        validator = FraudDataValidator(valid_df)
        validator.check_schema()
        result = [r for r in validator.report.results
                  if r.check_name == "Schema Check"][0]
        assert result.passed

    def test_fails_on_missing_column(self, valid_df):
        df = valid_df.drop(columns=["V1"])
        validator = FraudDataValidator(df)
        validator.check_schema()
        result = [r for r in validator.report.results
                  if r.check_name == "Schema Check"][0]
        assert not result.passed
        assert result.severity == "ERROR"

    def test_warns_on_extra_column(self, valid_df):
        df = valid_df.copy()
        df["ExtraCol"] = 0
        validator = FraudDataValidator(df)
        validator.check_schema()
        result = [r for r in validator.report.results
                  if r.check_name == "Schema Check"][0]
        assert result.severity == "WARNING"


# ── Null Tests ──────────────────────────────────────────────────────
class TestNullCheck:

    def test_passes_no_nulls(self, valid_df):
        validator = FraudDataValidator(valid_df)
        validator.check_nulls()
        result = [r for r in validator.report.results
                  if r.check_name == "Null Check"][0]
        assert result.passed

    def test_fails_with_nulls(self, valid_df):
        df = valid_df.copy()
        df.loc[0, "V3"] = np.nan   # inject null
        validator = FraudDataValidator(df)
        validator.check_nulls()
        result = [r for r in validator.report.results
                  if r.check_name == "Null Check"][0]
        assert not result.passed
        assert result.severity == "ERROR"


# ── Range Tests ─────────────────────────────────────────────────────
class TestRangeCheck:

    def test_fails_negative_amount(self, valid_df):
        df = valid_df.copy()
        df.loc[0, "Amount"] = -100   # impossible amount
        validator = FraudDataValidator(df)
        validator.check_column_ranges()
        result = [r for r in validator.report.results
                  if "Range Check: Amount" in r.check_name][0]
        assert not result.passed

    def test_fails_invalid_class_value(self, valid_df):
        df = valid_df.copy()
        df.loc[0, "Class"] = 2   # must be 0 or 1
        validator = FraudDataValidator(df)
        validator.check_column_ranges()
        result = [r for r in validator.report.results
                  if "Range Check: Class" in r.check_name][0]
        assert not result.passed


# ── Class Balance Tests ─────────────────────────────────────────────
class TestClassBalanceCheck:

    def test_passes_normal_fraud_rate(self, valid_df):
        validator = FraudDataValidator(valid_df)
        validator.check_class_balance()
        result = [r for r in validator.report.results
                  if "Class Balance" in r.check_name][0]
        assert result.passed

    def test_warns_on_all_fraud(self, valid_df):
        df = valid_df.copy()
        df["Class"] = 1   # 100% fraud - data pipeline is broken
        validator = FraudDataValidator(df)
        validator.check_class_balance()
        result = [r for r in validator.report.results
                  if "Class Balance" in r.check_name][0]
        assert not result.passed
        assert result.severity == "WARNING"


# ── Full Pipeline Test ──────────────────────────────────────────────
class TestFullValidation:

    def test_run_all_passes_on_valid_data(self, valid_df):
        validator = FraudDataValidator(valid_df)
        report = validator.run_all()
        assert report.passed

    def test_run_all_raises_on_schema_error(self, valid_df):
        df = valid_df.drop(columns=["Class"])
        validator = FraudDataValidator(df)
        with pytest.raises(ValueError, match="Data validation FAILED"):
            validator.run_all()


# ── ValidationReport Logic Tests ───────────────────────────────────
class TestValidationReport:

    def test_report_fails_on_error(self):
        report = ValidationReport()
        report.add(ValidationResult(passed=True, check_name="A", message="ok"))
        report.add(ValidationResult(
            passed=False, check_name="B", message="bad", severity="ERROR"
        ))
        assert not report.passed

    def test_report_passes_despite_warning(self):
        report = ValidationReport()
        report.add(ValidationResult(
            passed=False, check_name="A",
            message="just a warning", severity="WARNING"
        ))
        # Warnings do NOT fail the report
        assert report.passed