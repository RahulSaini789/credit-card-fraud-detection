import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from pathlib import Path

PROCESSED_DIR = Path("data/processed")
REPORTS_DIR   = Path("reports")

def run_drift_report():
    REPORTS_DIR.mkdir(exist_ok=True)
    
    reference = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    current   = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    
    cols = [f"V{i}" for i in range(1, 29)] + ["Amount"]
    
    report = Report(metrics=[DataDriftPreset()])
    
    # run() ek snapshot return karta hai
    snapshot = report.run(
        reference_data=reference[cols],
        current_data=current[cols]
    )
    
    # snapshot pe save_html() call karo -- report pe nahi!
    snapshot.save_html(str(REPORTS_DIR / "drift_report.html"))
    print("Drift report saved: reports/drift_report.html")


if __name__ == "__main__":
    run_drift_report()