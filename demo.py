"""Generate fictional screening records, run the main application and check the workbook."""

from pathlib import Path
from tempfile import mkdtemp

import pandas as pd
from openpyxl import load_workbook

from aggregate import build_reports, load_meta_data, write_workbook


def synthetic_records():
    """One fictional record per birth month. No project files are read."""
    rows = []
    for month in range(1, 13):
        result = pd.Timestamp(2022, month, 10)
        positive = month % 2 == 1
        referred = positive and month != 11
        treated = month == 1
        rows.append(
            {
                "Patient ID": f"DEMO-{month:02}",
                "DOB": pd.Timestamp([1952, 1964, 1974][month % 3], month, 1),
                "Gender": "F" if month % 4 < 2 else "M",
                "Prior Fit Test": pd.NaT,
                "Prior Colonoscopy": pd.NaT,
                "Was FIT kit sent by mail (y/n)": "Y",
                "Was FIT kit sent for current due screening": "Y",
                "Date FIT Kit Sent": result - pd.Timedelta(days=8),
                "Was FIT kit returned (y/n)": "Y",
                "Date FIT Kit Returned": result - pd.Timedelta(days=2),
                "FIT test results (p/n)": "P" if positive else "N",
                "Date of FIT test results": result,
                "Communication of FIT Screening Results": "Phone",
                "Referred for colonoscopy (y/n)": "Y" if referred else "N",
                "Date Referred for Colonoscopy": result + pd.Timedelta(days=3) if referred else pd.NaT,
                "Was colonoscopy completed (y/n)": "Y" if referred else "N",
                "Date Completed Colonoscopy": result + pd.Timedelta(days=9) if referred else pd.NaT,
                "Reason Colonoscopy Refused": None,
                "Colonoscopy Result": "P" if treated else ("N" if referred else None),
                "Referred to treatment (y/n)": "Y" if treated else "N",
                "Date Referred to Treatment": result + pd.Timedelta(days=10) if treated else pd.NaT,
                "Treatment Initiated (y/n)": "Y" if treated else "N",
                "Date of treatment initiation": result + pd.Timedelta(days=17) if treated else pd.NaT,
                "Treatment Outcome": "Ongoing" if treated else None,
            }
        )
    return pd.DataFrame(rows)


def main():
    folder = Path(mkdtemp(prefix="screening-demo-", dir=Path.cwd()))
    source = folder / "synthetic.xlsx"
    output = folder / "summary.xlsx"
    synthetic_records().to_excel(source, index=False)
    data = pd.read_excel(source)
    for field in load_meta_data().values():
        if field["Date var"]:
            column = field["Original name"]
            data[column] = pd.to_datetime(data[column], errors="raise")
    reports = build_reports(data)
    tables = reports["Overall"]["Dataframes"]
    fit = next(df for df in tables if list(df.index.names) == ["FIT test results"])
    assert fit["count"].to_dict() == {"N": 6, "P": 6}
    assert tables[-1].loc["Overall time from positive FIT to colonoscopy referral", "Median"] == 3
    write_workbook(output, reports)
    workbook = load_workbook(output, read_only=True)
    try:
        assert workbook.sheetnames == list(reports) and len(reports) == 17
        for sheet in workbook:
            for row in sheet.values:
                assert all("DEMO-" not in str(cell) for cell in row)
    finally:
        workbook.close()
    print(f"Checked 12 fictional records and 17 summary sheets. Files saved in {folder}")


if __name__ == "__main__":
    main()
