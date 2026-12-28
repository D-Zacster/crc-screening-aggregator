# Colorectal cancer screening data aggregator

Zachary C.W. Barrett developed this Python desktop tool for a multi-site colorectal cancer screening study with Tribal health clinics while working as a graduate research assistant at the University of Oklahoma Health Sciences Center.

The goal was to let clinic staff produce consistent reports locally. Staff select a spreadsheet, process it and save an Excel workbook. The tool maps different column names, flags missing fields based on related responses, and summarizes the path from a fecal immunochemical test (FIT) to follow-up care. It groups counts by age and gender and uses Kaplan–Meier estimates to summarize time to follow-up.

## Try it with synthetic data

Run these commands in a fresh Python 3.12 environment.

```sh
python -m pip install -r requirements.txt
python demo.py
```

The demo generates 12 fictional records and checks the report. Look in the new `screening-demo-*` folder for `synthetic.xlsx` and `summary.xlsx`. The workbook has an overall sheet, four quarters and twelve months. Periods group people by birth month. To try the desktop interface, run `python aggregate.py` with Tkinter installed and select the generated input.

## Scope

This portfolio edition removes site names, local paths and original files. It adds a synthetic demo, a fixed example year and updates for newer Python and pandas versions. The two alternate input formats in [variants](variants/) are preserved for reference. The demo exercises the main version only.

Use fictional data only. Small groups can reveal sensitive information. Historical rules need review before reuse, particularly treatment censoring and the alternate kit-status version’s inconsistent positive-result codes (`P` and `POS`).
