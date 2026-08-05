# GCS North Star Demo

This repository contains a spec-driven prototype for a GCS "North Star" metric, including synthetic data generation, data pipeline SQL/Python, data quality tests, and a Streamlit dashboard prototype.

Structure:
- data_generation/: Python script to generate synthetic dataset (CSV) with injected edge cases and an optional BigQuery upload helper.
- specs/: Product and technical specs (metric definition, edge case handling).
- pipeline_and_tests/: SQL transformations and Python data-quality tests.
- dashboard/: Streamlit app to explore the metric by region and rep.
- presentation/: Slide deck in Markdown (convert to PDF as desired).

See the README in the root for instructions.
