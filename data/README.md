# Data Directory

This directory is reserved for optional datasets used by future experiments.

The current experiments generate synthetic educational data inside the model scripts, so no real industrial, clinical, or private dataset is required to run the repository examples.

Recommended conventions for future CSV files:

- keep one observation per row;
- use clear snake_case column names;
- include a documented target column for supervised learning tasks;
- avoid committing private, sensitive, or proprietary data;
- prefer small anonymized samples when a dataset is needed for documentation or tests;
- document required columns and units before using a dataset in an experiment.

Large or sensitive datasets should be stored outside the repository and loaded through a documented local path or environment-specific workflow.
