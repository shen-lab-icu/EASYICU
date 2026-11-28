# Reproduce the analysis
Unzip and open this project. Use the Python version in receipt.json.
Make the matching EasyICU wheel available to pip and run
`python -m pip install -r requirements.txt`.
Copy config.example.toml to config.toml and set your local database path.
Run `python analysis/run.py`. A match writes aggregate.json.
A digest mismatch means the Parquet source bytes or guarded aggregates changed.
Replay removes the previous aggregate before checking the local inputs. Supply
only `path` and `format = "parquet"` in config.toml. The runner takes no arguments.
The matching EasyICU build can come from an installed wheel or an editable
installation that belongs to the producer checkout.

## Version 1 export limits

The optional project covers guarded cohort flow, attributable estimates and
tables, and the builder's versioned definitions. A refusal code applies to the
project archive. The legacy results and deliverables receipt remain available.

- `project_frozen_protocol` covers frozen and amended protocols and method
  calls carrying a protocol binding, endpoint label, or variant label.
- `project_unattributed_numbers` covers caller-supplied exposure or outcome
  summaries, confidence interval metadata, manual cohort flow, and aggregates
  without a unique recorded producer.
- `project_delivery_projection` covers report definitions, figures, landmark
  metadata, and confidence intervals. These require more delivery provenance.
- `project_missing_reasons` covers empty or withheld cohort totals and missing,
  suppressed, or unsupported estimates. Routine blank exclusion fields remain
  part of the replayed cohort flow.
- `project_sandbox_code` and `project_cross_database` cover custom sandbox
  code and cross-database work or replication, respectively.
- `project_calls_incomplete`, `definition_version_unavailable`, and
  `project_privacy_blocked` cover incomplete replay evidence, unavailable
  concept definitions, and disclosure checks, respectively.
