# EasyICU in five minutes with the public MIMIC-IV demo

EasyICU is a standalone ICU-analysis agent with a public Python API. Start
with a cohort flow and a descriptive Table 1. The five-minute target assumes
the demo archive and Python dependencies are available locally. Model
connection, plan review and inference add time to the browser route.

## 1. Install

From the EasyICU source checkout with Python 3.11 or 3.12, run:

```bash
python -m pip install ".[webapp,agentic]" lifelines
```

`lifelines` is used by the survival case. See the
[installation guide](installation.md) for a wheel or desktop installation.

## 2. Get the demo and convert the columns used here

Download and unzip the MIMIC-IV Clinical Database Demo **2.2** from PhysioNet.
This release is open access under the Open Data Commons Open Database License.
Keep its `hosp/` and `icu/` directories intact.
[Official release and citation](https://physionet.org/content/mimic-iv-demo/2.2/)

Set `MIMIC_DEMO` to the extracted release, and choose a new local
`EASYICU_DEMO_ROOT` for the prepared files. The example projects the columns
needed for age, sex and ICU duration before conversion. The official archive
stays read-only.

```bash
export MIMIC_DEMO="$HOME/data/mimic-iv-demo-2.2"
export EASYICU_DEMO_ROOT="$HOME/data/easyicu-demo"

python - "$MIMIC_DEMO" "$EASYICU_DEMO_ROOT/miiv" <<'PY'
from pathlib import Path
import sys

from pyarrow import csv

source, dest = map(Path, sys.argv[1:])
dest.mkdir(parents=True, exist_ok=True)
tables = {
    "hosp/patients": ["subject_id", "gender", "anchor_age", "anchor_year"],
    "icu/icustays": ["subject_id", "hadm_id", "stay_id", "intime", "outtime"],
}
for name, columns in tables.items():
    table = csv.read_csv(
        source / f"{name}.csv.gz",
        convert_options=csv.ConvertOptions(include_columns=columns),
    )
    csv.write_csv(table, dest / f"{Path(name).name}.csv")
PY
python -m easyicu.io.data_converter "$EASYICU_DEMO_ROOT/miiv" --database miiv --quiet
```

Use **`miiv`** for MIMIC-IV demo 2.2, the same schema key as MIMIC-IV.
`mimic_demo` refers to the MIMIC-III demo. Pass the converted directory
to EasyICU and reuse it on subsequent runs.

## 3. Get the first result

### Python script

```bash
python -m examples.cases.cohort_table1 --data-root "$EASYICU_DEMO_ROOT"
```

Expect the definition references, an ordered flow of ICU-stay counts, and an
overall Table 1 with age and ICU length of stay (median and interquartile
range) and counts by recorded sex. Counts are rounded to the nearest ten
(r10). The report masks cells below ten (`<10`) and related cells when needed
to protect the small count. A prepared local copy runs directly without a
model connection.

### Browser agent

```bash
python -m easyicu.webserver
```

Open the local address printed by EasyICU and enter **Guided Copilot**. From
a source checkout you can also launch with `./start_easyicu.sh` on Linux,
`start_easyicu.command` on macOS, or `start_easyicu.bat` on Windows.

1. Open or create a study. In **Connect a model**, select the account or API
   provider you use, sign in or supply that provider's credentials, and select
   its model. For an API connection, use the endpoint required by your provider.
2. Submit the prompt below. On the source card, choose the local data folder
   `EASYICU_DEMO_ROOT/miiv` and confirm it. If asked to prepare study data, select
   the variables in the question.
3. Review the inclusion steps, variables and requested aggregate output before
   approving the plan. Open the finished result card for the flow and Table 1.

> Use the local MIMIC-IV Clinical Database Demo 2.2. Count all ICU stays;
> include stays with age at ICU admission at least 45 years, then keep stays
> with valid ICU length of stay at least one day and known sex. Show remaining
> stay counts in that order and an overall Table 1 with median and IQR for age
> and ICU LOS and counts by sex. Use aggregate output only, round counts to the
> nearest ten, and suppress cells below ten including complementary cells.

### Headless agent

The headless CLI accepts a prepared **cohort file** (CSV or Parquet). Use a
stay-level export with the age, sex and ICU LOS fields for the question
above. Check the installed provider choices with:

```bash
python -m easyicu.research_agent.cli --help
```

For a deterministic offline workflow test, set `DEMO_COHORT` to your local
cohort export and run:

```bash
python -m easyicu.research_agent.cli --database miiv --cohort "$DEMO_COHORT" \
  --question "Summarize age and ICU length of stay in this cohort with aggregate results." \
  --workdir "$EASYICU_DEMO_ROOT/agent-study" --llm mock
```

For a live model, set `--llm` to your provider. API backends read credentials
from the environment. Pass the selected `--model` where the provider requires
one and `--external-llm-opt-in` for a configured external provider. Codex
can use its logged-in account. Generated-code execution requires a safe
runner, such as the EasyICU Docker runner on Linux.
[CLI and usage paths](../README.md#path-b-python-api)

[Continue with three worked cases](../examples/cases/README.md).
