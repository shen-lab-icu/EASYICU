# Reproduce the analysis
Unzip and open this project. Use the Python version in receipt.json.
Make the matching EasyICU wheel available to pip and run
`python -m pip install -r requirements.txt`.
Copy config.example.toml to config.toml and set your local database path.
Run `python analysis/run.py`. A match writes aggregate.json.
A digest mismatch means the guarded aggregates changed.
