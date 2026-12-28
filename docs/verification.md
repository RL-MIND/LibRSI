# Release checks

The v1 profile uses the original eight methods. LLAMBO ranks
recipes by expected improvement and scores each successful trial on the
full internal panel. WebShop executes the action parsed from the agent
response and verifies that action during replay.
The v1 configuration, shared-pool checks, schedule API and trace
validation are release integrations. This distribution is not the exact
filesystem snapshot of any individual experiment.

## Offline acceptance

From the source root, use Python 3.12 to install the core dependencies and check all planned runs with synthetic inputs.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
mkdir -p .runtime
python -m librsi.operator_v1.plan > .runtime/plan.jsonl
python -m unittest discover -s tests
python tests/check_matrix.py
python tools/figures.py --check
```

* Verify the archive contents with `shasum -a 256 -c SHA256SUMS` from its root.
* Run the README demo and check all seven Test snapshots, including round zero.
* Run unittest discovery. The suite includes paired regressions, rejection and
  abstention, private memory, pool and weight rollback, isolation under
  changed Test outcomes, accounting limits, artifact drift and ACE tests.
* Run `python tests/check_matrix.py`. It uses generated task IDs, split groups,
  synthetic pool records and a dummy weight index in a temporary directory.
  It exercises both native runners' static checks for every configuration.
* The matrix check does not start a serving process, allocate a GPU,
  execute a real task, train adapters or authorize a formal campaign.

## Before reporting benchmark results

Check every model/adapter combination with the actual environment and
validate the pool and split fingerprints against your approved sources.
Exercise at least one full update, a rejection and a restart with a real
checkpoint. Verify that the trainer reloads the same round parent, request
accounting is complete, and Test outcomes cannot influence nominations.
Audit code running under your own permissions and review redistribution
terms for all additional dependencies and assets.
