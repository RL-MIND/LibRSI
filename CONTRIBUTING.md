# Contributing to LibRSI

Start from the [protocol](docs/protocol.md). Keep a new method’s search logic independent of the rule that selects the next parent.

## Add an operator

1. Implement a callback following the [schedule API](librsi/operator_v1/schedule.py). Read only the supplied Improvement tasks. Keep operator memory separate from the executable agent.
2. Return one candidate or abstain. Account for all work, including failed attempts. Use immutable IDs for state artifacts.
3. Test acceptance, ties, rejection and abstention. Demonstrate that a rejected candidate cannot modify the next parent and that changing Test outcomes cannot change future proposals.
4. For native support, register the method and budget in [the protocol](librsi/operator_v1/protocol.py), connect the relevant runner, add a synthetic fixture and update the expected plan coverage. Keep the v1 comparison profile reproducible.

## Add a benchmark

Document how tasks map to disjoint Improvement, Validation and Test splits. Provide stable task and source-group IDs, action limits, a binary success criterion and an offline test with synthetic tasks. Describe external installation and data access without bundling restricted assets.

## Before opening a pull request

Run the [offline checks](docs/verification.md#offline-acceptance) and `python tools/figures.py --check`. Describe changes to behavior, returned artifacts, compatibility and checks performed. If a change requires GPU verification, report the model revision and serving settings separately from the offline checks.

Keep credentials, private endpoints, user paths, prompts from real sessions and generated artifacts out of issues and commits. Use synthetic fixtures in bug reports. The archive checksum list applies to the distributed snapshot.

## Check a release

Review all files before staging. Run `python tools/check_release.py` for a
local check of tracked paths and selected sensitive patterns. It cannot
detect every secret. For a release snapshot, stage the intended files,
run `python tools/check_release.py --write`, stage `SHA256SUMS`, then run
`python tools/check_release.py --verify`. In an exported snapshot the check
covers the listed files only.
