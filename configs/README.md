# Optional composition examples

For the published six-round comparison, use the [v1 guide](../docs/native.md) and `python -m librsi.operator_v1.configure`.

The YAML files here configure the separate composition controller. The example in `composition-example.yaml` inherits the static BFCL profile through `decico.yaml`. Its five roles and budgets differ from v1. Check the merged settings before running any service.

```bash
python -c "from librsi.config import load; print(load('configs/composition-example.yaml')['librsi'])"
```

Paths and device numbers are examples. Reserve distinct training and serving devices when they run concurrently. Set the training device in `training.gpu`, and explicitly assign allowed and excluded devices for parallel evaluation. For the optional project service, pass `--exclude-gpus` with all reserved device IDs. An isolation baseline for concurrent work must declare distinct integer `inference_gpu` and `training_gpu` values matching the lease receipt. Keep these local files outside version control.

The static BFCL profile supports the ToolBench integration and the separate
ToolGrad simulator integration. The legacy backend that samples multi-turn
tasks directly from Improvement requires a different task set. Its Python
implementation is retained for compatibility. See the [external inputs](../docs/native.md#external-inputs)
for the frozen simulator catalog used in v1.
