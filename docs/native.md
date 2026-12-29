# Native runner guide

Use Linux and the repository root. Start with the [GPU quickstart](../README.md#quickstart).
For the six-round v1 comparison, generate the configuration with
`librsi.operator_v1.configure`. The optional YAML examples and five-way
BFCL partitions serve a separate controller. Both native runners bind the selected driving
model and validate its identity. Use one process per run and a private local
filesystem for SQLite ledgers. Never share a writable output directory.

## External inputs

* BFCL with ToolGrad requires a separate frozen simulator catalog. Set
  `LIBRSI_TOOLGRAD_CATALOG` to its authorized local file before launching.
  The loader checks the pinned SHA-256 digest. No simulator scenes are
  bundled. Other methods do not require this file.
* Supply the unmodified BF16 model directory, including tokenizer and
  `model.safetensors.index.json`. Record the exact revision and verify the
  shards separately. The index hash alone cannot authenticate the weights.
* Prepare authorized tasks with the benchmark tools. See `prepare.py` and
  `plan/bfcl-only/datasets.json` for BFCL source paths. For ALFWorld and
  WebShop, inspect `python -m librsi alfworld prepare --help` and
  `python -m librsi webshop prepare --help`. Install the corresponding
  environment, game files, catalog and search index separately. Legacy
  partition generators can produce different sizes. Never pad a split.
* Pass a directory with `improve.jsonl`, `selection.jsonl` and `audit.jsonl`
  in the native adapter schema. These names mean Improvement, Validation and
  Test. Preserve the official task content, domain, category, task_id, split_role
  and audited 64-character split_group. Keep IDs and source groups disjoint.
  Exact historical memberships are external artifacts. Counts alone do not
  reproduce a split.

| Benchmark | Improvement | Validation | Test |
| --- | ---: | ---: | ---: |
| BFCL | 437 | 161 | 161 |
| ALFWorld | 500 | 180 | 140 |
| WebShop | 723 | 176 | 500 |

## Create and check a configuration

The example assumes Bash and paths supplied by the operator. Use a new
`RUN` for each model, method, benchmark and seed. Use seed 42 or 2026.
The helper only reads the model index and partitions. `--check` builds
the actual operator and service bindings without sending model requests.

```bash
RUN="$PWD/.runtime/alfworld-gepa-4b-42"
python -m librsi.operator_v1.configure \
  --benchmark alfworld --method gepa --seed 42 --model Qwen3-4B \
  --model-dir "$MODEL" --partitions "$SPLITS" --data-root "$ENV_DATA" \
  --env-python "$ENV_PYTHON" --train-python "$TRAIN_PYTHON" \
  --run-dir "$RUN" --gpu 0 --proxy-port 8001 --upstream-port 8000
python q4_harness_runner.py --config "$RUN/config.json" --output "$RUN/check" --check
```

Use `q4_learning_runner.py` for Data and HP. The native runner names are
`rerest`, `toolgrad`, `llambo`, `dynmeanbo`, `gepa`, `metaharness`, `ace`,
and `reasoningbank`. Inspect `librsi/operator_v1/presets.json` for defaults.
The presets implement the public controls and are not exports of every
historical per-machine tuning parameter.

For HP prepare a shared pool once with seed 42 and a working local inference
service. Use `python q4_public_pool.py --config "$RUN/config.json" --output "$RUN/pool"`
and pass the same `--pool "$RUN/pool/pool.jsonl"` to a fresh configuration
for each matching model/benchmark run. Check READY.json and archive the pool
hash. The 64/64/178 gradient examples exclude internal loss-validation records.
The common behavioral panel has 32 Improvement tasks. Never regenerate a
pool independently for each optimizer.

## GPU execution

The Python requirements cover host tooling. Provision compatible CUDA,
PyTorch, Transformers, PEFT and the supported tokenizer for training.
The serving profile targets vLLM 0.17.1. Check the environment guards in
`decico_rsi/modeling/`. The 35B service uses `modeling/vllm_entry.py`
under that tree and its GDN integration. The 4B entry is `q4_vllm_entry.py`.
Configure a private loopback server with the exact served model name,
131072 context, dynamic adapter loading and sleep/wake support. Model-side
training requires exclusive GPU access and must release serving memory first.
For evaluation use temperature zero, 50 steps on interactive tasks, 256
tokens per action and up to 8192 for proposals. Never expose administrative
adapter endpoints to a public network. The optional ToolGrad simulator
address defaults to loopback and requires a separately configured service.

Start the request recorder in a separate terminal with the same RUN variable.
It records raw prompts and responses, so keep the ledger private.

```bash
python request_proxy.py --listen 8001 --upstream 8000 --output "$RUN/ledger"
```

Both BFCL runners use `api_base` from the generated configuration. Set
`--proxy-port` to the recorder's listening port. The example above uses
8001. The recorder forwards to the inference service on port 8000.
A smoke run with no recorded requests fails. Use a fresh smoke directory
and a separate ledger for each run. Check that the receipts contain the
expected model, phase, completion status and token usage.

Use the selected runner with `--smoke` and output `"$RUN/smoke"` to verify
native evaluation and cached replay. Formal runs require the existing
deployment readiness receipt at `$RUN/readiness.json`. Its source_sha256
must match the configuration. Validate partitions, code, weights, interfaces,
paired audit, receipt replay and cost recording. For learning also verify
real LoRA training. The exact boolean fields are listed in each runner's
`required` tuple. The deploying lab issues launch_authorized after checking
the evidence. No pre-approved receipt is shipped. Do not bypass checks with
Python optimization flags or fabricate receipts.

```bash
python q4_harness_runner.py --config "$RUN/config.json" --output "$RUN/native"
python -m librsi.operator_v1.trace "$RUN/config.json" "$RUN/native"
```

Resume using the identical configuration, code, artifacts and native output
directory. Reconcile uncertain training starts manually. Never infer a
decision from score changes. Native directory round-000 is the first update.
Initial Test is in audit-initial. Decisions, per-task outcomes, native training
receipts and timing remain separate. The optional cost summary reports known
token counts and flags incomplete receipts. Summed request time is not wall
time. Attempt durations exclude previous interrupted attempts.

## Start the Quickstart services

For the Qwen3-4B example, keep the original Quickstart shell open for the runner. Open two more Bash terminals at the repository root and leave both services running. If you changed the model or run path, use the same values here.

**Inference server** · The [Qwen3-4B model card](https://huggingface.co/Qwen/Qwen3-4B#processing-long-texts) describes the YaRN settings for the 131,072-token context. See the [vLLM 0.17.1 options](https://docs.vllm.ai/en/v0.17.1/cli/serve/) for serving details.

```bash
source .venv/bin/activate
MODEL=/models/Qwen3-4B
export DECICO_RSI_BASE_MODEL="$MODEL"
export CUDA_VISIBLE_DEVICES=0
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
python q4_vllm_entry.py --model "$MODEL" --served-model-name Qwen3-4B \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --max-model-len 131072 --max-num-seqs 8 \
  --hf-overrides '{"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768,"rope_theta":1000000.0}}' \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --enable-lora --enable-sleep-mode
```

**Request proxy** · Keep the ledger private. It contains complete prompts and model responses for replay. Use a private directory under `.runtime/`. Share only redacted summaries. Never attach request files, deployment receipts or local configurations to an issue.

```bash
source .venv/bin/activate
RUN="$PWD/.runtime/bfcl-gepa-4b-42"
python request_proxy.py --listen 8001 --upstream 8000 --output "$RUN/ledger"
```

In the original shell, run `curl -fsS http://127.0.0.1:8000/v1/models`. Confirm that the service lists `Qwen3-4B` with a context of `131072`, then return to [Quickstart](../README.md#quickstart). The smoke test runs one Improvement task per category. Verify that `calls_after_cache_replay` in `$RUN/smoke/SMOKE.json` is zero and inspect the request receipts under `$RUN/ledger/requests/`.
