# LibRSI v1 protocol

The same controller evaluates all eight methods. See the [benchmark settings](native.md) and [results](results.md).

![What changes in each of the three update dimensions](assets/pathway-interface.png)

## One round

![Candidate evaluation and state inheritance](assets/recursive-controller.png)

1. Only Improvement rows enter the proposal callback. Internal model
   selection uses a disjoint panel from Improvement. Operator memory can
   outlive a rejection. Executable state changes only after acceptance.
2. A missing proposal leaves the parent intact and costs no Validation call.
   A nomination triggers both evaluations on identical Validation IDs. The
   strict gate rejects duplicates, missing outcomes and execution errors.
   A win repairs a parent failure. A loss regresses a parent success. Accept
   exactly when wins exceed losses.
3. Data commits the checkpoint and expanded pool together. HP retains the
   winning adapter and recipe. Harness keeps the checkpoint fixed. A tie or
   rejection leaves all executable components at their parent versions.
4. Test observes the initial parent and every retained state. Decisions are
   persisted before the corresponding Test audit. No Test feedback is
   supplied to the proposal callback. This is a trusted plugin API. Isolate
   untrusted Python or generated workflows in a separate sandbox.

## Code map

| Concern | Path |
| --- | --- |
| Native operator contract, private state | `librsi/api.py`, `librsi/runtime.py` |
| Split and paired-score checks | `librsi/operator_v1/protocol.py`, `release.py` |
| Verified data, de-duplication and trainer consumption | `librsi/operator_v1/data.py`, `data_driver.py`, `runtime.py` |
| Fixed HP pool, recipe space and trial ledger | `q4_public_pool.py`, `librsi/operator_v1/hp.py`, `ledger.py` |
| Method implementations | `librsi/operators/` including `metarsi.py` for Meta-Harness |
| Benchmark services | `decico_rsi/benchmarks/`, `librsi/alfworld/`, `librsi/webshop/` |
| Completion-only SFT, adapter loading and training | `decico_rsi/modeling/train.py`, `initialization.py`, `q4_learning_bridge.py` |
| Request receipts and retained artifacts | `request_proxy.py`, `librsi/operator_v1/trace.py` |

A training launch consumes a trial even when the training later fails.
All HP trials start from the round parent on the same frozen pool. The HP
search uses a log learning rate in [1e-5, 5e-5], failure weights in [1,3],
batch sizes 4, 8 or 16 and one to three epochs. Data uses 1e-4, unit weight,
batch size 8 and one epoch. LoRA rank is 16, alpha 32 and dropout 0.05 on
q/k/v/o projections. The shared trainer uses AdamW, 5% warmup, cosine decay
and a 16,384-token training limit. Offline review does not consume a Harness
execution. Rollouts, retries and screening do.

## Composing updates

`librsi.operator_v1.schedule.execute` is a dependency-free callback interface.
See `librsi/demo.py` for a runnable example. Each operator takes an agent,
Improvement rows, private memory and a spec. It returns a complete agent or
None, updated memory, and usage with an integer `units` field. Use immutable
content IDs for checkpoint, pool and harness. A trained adapter must retain
the other components. An evaluator returns one row per task with a unique
`task_id` and a boolean `resolved`. It must not mutate shared resources.

For two operators D and H, pass six copies of D or H for single-operator
controls, three D then three H for sequential updates, or repeat D,H three
times for alternation. Compare on the same initial artifacts, task IDs and
seed. Compare realized costs independently of round counts. The schedule
helper checks declared units. Real training and execution backends must
also use the native budget ledgers. Mapping a real model to this API
requires implementing the callbacks. The standalone demo supplies fixtures.
