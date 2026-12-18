## Benchmark Diffs

A kernel change can speed up some input shapes and slow down others, or change
numerics, in ways that are hard to see by reading the code. If your PR can
affect an op's performance or numerics, run `bench_diff` and include its report
in the PR.

`bench_diff` benchmarks every implementation of an op that is supported on your
device, on all of the op's `ArgSpecs`, once at the base commit and once with
your change. It checks each implementation's numerics against the op's
reference implementation, then compares the two runs.

### Setup

You need:

*   One whole GPU or TPU of the kind your change targets. A partitioned GPU
    (e.g. an NVIDIA MIG slice) is much slower than the full device, and CPU
    timings are too noisy to show real changes.
*   Python 3.12 or newer. If your machine image has an older Python, create a
    Python 3.12 virtual environment first.
*   A git clone of Tokamax with your change on a branch. The base commit,
    usually `main`, must already contain `bench_diff`; if it doesn't, rebase
    your branch.

From your clone, install Tokamax in editable mode with the hardware extra.
`bench_diff` runs from a source checkout, not from a regular
`pip install tokamax`.

```shell
pip install -e ".[cuda]"  # Or ".[tpu]" on TPU.
```

### Run It

`diff` checks out the base commit in a temporary `git worktree`, benchmarks it
and your working tree, and compares the two:

```shell
python -m tokamax.benchmarks.bench_diff diff --op=ragged_dot \
    --base_ref=main --output_dir=/tmp/bench_diff
```

To run each side yourself, e.g. to rerun only one side, use `run` and
`compare`. Write the results outside the repository so they aren't left
untracked in it:

```shell
git checkout main
python -m tokamax.benchmarks.bench_diff run --op=ragged_dot \
    --output=/tmp/base.json
git checkout my-branch
python -m tokamax.benchmarks.bench_diff run --op=ragged_dot \
    --output=/tmp/pr.json
python -m tokamax.benchmarks.bench_diff compare --base=/tmp/base.json \
    --pr=/tmp/pr.json --output_dir=/tmp/bench_diff
```

Run both sides on the same machine with the same flags. If the devices or JAX
versions differ, the summary shows a ⚠️ Mismatch row.

Useful flags (see `--help` for all):

*   `--impls`: only these implementations, by name (e.g. `triton,xla`) or class
    name (e.g. `PallasMosaicGpuRaggedDot`). By default, all implementations
    supported on your device run.
*   `--mode`: `forward` (default), `forward_res`, `vjp`, `forward_and_vjp` or
    `jvp`. Use `forward_and_vjp` or `vjp` if your change touches the backward
    pass, and `jvp` for forward-mode differentiation. Note that `vjp`-only
    benchmarking can OOM because forward intermediates remain in HBM (see
    [Benchmarking Mode](https://openxla.org/tokamax/benchmarking#benchmarking-mode)).
*   `--spec_regex` and `--tag`: only arg specs whose name matches the regex, or
    that have the tag (e.g. `primary`). Use them to iterate, but run without
    them for the report in your PR: a regression on any arg spec counts.

`compare` and `diff` write three reports to `--output_dir`: `summary.md` for
the PR description, `report.md` with per-spec tables for a PR comment, and
`report.html` to view in a browser. `diff` also saves each side's results as
`base.json` and `pr.json`.

### Example

This summary comes from an H100 run where the PR halved the M tile of the
Pallas Mosaic GPU `ragged_dot` kernel, limited to three arg specs with
`--spec_regex` to keep it short:

| Device | Impl | Speedup (geomean) | Faster | Slower | ~Same | Numerics regressions | New failures | Fixed | Missing | Failed |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `NVIDIA H100 80GB HBM3` | `PallasMosaicGpuRaggedDot (ragged_dot)` | 0.804x | 0 | 2 | 1 | 0 | 0 | 0 | 0 | 0 |
| `NVIDIA H100 80GB HBM3` | `RaggedDot (ragged_dot)` | 0.999x | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 |
| `NVIDIA H100 80GB HBM3` | `TritonRaggedDot (ragged_dot)` | 1.003x | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 |

How to read it:

*   `PallasMosaicGpuRaggedDot`, the kernel the PR changed, is 🔴 slower on 2 of
    its 3 arg specs. In `report.md`, `compute_bound` went from 286.5 µs to
    386.4 µs (+34.9%) and `mixtral_8x7b` from 2091.8 µs to 2942.6 µs (+40.7%).
    `memory_bound` is ~same (+1.5%) because its tile was already at the minimum
    size.
*   `RaggedDot` (XLA) and `TritonRaggedDot` don't use the changed code, so they
    act as controls. All their arg specs are within ±1%, which shows the noise
    level on this machine.

A real PR with this result should fix the slowdown, e.g. by using the smaller
tile only for the shapes where it helps.

### Reading the Report

The report legend lists the exact thresholds. Each implementation and arg spec
gets a status (a `% close` or L2 error regression is reported alongside faster,
slower or `~same`, and counted in both summary columns):

*   🟢 **faster** / 🔴 **slower**: the mean time improved or regressed beyond
    the threshold in the report legend. **~same**: it stayed within it.
*   ⚠️ **numerics regression**: the output has new NaNs (not already present or
    failing on base), or `% close` or L2 error regressed beyond the thresholds
    in the report legend.
*   ❌ **new failure**: fails with your change but not on base.
*   ✅ **fixed**: fails on base but not with your change.
*   **failed**: fails on both sides, e.g. because the implementation doesn't
    support the arg spec. The error is in the report, and the traceback in the
    log.
*   **missing**: no result on one side, e.g. because the arg spec only exists
    on one side.

Timings are noisy, so rerun borderline arg specs (with `--spec_regex`) before
investigating them. Numerics are checked against the op's reference
implementation, usually the XLA one in `base.py`; if your PR changes that
implementation, check its correctness with tests instead.

### Before Sending Your PR

1.  For each 🔴 slower arg spec, ⚠️ numerics regression and ❌ new failure,
    find the cause and try to fix it. For example, the change might use more
    memory than is available for large shapes, or pick a worse block size for
    small ones. A common fix is to restrict the new code path to the shapes
    where it helps.
2.  Rerun `bench_diff` after fixing.
3.  Paste `summary.md` into your PR description, post `report.md` as a PR
    comment, and attach `base.json` and `pr.json`.
4.  Below the summary, list each regression you didn't fix and explain why
    it's acceptable.

### Reproducing a Report

`compare` is deterministic, so reviewers can regenerate all three reports from
a PR's `base.json` and `pr.json` without an accelerator:

```shell
python -m tokamax.benchmarks.bench_diff compare --base=base.json \
    --pr=pr.json --output_dir=/tmp/bench_diff
```

To rerun the benchmarks, check out the PR branch and run `diff` with the flags
from the summary's `Command` row and the PR's base commit as `--base_ref`.

### Troubleshooting

*   **`diff` must be run from a git checkout**: run it from your clone,
    installed with `pip install -e`. If git itself fails, its error is logged
    just above this message.
*   **A results file "was benchmarked at commit …"**: another Tokamax install
    on your Python path shadowed the checkout. Use a virtual environment with
    only your editable install.
*   **Times are much slower than expected**: check the `Devices` row for a
    partitioned GPU (e.g. a name with `MIG`), and make sure nothing else is
    running on the device.
*   **The process runs out of host memory**: select a smaller subset of arg
    specs with `--spec_regex` (an inclusion filter using `re.search`; e.g.
    `--spec_regex="^(?!.*<pattern>)"` skips matching specs), and say which ones
    you left out in the PR.
