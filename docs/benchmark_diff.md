## Benchmark Diffs for Pull Requests

A kernel change can speed up some input shapes and slow down others, or change
numerics, in ways that are hard to see by reading the code. Before you send a
PR that can affect an op's performance or numerics (e.g. a kernel optimization,
a tiling or block size change, or a new code path), run `bench_diff` and
include its report in the PR.

`bench_diff` benchmarks every implementation of an op that is supported on your
device, on all of the op's `ArgSpecs`, once at the base commit and once with
your change. It also checks each implementation's numerics against the op's
reference (XLA) implementation. It then compares the two runs and writes a
summary for the PR description plus a full per-spec report.

### Prerequisites

*   A machine with one GPU or TPU of the kind your change targets, e.g. an
    NVIDIA H100 or a TPU VM. Use a whole device: a partitioned GPU (e.g. an
    NVIDIA MIG slice) is much slower, so its numbers don't represent the full
    device. Arg specs that need more than one device are skipped.
*   Python 3.12 or newer, and git.
*   A git clone of Tokamax with your change on a branch, and a base commit
    (usually `main`) that already contains `bench_diff`. If your branch is
    older than that, rebase it first.

Don't produce reports on CPU. Wallclock timings there are far too noisy (e.g.
±45% between runs of identical code) to show real changes.

### Setup

Install Tokamax from your clone in editable mode, with the benchmarking and
hardware extras. `bench_diff` must be run from a source checkout like this, not
from a regular `pip install tokamax`.

```shell
git clone https://github.com/openxla/tokamax.git
cd tokamax
pip install -e ".[bench,cuda]"  # Or ".[bench,tpu]" on TPU.
```

### Run It

The simplest way is `diff`, which checks out the base commit in a temporary
`git worktree`, benchmarks it, benchmarks your working tree, and compares the
two:

```shell
python -m tokamax.benchmarks.bench_diff diff --op=ragged_dot \
    --base_ref=main --output_dir=/tmp/bench_diff
```

Alternatively, run each side yourself, e.g. to rerun only one side, and then
compare the results. Write the results and reports outside the repository, so
that they aren't left untracked in it:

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

Use the same machine, the same software versions and the same flags for both
sides. If the devices or the JAX versions differ, the report shows a ⚠️
warning.

Useful flags:

*   `--op`: the op to benchmark, e.g. `ragged_dot` or `attention`. Its arg specs
    are defined in `tokamax/_src/ops/<op>/arg_specs.py` (or
    `tokamax/_src/ops/experimental/<op>/arg_specs.py`).
*   `--impls`: only benchmark these implementations, by name (e.g.
    `triton,xla`) or by class name (e.g. `PallasMosaicGpuRaggedDot`). By
    default, all implementations supported on your device are benchmarked.
*   `--mode`: `forward` (default), `forward_res`, `vjp` or `forward_and_vjp`.
    If your change touches the backward pass, run in `forward_and_vjp` mode as
    well.
*   `--spec_regex` and `--tag`: only benchmark arg specs whose full name
    matches the regex (e.g. `--spec_regex='^(compute_bound|memory_bound)$'`),
    or that have the tag (e.g. `--tag=primary`). Use them to iterate quickly,
    but run without them for the report in your PR: a regression on any arg
    spec counts.
*   `--iterations` and `--method`: the number of timed iterations, and the
    timing method (see [Benchmarking](https://openxla.org/tokamax/benchmarking)).
    The defaults are recommended.

Run `python -m tokamax.benchmarks.bench_diff --help` for all flags.

How long a run takes depends on the op, its arg specs and the device, and
includes compiling every benchmark. For example, for `ragged_dot` each side took
about 2 minutes for 9 benchmarks on an H100, and about 18 minutes for 24
benchmarks on a TPU v6e.

### Outputs

`compare` and `diff` print the summary between `========` copy markers, and
write these files to `--output_dir`:

*   `summary.md`: the summary to paste into your PR description: the commits,
    devices and command, then one row per device and implementation with the
    geomean speedup and the number of faster, slower, unchanged, regressed,
    failing, fixed and missing arg specs.
*   `report.md`: the summary plus per-spec tables of times, numerics and
    status, in collapsible sections. Post it as a comment on your PR. If it's
    too long for a GitHub comment, unchanged arg specs are left out, and then
    it's truncated.
*   `report.html`: the full report as a standalone HTML page, with every arg
    spec, for viewing in your browser.

`diff` also writes the raw results of each side to `base.json` and `pr.json`.
Attach these results files (or the ones you passed to `run --output`) to your
PR: anyone can regenerate all three reports from them with `compare`, as shown
in Reproducing a Report below. GitHub accepts `.json` and `.html` attachments of
up to 25 MB, but shows them as download links, so `report.md` is what reviewers
read on the PR itself.

### Example Report

This summary comes from an H100 run where the PR halved the M tile of the
Pallas Mosaic GPU `ragged_dot` kernel, limited to three arg specs. The
`Command` row is abridged, and the title is shown in bold here instead of as a
heading.

> **Tokamax benchmark diff: `ragged_dot`**
>
> - Mode: `forward`
> - Versions: jax `0.12.2`, tokamax `0.0.18`
> - Devices: `NVIDIA H100 80GB HBM3`
> - Base: `base`
> - PR: `pr`
> - Command: `python -m tokamax.benchmarks.bench_diff run --op=ragged_dot
>   --output=pr.json '--spec_regex=^(compute_bound|memory_bound|mixtral_8x7b)$'
>   --git_ref=pr`
>
> | Device | Impl | Speedup (geomean) | Faster | Slower | ~Same | Numerics regressions | New failures | Fixed | Missing | Failed |
> |---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
> | `NVIDIA H100 80GB HBM3` | `PallasMosaicGpuRaggedDot (ragged_dot)` | 0.804x | 0 | 2 | 1 | 0 | 0 | 0 | 0 | 0 |
> | `NVIDIA H100 80GB HBM3` | `RaggedDot (ragged_dot)` | 0.999x | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 |
> | `NVIDIA H100 80GB HBM3` | `TritonRaggedDot (ragged_dot)` | 1.003x | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 |
>
> _🟢 faster / 🔴 slower: time changed by more than 3%. % close: share of output
> elements within `np.isclose` of the XLA reference. L2 error: ‖out − ref‖. ⚠️
> Numerics regression: NaN, % close down more than 1 point, or L2 error up more
> than 10%. Fixed: fails only on base. Missing: no result on one side (see the
> logs). Failed: fails on both._

How to read it:

*   `PallasMosaicGpuRaggedDot`, the kernel the PR changed, is 🔴 slower on 2 of
    its 3 arg specs, with a geomean speedup of 0.804x. In `report.md`,
    `compute_bound` went from 286.5 µs to 386.4 µs (+34.9%) and `mixtral_8x7b`
    from 2091.8 µs to 2942.6 µs (+40.7%). `memory_bound` is ~same (+1.5%)
    because its tile was already at the minimum size.
*   `RaggedDot` (XLA) and `TritonRaggedDot` don't use the changed code, so they
    act as controls. All their arg specs are ~same, within ±1%, which shows the
    noise level on this machine.
*   No arg spec has a numerics regression, new failure or missing result.

A real PR with this result should fix the slowdown, e.g. by only using the
smaller tile for the shapes where it helps, before it's sent for review.

### Reading the Report

Each implementation and arg spec gets one status:

*   🟢 **faster** / 🔴 **slower**: the mean time changed by more than 3%.
    **~same**: it changed by less than that.
*   ⚠️ **numerics regression**: the output contains NaNs, the share of output
    elements close to the reference (`% close`) dropped by more than 1
    percentage point, or the L2 error to the reference grew by more than 10%.
    Except for NaNs, it's shown next to the timing status.
*   ❌ **new failure**: the arg spec fails with your change but not on base.
*   ✅ **fixed**: the arg spec fails on base but not with your change.
*   **failed**: it fails on both sides, e.g. because the implementation doesn't
    support the arg spec.
*   **missing**: there is no result on one side, e.g. because the arg spec or
    implementation only exists on one side. Check the logs.

The legend at the bottom of each report has the exact definitions.

Numerics are checked against the op's reference implementation (usually the
XLA one in `base.py`). If your PR changes the reference implementation itself,
the numerics columns can't catch its regressions, so check its correctness with
tests instead.

Timings are noisy, so changes close to 3% may not be real. If an arg spec is
borderline, rerun it, e.g. with `--spec_regex`, before investigating. Absolute
times depend on the machine and the timing method, so only compare base and PR
runs from the same machine.

### Before Sending Your PR

Reviewers expect a PR that can change an op's performance or numerics to come
with a benchmark diff. Don't just report regressions:

1.  For each 🔴 slower arg spec, ⚠️ numerics regression and ❌ new failure,
    find the cause and try to fix it. For example, the change might use more
    memory than is available for large shapes, or pick a worse block size for
    small ones. A common fix is to restrict the new code path to the shapes
    where it helps.
2.  Rerun `bench_diff` after fixing.
3.  Paste `summary.md` into your PR description, post `report.md` as a PR
    comment, and attach `base.json` and `pr.json`, so that reviewers can
    regenerate the full reports, including `report.html`.
4.  Below the summary, list each regression you didn't fix and explain why
    it's acceptable, so reviewers can decide case by case.

Never describe a PR with new failures or numerics regressions as
regression-free.

### Reproducing a Report

For reviewers and maintainers:

*   **From the attached results**: `compare` is deterministic, so running it on
    a PR's `base.json` and `pr.json` reproduces its `summary.md`, `report.md`
    and `report.html` exactly. This needs no accelerator:

    ```shell
    python -m tokamax.benchmarks.bench_diff compare --base=base.json \
        --pr=pr.json --output_dir=/tmp/bench_diff
    ```

*   **On your own hardware**: the `Base` and `PR` rows give the commits, and the
    `Command` row gives the exact flags. Check out the PR branch and run `diff`
    with the same `--op`, `--impls`, `--mode`, `--spec_regex` and `--tag`, and
    the PR's base commit as `--base_ref`. Use the device in the `Devices` row
    if you can: times from different devices aren't comparable, but the
    statuses usually should be.

### Troubleshooting

*   **`diff` fails because the base commit has no `bench_diff`**: the base
    must already contain the tool. Rebase your branch onto a newer `main`, or
    pass a newer `--base_ref`.
*   **`diff` must be run from a git checkout**: run it from your clone of
    Tokamax, installed with `pip install -e`, not from an installed package.
*   **Much slower times than expected**: check the `Devices` row. A
    partitioned GPU, e.g. one whose name includes `MIG`, is far slower than the
    whole device. Also make sure nothing else is running on the device.
*   **The process runs out of host memory**: the largest arg specs have very
    large inputs and outputs. Exclude them with `--spec_regex`, or use a
    machine with more host memory, and say which arg specs you left out in the
    PR.
*   **An arg spec fails on both sides**: it's reported as **failed**, with the
    error, e.g. when an implementation doesn't support the arg spec or runs out
    of device memory. This isn't caused by your change, and the run continues
    with the other arg specs.
*   **A ⚠️ Mismatch row in the summary**: base and PR ran on different devices,
    with different JAX versions or in different modes. Rerun both sides with
    the same setup.
