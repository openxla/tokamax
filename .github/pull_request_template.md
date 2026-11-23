## Description

<!-- What does this PR change, and why? -->

## Benchmarks

<!--
If this PR can change an op's performance or numerics, paste the summary from
`python -m tokamax.benchmarks.bench_diff` here, post `report.md` as a PR
comment, and attach `base.json` and `pr.json`. See
https://openxla.org/tokamax/benchmark_diff.
Below the summary, explain any slower arg specs, numerics regressions or new
failures that you didn't fix.
-->

## Checklist

- [ ] I added or updated tests for this change.
- [ ] This PR can't change an op's performance or numerics, or I included a
      benchmark diff across all of the op's `ArgSpecs` above and explained every
      🔴 slower, ⚠️ numerics regression and ❌ new failure.
