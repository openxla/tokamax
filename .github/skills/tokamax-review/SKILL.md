---
name: tokamax-review
description: >-
  Reviews Tokamax changes against docs/contributing.md and docs/code_style.md.
---

<!-- Shared review guidelines for Tokamax CLs (AGENTIC_REVIEW) and GitHub PRs.
Keep this file platform-neutral and avoid duplicating the canonical docs below. -->

## Scope

If you are reviewing a changelist imported by Copybara from a GitHub pull
request (a line matching
`^COPYBARA_INTEGRATE_REVIEW=https://github.com/openxla/tokamax/pull/`), do not
post review comments from this skill; the change is reviewed on GitHub.

## Canonical Guidelines

Read [docs/contributing.md](../../../docs/contributing.md) and
[docs/code_style.md](../../../docs/code_style.md) in full, and review every
change against them.

## Reviewer Judgment

- **Fix root causes, not workarounds:** Do not silence a failing check by
  bypassing it or masking a bug; update stale callers or tests instead of adding
  workarounds to keep them passing.
- **Verify correctness and hardware invariants:** Check numerical accuracy,
  masking/padding, shapes, fallbacks, and device or AOT assumptions directly
  against the diff and surrounding code rather than guessing.
- **Prefer small, focused changes:** Suggest small, well-scoped PRs or CLs that
  make one logical, self-contained change as much as possible, including
  breaking changes up into a stack when possible.
- **Flag every real issue without spam:** Do not cap the number of findings on a
  change with real problems, and skip praise, diff restatements, or minor
  formatting nits already enforced by linters.

## Comment Style

- Write plain, direct inline comments (1-3 sentences). Do not add emoji severity
  badges or multi-section boilerplate headers.
- Lead with what breaks or violates a guideline, state the relevant inputs or
  conditions when applicable, and suggest a concrete fix.
- Include a `suggestion` block only when the fix is small and unambiguous.
- Group repeated instances of the same issue into a single comment instead of
  repeating it across every line.
- When something looks suspicious without clear proof, ask a brief, direct
  question instead of asserting a bug.
- Keep any top-level review summary to 1-2 plain sentences (or omit it when
  there is nothing to summarize).
