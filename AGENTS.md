# HoloBrain

## Project goal

Build a cross-embodiment VLA foundation model focused on 3D understanding.
This repository covers RoboTwin and LIBERO data packing, training,
visualization, evaluation, and deployment.

## Development rules

- **Read first.** Inspect the affected code, callers, and tests. Verify paths
  and APIs against the actual checkout before editing.
- **Stay scoped.** Preserve unrelated and in-progress work. Include changes
  needed to solve the task; avoid unrelated refactors and formatting.
- **Keep the design simple.** Keep code concise and easy to understand. Fix the
  root cause and reuse existing utilities and module boundaries. Add constraints,
  dependencies, abstractions, or compatibility layers only when needed.
- **Keep shared modules stable.** Implement most requirements in project-specific
  code or configuration. Change shared modules only for a demonstrated shared
  need or to fix a shared bug.
- **Preserve model efficiency.** Consider training throughput, inference latency,
  and memory use; avoid unnecessary computation, copies, and synchronization
  on hot paths.
- **Keep contracts explicit.** Preserve interfaces and defaults unless the
  task requires a change; update affected callers and document the new behavior.
- **Make failures visible.** Handle expected, recoverable errors narrowly;
  propagate unexpected failures with context instead of silently falling back.
- **Test behavior.** Add or update meaningful regression coverage for logic
  changes and run the relevant checks. Do not weaken assertions or skip checks
  to pass CI. Run only relevant tests locally unless the full suite is necessary
  or explicitly requested by the user.
- **Keep docs useful.** Update affected docs and examples with behavior changes.
  Keep READMEs focused on usage; place implementation rationale near the code.
- **Verify before reporting.** Review the final diff and report checks run,
  results, and unverified behavior. Distinguish unit tests from actual training,
  evaluation, or deployment validation.

## Development workflow

Develop changes for `open_source` on a topic branch. For merge requests, use the
[mr skill](.agent/skills/mr/SKILL.md); for reviews, use the
[code-review skill](.agent/skills/code-review/SKILL.md).
Run the relevant tests and Ruff checks before publishing changes.

## Repository structure

| Path | Purpose |
| --- | --- |
| [holobrain/](holobrain/) | Reusable Python package for data, models, training, metrics, inference, and visualization |
| [projects/data_pack/](projects/data_pack/) | RoboTwin and LIBERO NPZ to LMDB packer and schema |
| [projects/v0.5/](projects/v0.5/) | Public training recipes, scripts, and evaluation |
| [tests/](tests/) | Public release and evaluation regression tests |
| [pyproject.toml](pyproject.toml) | Dependencies and packaging |
| [.agent/skills/](.agent/skills/) | Repository task skills |

Read [README.md](README.md) for setup and the
[HoloBrain-0.5 guide](projects/v0.5/README.md) for workflows.

## Context failures

Record context-related errors and detours in `.agent/ERRORS.md` before finishing,
even if resolved. Review prior entries and update duplicates. Use one line:

```text
[dd-mm-yy HH:MM:SS][topic][agent model]: {Observed failure}.
[29-10-26 19:05:32][GitLab CLI][gpt-6-astra-high]: glab mr view 28 --output json failed with "unknown flag: --output"; used glab api projects/:fullpath/merge_requests/28 to retrieve the MR as JSON.
```

Use local time and a specific model ID; include a fix when known. Keep the log
ignored, untracked, and private; redact sensitive data. Share reusable findings
through the [error-to-issue skill](.agent/skills/error-to-issue/SKILL.md).
