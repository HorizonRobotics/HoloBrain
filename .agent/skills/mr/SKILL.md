---
name: mr
description: Submit or update HoloBrain GitLab MRs targeting open_source, including commit messages, descriptions, and validation.
---

# MR workflow

## Prepare and validate

- Inspect the changes and preserve unrelated work. Fetch `origin/open_source`; for an
  update, confirm the MR with `glab mr view <iid>` and fetch its source branch.
- Build a new source from `origin/open_source`, or an update from the fetched MR source.
  Transfer only requested changes; use a worktree to preserve the user's checkout.
- Use a descriptive branch under `docs/`, `feat/`, `bugfix/`, `chore/`, `scm/`, or `test/`.
- Before committing, run Ruff and the relevant tests for changed Python code.
  For documentation, check local links and symlinks.
- Inspect the staged diff. Before publishing, run `git diff --stat origin/open_source...HEAD`
  and `git diff --check origin/open_source...HEAD` in the source checkout.

## Commit message and MR title

Use English for commits and MRs; keep one logical change per commit.
Use the first line below for both commit subjects and MR titles:

```text
<type>(<scope>): <Description>

<Problem, resulting behavior, and design reason when useful.>

Validation: <actual checks and outcomes, or why not run>

<Optional issue reference or BREAKING CHANGE: footer with migration steps>
```

- Types: `feat|fix|bugfix|docs|style|refactor|perf|test|chore|scm`.
- Scope: affected subsystem, e.g. `dataset`, `model`, `train`, `export`, `eval`, `ci`.
- Start the description with an uppercase ASCII letter and an imperative verb.
  Aim for 72 characters for the whole subject; maximum 180.
- Distinguish passed, failed, skipped, and not-run checks. Tiny spelling/formatting
  fixes may use the subject alone.
- Use `BREAKING CHANGE:`, not `<type>(<scope>)!:`. Omit `Co-Authored-By:` trailers.
- Write squash messages for the final change rather than concatenating commit subjects.

## MR description

Fill the [MR template](Default.md); remove comments and unused optional sections.
For small MRs, use one or two sentences per section. Describe the final diff,
not the work history; refresh the title, description, and validation when scope changes.

## Publish

Set `mr_source_branch` and `mr_title` to the prepared source and final title.
Use SSH push; target `open_source`:

```bash
# New MR
git push origin HEAD:"$mr_source_branch" \
  -o merge_request.create -o merge_request.target=open_source \
  -o "merge_request.title=$mr_title" \
  -o merge_request.remove_source_branch -o merge_request.squash

# Existing MR
git push origin HEAD:"$mr_source_branch" -o "merge_request.title=$mr_title"
```

Prefer fast-forward updates; resolve divergence before pushing. Do not force-push
as an automatic retry or rewrite commits to change metadata. Check for an existing
MR before retrying creation.

Write the description to a temporary UTF-8 Markdown file, `mr_body_file`, using
a file tool or quoted heredoc. Set `mr_iid` to the confirmed MR number. Publish
with file input to preserve newlines:

```bash
glab api "projects/:fullpath/merge_requests/$mr_iid" --method PUT \
  --field "description=@$mr_body_file"
```

Use CLI/API or the web UI for metadata-only updates. If authentication fails,
retain the body file and report the pending update.

## Verify

Read back the MR: confirm its source, `main` target, intended commit, and description
including internal newlines; ignore trailing-whitespace trimming. Report the MR
URL and actual validation, distinguishing pending checks from passed checks.
Remove clean temporary worktrees. Do not merge as part of submission.
