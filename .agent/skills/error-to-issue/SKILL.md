---
name: error-to-issue
description: Submit reusable findings from .agent/ERRORS.md as sanitized HoloBrain GitLab issues.
---

# Error to issue

## Prepare

- Run from the repository root; confirm the GitLab project with `git remote -v`.
- Read `.agent/ERRORS.md`; select findings that still need a repository fix.
  Verify current code/docs; skip failures limited to personal setup. If no
  suitable finding exists, report that without creating an issue.
- Combine findings with the same cause. Remove personal paths, identities, job
  details, secrets, and private data; never attach or copy raw incident entries.
- Search open and closed issues with `glab issue list --all --search "$issue_keywords"`.
  Read matches and paginate as needed; add only missing evidence to an existing
  issue instead of creating a duplicate. Do not reopen it automatically.

## Write and submit

Use a concise English problem title, `issue_title`. Write the sanitized body to
a temporary UTF-8 Markdown file, `issue_body_file`:

```markdown
## Problem
Shared failure, trigger, and impact.

## Evidence
Minimal sanitized reproduction or verified code/doc references.
Separate observed results from assumptions.

## Proposed improvement
Repository change that prevents recurrence and how to verify it.
```

```bash
# New issue
glab api projects/:fullpath/issues --method POST \
  --raw-field "title=$issue_title" --field "description=@$issue_body_file"

# Additional evidence for an existing issue
glab api "projects/:fullpath/issues/$issue_iid/notes" --method POST \
  --field "body=@$issue_body_file"
```

## Verify

Use the returned IID to read `glab api "projects/:fullpath/issues/$issue_iid"`
(or read the created note). Check project, title, content, internal newlines,
and privacy; ignore trailing-whitespace trimming. After a timeout, check for
successful creation before retrying. If authentication fails, retain the draft.

Record the URL and promotion status in the local entry; report the issue URL
or pending submission. Keep the log untracked. Leave the issue open unless asked to close it.
