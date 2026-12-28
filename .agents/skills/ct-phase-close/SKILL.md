---
name: ct-phase-close
description: >-
  Prepares a CT-JPEG feature branch for Pull Request review after implementation is complete.
  Use when wrapping up a milestone or phase task before pushing to GitHub. Don't use during
  mid-task debugging or exploration.
---
# CT-JPEG PR & Phase Handoff Checklist

1. Inspect `git status` and `git diff --stat`: confirm zero edits inside `ci/corpus/`, no large binary artifacts, and no temporary files.
2. Inspect `git diff Cargo.toml crates/*/Cargo.toml`: verify any new dependencies are `Apache-2.0` (or compatible permissive) and `ct-jpeg-core` remains zero-FFI and `forbid(unsafe_code)`.
3. Verify current branch is NOT `main` or `master` (`git branch --show-current`).
4. Run `rust-verify` checks completely and report exact command results.
5. Summarize changed files, remaining risks, and whether GitHub Actions label `run-bench` should be applied to the PR.
