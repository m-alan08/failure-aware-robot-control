# Publication commands — prepared only, not executed

Run from the codex/portfolio-v1 worktree. **Do not run any mutation below until the owner approves it.** Resolve rights/media, independent verification and CI blockers in FINAL_RELEASE_CHECKLIST.md first. Commands do not merge, rewrite history, force-push or delete branches.

## 1. Inspect and commit the exact allowlist (approval required)

```bash
test "$(git branch --show-current)" = codex/portfolio-v1
git status --short
git diff --check
cat release/COMMIT_ALLOWLIST.txt
# Never replace this with git add . or git add artifacts/.
git add --pathspec-from-file=release/COMMIT_ALLOWLIST.txt
git diff --cached --check
git diff --cached --stat
git diff --cached --name-only
# Inspect the staged diff and confirm no .pt/.tar/.csv.gz, installed data or private logs.
git diff --cached
# Only after staged-content approval:
git commit -m "Package frozen-policy FetchPush portfolio simulation V1"
```

The allowlist includes sanitized public evidence, application code, release docs/manifests, tests and CI. It excludes original local audit/release reports, traces, logs and runtime/model tar. Existing inherited science remains in history unchanged. No staging/commit was performed by this review.

## 2. Push and open the PR (separate approval required)

```bash
git push --set-upstream origin codex/portfolio-v1
gh pr create --repo m-alan08/failure-aware-robot-control \
  --base main --head codex/portfolio-v1 \
  --title "Ship frozen-policy FetchPush simulation portfolio V1" \
  --body-file release/notes/PR_BODY.md
```

The existing main→ancestor spine is 25 commits/127 inherited paths before the new changes. This is a substantive part of the PR review; the command does not merge it. `main` was live-checked at e537d9a on 2026-12-05 and must be rechecked before execution.

## 3. Artifact-backed CI (approval and authorized HTTPS hosting required)

After the workflow is available on the default branch, or via a separately approved workflow bootstrap, run:

```bash
# Supply an authorized review URL; no V1 URL exists yet.
read -r PORTFOLIO_RUNTIME_URL
gh workflow run portfolio-release.yml --repo m-alan08/failure-aware-robot-control \
  --ref codex/portfolio-v1 -f "runtime_bundle_url=$PORTFOLIO_RUNTIME_URL"
gh run list --repo m-alan08/failure-aware-robot-control \
  --workflow portfolio-release.yml --branch codex/portfolio-v1
```

As documented by [GitHub workflow_dispatch](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#workflow_dispatch), the workflow file must exist on the default branch before dispatch; do not promise a pre-merge run merely because --ref is provided. Before that, use the independent package locally/on an authorized machine, or have the owner approve a CI bootstrap. Never use an unapproved public upload to obtain a CI URL. Inspect the successful run's 35-test zero-skip gate and evaluation outputs, not just a green unit CI badge.

## 4. Rebuild attachments for the approved final revision

After the owner merges the reviewed PR (no merge command is proposed here):

```bash
git fetch origin main
PORTFOLIO_RELEASE_COMMIT="$(gh pr view codex/portfolio-v1 \
  --repo m-alan08/failure-aware-robot-control --json mergeCommit --jq '.mergeCommit.oid')"
test -n "$PORTFOLIO_RELEASE_COMMIT"
test "$PORTFOLIO_RELEASE_COMMIT" != null
git cat-file -e "$PORTFOLIO_RELEASE_COMMIT^{commit}"
test -s release/notes/MODEL_WEIGHTS_LICENSE.md
python3 release/prepare_review.py --source-ref "$PORTFOLIO_RELEASE_COMMIT"
cat artifacts/release-candidate/SHA256SUMS
```

This records the actual merged SHA rather than inventing it now. Review the new source/archive checksums and the owner-approved separate weight-license sidecar. The prepared local snapshot package is explicitly uncommitted until this rebuild. **Do not tag d352a27**, which lacks the implementation.

## 5. Tag and upload a draft (separate approval required)

```bash
git tag -a portfolio-v1.0.0 "$PORTFOLIO_RELEASE_COMMIT" \
  -m "Portfolio V1: frozen-policy FetchPush simulation"
git push origin refs/tags/portfolio-v1.0.0
gh release create portfolio-v1.0.0 --repo m-alan08/failure-aware-robot-control \
  --verify-tag --draft --title "Portfolio V1 — failure-aware FetchPush simulation" \
  --notes-file release/notes/RELEASE_NOTES.md \
  artifacts/release-candidate/portfolio-v1-runtime-1.tar \
  artifacts/release-candidate/portfolio-v1-independent-verification.tar.gz \
  artifacts/release-candidate/persistent_recovery_final.mp4 \
  artifacts/release-candidate/intermittent_limitation_final.mp4 \
  artifacts/release-candidate/persistent_recovery_final.png \
  artifacts/release-candidate/intermittent_limitation_final.png \
  artifacts/release-candidate/portfolio_v1_release_report.html \
  artifacts/release-candidate/portfolio_v1_release_report.md \
  artifacts/release-candidate/runtime_manifest.json \
  artifacts/release-candidate/MODEL_WEIGHTS_LICENSE.md \
  artifacts/release-candidate/release-assets.json \
  artifacts/release-candidate/RELEASE_NOTES.md \
  artifacts/release-candidate/SHA256SUMS
```

The owner-approved trained-weight grant is unresolved. The command deliberately requires the future owner-authored release/notes/MODEL_WEIGHTS_LICENSE.md; no such grant was fabricated. Have the owner supply and approve it before the commit/package rebuild. The preparer will then include it as a sidecar and checksum it; the command must fail while it is absent. A draft is still a remote mutation and is not authorized by this document. GitHub creates source archives from the tag separately. --verify-tag prevents accidental auto-tagging of unrelated main.

## 6. Publish the inspected draft (final approval required)

```bash
gh release view portfolio-v1.0.0 --repo m-alan08/failure-aware-robot-control
gh release edit portfolio-v1.0.0 --repo m-alan08/failure-aware-robot-control \
  --verify-tag --draft=false
```

Only after the draft's assets, final commit, rights sidecar, independent verification record and CI evidence are approved. Then test anonymous source/runtime/media download and update README download links/repository description as a separately reviewed documentation change. Do not claim these actions already happened.

References: [gh release create](https://cli.github.com/manual/gh_release_create), [gh release edit](https://cli.github.com/manual/gh_release_edit), [GitHub release model](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases).

## Final-task update

The preferred proposed tag is now **v1.0.0**, confirmed absent in live remote refs. No tag was created. The artifact-backed workflow now runs on the approved PR and can restore only the four required runtime files from hash-pinned existing artifacts-v1 archives. It no longer needs a new public model upload or a default-branch workflow bootstrap for PR verification. Manual dispatch remains available later. CI produces private runner footage for decode tests but uploads only numerical summaries/JUnit; do not expose robot footage without separate clearance.

Until the owner approves rights/publication, the initial proposed commit is the code-only allowlist in release/COMMIT_ALLOWLIST_CODE_ONLY.txt. Replace the original allowlist in the staging command with that file. Exact code-only publication commands are in release/CODE_ONLY_PUBLICATION.md. All earlier commands remain proposals, not executed actions.
