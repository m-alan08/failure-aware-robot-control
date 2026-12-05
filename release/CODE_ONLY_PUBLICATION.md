# Approval-only code publication fallback

No commands below were executed. The preferred tag is v1.0.0; live remote refs had no such tag on 2026-12-05. Keep all older branches, artifacts-v1 and old models/results.

## Concrete commit/push/PR commands requiring approval

```bash
test "$(git branch --show-current)" = codex/portfolio-v1
python3 release/prepare_review.py --code-only
git add --pathspec-from-file=release/COMMIT_ALLOWLIST_CODE_ONLY.txt
git diff --cached --check
git diff --cached --stat
# Execute only after the user approves the concise final diff/allowlist:
git commit -m "Ship source-only FetchPush portfolio V1 with verified runtime interfaces"
git push --set-upstream origin codex/portfolio-v1
gh pr create --repo m-alan08/failure-aware-robot-control --base main --head codex/portfolio-v1 \
  --title "Portfolio V1: frozen-policy FetchPush simulation" --body-file release/notes/PR_BODY.md
```

The PR includes the 25 existing G1–G4/consolidation commits inherited from d352a27 beyond main. It adds no H/I/J/hardware/residual branch. The artifact-backed pull_request workflow restores the four exact runtime inputs from the hash-pinned historical release on the remote runner, runs mandatory no-skip tests, both demos/decodes and the bounded reference comparison. It uploads numerical/JUnit evidence only; it does not publish models or rendered footage. This PR execution avoids the earlier workflow_dispatch default-branch bootstrap problem.

After approval/push, inspect the real run (not an invented result):

```bash
gh run list --repo m-alan08/failure-aware-robot-control --workflow portfolio-release.yml --branch codex/portfolio-v1
# Select the actual run ID shown above:
read -r PORTFOLIO_CI_RUN_ID
gh run watch "$PORTFOLIO_CI_RUN_ID" --repo m-alan08/failure-aware-robot-control --exit-status
gh run download "$PORTFOLIO_CI_RUN_ID" --repo m-alan08/failure-aware-robot-control \
  --name portfolio-release-verification --dir artifacts/remote-verification
```

Missing assets/hash mismatch/test skip must fail. Do not alter frozen scientific files or weaken checks. Fix only a reproducible release/environment issue and obtain approval for any scope change. A code-only release cannot claim public runtime installation without separately authorized assets.

## Merge gate

Stop and request the user's explicit approval with the actual PR URL, commit SHA and successful external run evidence before merging. No merge command is authorized here. The user asked to approve merging separately.

## Tag and publish only after the required approvals/checks

After the approved merge and successful verification of the exact release revision:

```bash
git fetch origin main
PORTFOLIO_RELEASE_COMMIT="$(gh pr view codex/portfolio-v1 --repo m-alan08/failure-aware-robot-control --json mergeCommit --jq '.mergeCommit.oid')"
test -n "$PORTFOLIO_RELEASE_COMMIT" && test "$PORTFOLIO_RELEASE_COMMIT" != null
python3 release/prepare_review.py --code-only --source-ref "$PORTFOLIO_RELEASE_COMMIT"
git tag -a v1.0.0 "$PORTFOLIO_RELEASE_COMMIT" -m "Portfolio V1 frozen-policy FetchPush simulation source"
git push origin refs/tags/v1.0.0
gh release create v1.0.0 --repo m-alan08/failure-aware-robot-control --verify-tag --draft \
  --title "Portfolio V1 — FetchPush simulation (source-only)" \
  --notes-file release/notes/CODE_ONLY_RELEASE_NOTES.md \
  artifacts/code-only-candidate/portfolio-v1-code-only-source.tar.gz \
  artifacts/code-only-candidate/portfolio_v1_release_report.html \
  artifacts/code-only-candidate/portfolio_v1_release_report.md \
  artifacts/code-only-candidate/runtime_manifest.json \
  artifacts/code-only-candidate/release-assets.json \
  artifacts/code-only-candidate/RELEASE_NOTES.md \
  artifacts/code-only-candidate/SHA256SUMS
# After the approved draft asset inspection:
gh release edit v1.0.0 --repo m-alan08/failure-aware-robot-control --verify-tag --draft=false
```

Public weights/footage must not be added to these commands merely because a draft exists. The unresolved owner authorization and separate Fetch-media clearance decisions remain explicit. If the user confirms weights/diagnostic rights, a runtime/diagnostic attachment variant can be approved without asserting that Fetch footage is cleared.
