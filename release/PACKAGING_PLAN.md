# GitHub V1 release packaging plan

Proposed tag: **portfolio-v1.0.0** (a portfolio scope tag; Python package metadata remains 0.1.0). Do not create this tag or publish without approval. Keep artifacts-v1 and all historical branches untouched.

## Asset layout

Use GitHub Release attachments for the unchanged approximately 19 MB (decimal) runtime tar, both MP4s, both diagnostic PNGs, runtime_manifest.json, the self-contained public HTML/Markdown report, release notes, SHA256SUMS, release-assets.json and the independent-verification tar.gz. Exact current sizes/hashes are in release/release-assets.json and the local prepared directory artifacts/release-candidate. Do not store learned weights/raw media with Git LFS merely for this release; the small source/figure copies and sanitized reports are in the explicit commit allowlist.

GitHub supports attaching binary assets to a tag-based release and provides source archives separately. The verification archive additionally contains model inputs and exact source so it does not rely on a developer's home directory. Use the [official release documentation](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases) and [gh release create](https://cli.github.com/manual/gh_release_create). No GitHub size-limit assumption is needed for this small payload.

The source commit includes the runtime member manifest and primary asset hashes. SHA256SUMS covers every prepared attachment except itself; the verification archive has an internal per-file manifest. Checksums prove identity/integrity, not rights or authenticity against an adversary who controls both bytes and checksums. After approval, anchor the final hashes to the reviewed source commit/tag; optional signing is an owner decision.

## Preparation now

- Build a reviewed allowlist of new source/doc/config/test/workflow files; exclude local original logs, raw episode/step traces, installed checkpoints, caches and draft source snapshots.
- Preserve original audit/release reports locally; create clearly labelled sanitized public derivatives, retaining substantive results and removing developer home paths. No frozen scientific file is edited.
- Copy exact approved media/runtime bytes into artifacts/release-candidate with stable filenames; create manifests and a complete independent-verification package. Do not regenerate demonstrations or scientific results.
- Treat all files as local review material until trained-weight/media permissions are confirmed. The tar's original local-review manifest stays unchanged; publish an owner-approved weight-license sidecar after clearance.

## Approval sequence

1. Resolve weight/model/media rights and review the 25 inherited G1–G4/consolidation commits relative to main. Approve the explicit file allowlist.
2. Approve commit/push and PR creation separately from a release. No merge, force-push or branch deletion is proposed in the command sheet.
3. Have an independent verifier run the handoff and return the specified evidence. Execute the artifact-backed CI workflow with an authorized bundle URL; do not treat ordinary unit CI as full certification.
4. After PR review/merge by the owner, choose the exact release commit, rebuild the handoff from that commit, update the attachment checksums, and review them again. Do not tag an unrelated latest-main commit implicitly.
5. Approve the annotated tag and **draft** release upload; use --verify-tag so gh cannot silently manufacture a tag from default main. Inspect every attachment/rights sidecar and test anonymous download access where intended.
6. Only after final approval, publish the draft with `gh release edit ... --draft=false`. See [official edit documentation](https://cli.github.com/manual/gh_release_edit). Update the repository description manually from its stale residual-RL wording using the accurate prepared portfolio copy; no settings change was made here.

The old public artifacts-v1 release includes broader research datasets and local-path metadata. It is not a model license. Do not delete or overwrite it during V1 packaging, and do not automatically mirror all of it into the portfolio release.

## Final publication fallback

Live refs confirm v1.0.0 is available; prefer that tag over the earlier portfolio-v1.0.0 proposal. The source-only candidate is prepared with `python3 release/prepare_review.py --code-only`. It excludes runtime/model files, new binary figures and both standalone/embedded robot recordings. Its archive is not the private runtime-complete verification handoff. Keep that distinction in download instructions. Final user authorization is required before staging, committing or pushing, and merge approval remains separate. See release/CODE_ONLY_PUBLICATION.md.
