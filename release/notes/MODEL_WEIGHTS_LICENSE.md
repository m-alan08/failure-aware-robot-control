# Owner-authorized model and numerical-figure license

Authorization recorded 2026-12-05. The user confirmed authority and approved the exact proposed authorization in this chat with: “I have authority and you have approval.” This file records that owner authorization; it is not an independent agent finding of ownership or a forged signature.

## Approved statement

I confirm that I own, or am authorized by the owners to license, the three SAC+HER FetchPush checkpoint files and the F1 contact dynamics predictor identified by the four full SHA-256 hashes in configs/portfolio/runtime_manifest.json. These models were trained by our project from scratch on simulator-generated state/action data, with no third-party pretrained weights or externally licensed training dataset requiring a separate redistribution grant. I authorize public redistribution of these exact model files, including their saved normalizers, scalers, optimizer states and metadata, under the repository's MIT license, with its existing copyright notice retained. I also authorize redistribution of our original numerical diagnostic figures under those terms. This authorization covers only rights I control; it does not purport to grant rights to Fetch's third-party robot meshes or to clear rendered robot footage.

## Exact model identities covered

- checkpoints/fetch_push_fp32_seed0/checkpoint.pt: SHA-256 `07f6244471f87c75b374da3aacd67a31ded3330c737074d1ad38d7081aeb8ef9`; 6221125 bytes.
- checkpoints/fetch_push_fp32_seed1/checkpoint.pt: SHA-256 `1f569ab405ed710b17a931fa1c9af44e3cf33f7d5dc7794db1f6a5ea4761aa4f`; 6221125 bytes.
- checkpoints/fetch_push_fp32_seed2/checkpoint.pt: SHA-256 `901ab0c01a2a3a4edda10c51090d532c1d006d95cb3ed71497592e47fd8e09e9`; 6221189 bytes.
- models/contact_predictor/model.pt: SHA-256 `8a960329371c7b31d81ae2e2dc16998fde75d4b4feeeb59b624900127befe363`; 305173 bytes.

The complete original model files remain byte-for-byte unchanged. The grant covers their stored normalizers/scalers and optimizer/metadata state under the repository MIT terms; see LICENSE. It also covers the project's original numerical diagnostic plots. Retain the existing copyright/license notice when redistributing.

The historical runtime tar and embedded runtime manifest are unchanged; their local-review wording records the earlier preparation state. This later, attributable sidecar records the approved grant for the named artifacts without rewriting frozen bytes.

## Exclusion

This authorization does not grant Fetch's third-party robot-mesh rights or clear rendered robot footage. Public robot video and embedded robot recordings remain withheld until that separate question is resolved. No third-party license is overwritten by this statement.
