# Exact owner authorization requested — not a grant yet

This file records proposed wording only. No ownership or redistribution permission is assumed. Approve it only if each statement is true; otherwise identify the rights holder/exception.

> I confirm that I own, or am authorized by the owners to license, the three SAC+HER FetchPush checkpoint files and the F1 contact dynamics predictor identified by the four full SHA-256 hashes in configs/portfolio/runtime_manifest.json. These models were trained by our project from scratch on simulator-generated state/action data, with no third-party pretrained weights or externally licensed training dataset requiring a separate redistribution grant. I authorize public redistribution of these exact model files, including their saved normalizers, scalers, optimizer states and metadata, under the repository's MIT license, with its existing copyright notice retained. I also authorize redistribution of our original numerical diagnostic figures under those terms. This authorization covers only rights I control; it does not purport to grant rights to Fetch's third-party robot meshes or to clear rendered robot footage.

After explicit approval, record the approved statement and attribution in release/notes/MODEL_WEIGHTS_LICENSE.md as a sidecar, retaining all model bytes and old manifest bytes. No such license has been created or signed by the agent.

## Separate publication approval

Before any git add/commit/push, approve the final allowlist and diff summary. The proposed initial PR can be code-only: no new runtime/model/media binaries or embedded footage, no force push and no merge. The exact commands are in release/PUBLISH_COMMANDS.md; external artifact-backed CI runs only after the branch/PR action is approved. Merge will require a later explicit approval.

The Fetch-asset media question cannot be resolved by approving the model statement alone. The code-only fallback remains available even if model authorization is not granted. Verification may use the pre-existing local/runtime inputs under the authorized engineering task without publishing those inputs.
