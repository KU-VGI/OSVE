# DMD2 release provenance

This release was selected from the local OSVE research implementation. It
contains the DMD2 SD1.5 **text-to-image backbone used for video editing**.

| Component | Origin |
| --- | --- |
| `osve/sampling.py` | Original one-step sampling utilities; legacy step behavior preserved |
| `osve/tiling.py`, `osve/ufe.py` | Unified-Frame Editing routines extracted from the research notebooks |
| `osve/models.py` | DMD2 SD1.5 model loading and learned inversion encoder |
| `train_inversion_encoder.py` | DMD2 SD1.5 inversion training branch; reconstruction and SAE objectives |
| `osve/anchor.py` | Original anchor selection with GPU distance dtype fixes and optional CLIP import |
| `edit_video.py`, `evaluate.py`, `diagnose_encoder.py` | Standalone editing, evaluation, and diagnostic entry points |
| Browser/Gradio demos | DMD2 inference interfaces, progressive frame delivery, source caches, and temporal stabilization |

Packaging changes make filesystem paths configurable, use the active Python
environment, declare demo dependencies, and report a missing encoder before
loading the generator. The default SD1.5 model ID uses its maintained Hugging Face
repository. Unused SDXL multi-step configuration and sampler exports were omitted.
The one-step inversion, UFE, and loss implementations were preserved.

The source demo used a reconstruction-only 65k inversion checkpoint. The
recon+SAE trainer is also included; those are distinct recipes and weights.
Neither encoder is distributed in Git. An existing compatible checkpoint or a
newly trained full UNet is required, as explained in the main README.

This release excludes Wan/rCM/AnyFlow text-to-video work, SDXL/multi-family
extensions, research-tree symlinks, cluster deployment configuration, Python
environments, datasets, model weights, credentials, logs, and generated outputs.
The example catalog includes only its three active input clips and their posters.
