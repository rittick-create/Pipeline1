# Sources and adaptations

- **PathGen**: local reference `../diffusion_model`, upstream https://github.com/Samiran-Dey/PathGen, inspected revision `bb30a4f`. `PathoGen/models/diffusion.py`, `models/model_coattn.py`, `models/model_utils.py`, and `utils/diffusion_utils.py` inform the epsilon-prediction workflow, sinusoidal time MLP, repeated conditioning/transformer stages, encoded-target residual, L1/MSE mixture, and three-sample averaging. This is an adaptation, not a claim of exact reproduction. The reference reports CC-BY-NC-ND 4.0; retain its notices and review its terms before redistributing derived material.
- **JF Healthcare**: https://github.com/jfhealthcare/Chexpert. Required model/config source and Apache-2.0 notice copied from the existing `pipeline1_v2/third_party/jfhealthcare`. Strict pretrained loading reused from Pipeline1_v2; v2 exposes the final feature map and pools it into a 4x4 spatial grid. Original FPA and five classification heads are not used to form the 1024-dimensional target.
- **ECGFounder**: https://github.com/PKUDigitalHealth/ECGFounder. MIT notice and source preserved under `third_party/ecgfounder`; the existing Net1D architecture and strict checkpoint wrapper are reused. The original 150-label head is removed. The complete backbone is fine-tuned in Stage 1.
- **Labs**: `Models/labs_dae.py` reuses our PACX-style Stage 1 mask-aware DAE architecture. This experiment uses only its encoder, initialized randomly. There is no lab checkpoint or auxiliary lab-reconstruction loss.
- **Preprocessing**: existing Pipeline1_v2 CXR/ECG adapters are reused. Stored SYMILE CXR resizing/cropping cannot be reversed. JF checkpoint-era preprocessing is applied after reversing stored ImageNet normalization. No raw MIMIC download is required.

## V2 adaptations

The initial source was copied from sibling `../pathgen` without its caches, results, figures, notebooks, or checkpoints. The source PDF is retained in `docs/proposed_changes.pdf`; the subsequent user instruction changes conditioning from two pooled summaries to 20 pretrained ECG temporal positions plus one projected lab token.

The ECG backbone parameters and official loading remain unchanged; `Net1D.forward_features()` exposes the same computation before `mean(-1)`. The final 20 temporal positions and learned temporal/modality embeddings condition a 16-region CXR denoiser with learned spatial positions. The denoiser uses the existing residual cross-attention/transformer design. Three blocks, eight heads, hidden width 1024, FF width 4096, dropout 0.1, and mixed L1/MSE noise objective remain unchanged.

DDIM: Song, Meng, Ermon, *Denoising Diffusion Implicit Models*, ICLR 2021, https://arxiv.org/abs/2010.02502. The v2 implementation uses epsilon prediction and the eta=0 DDIM update on 100 selected indices of the unchanged 1000-level linear-beta schedule. It returns the clean estimate after the index-0 evaluation. No PathGen nonnegative sampling clamps are used.

The downstream classifier is still the agreed concatenation MLP, not MCAT_GR, trained with real CXR inputs and frozen Stage 1 encoders. Mean pooling over 16 generated/real CXR tokens preserves its input dimensions. Spatial and pooled generation metrics are reported separately. Using spatial targets and more conditioning tokens is a research hypothesis, not a validated performance improvement.
