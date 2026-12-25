# Sources and adaptations

- **PathGen**: local reference `../diffusion_model`, upstream https://github.com/Samiran-Dey/PathGen, inspected revision `bb30a4f`. `PathoGen/models/diffusion.py`, `models/model_coattn.py`, `models/model_utils.py`, and `utils/diffusion_utils.py` inform the epsilon-prediction workflow, sinusoidal time MLP, repeated conditioning/transformer stages, encoded-target residual, L1/MSE mixture, and three-sample averaging. This is an adaptation, not a claim of exact reproduction. The reference reports CC-BY-NC-ND 4.0; retain its notices and review its terms before redistributing derived material.
- **JF Healthcare**: https://github.com/jfhealthcare/Chexpert. Required model/config source and Apache-2.0 notice copied from the existing `pipeline1_v2/third_party/jfhealthcare`. Strict pretrained loading and global-average-pooled DenseNet-121 wrapper reused from Pipeline1_v2. Original FPA and five classification heads are not used to form the 1024-dimensional target.
- **ECGFounder**: https://github.com/PKUDigitalHealth/ECGFounder. MIT notice and source preserved under `third_party/ecgfounder`; the existing Net1D architecture and strict checkpoint wrapper are reused. The original 150-label head is removed. The complete backbone is fine-tuned in Stage 1.
- **Labs**: `Models/labs_dae.py` reuses our PACX-style Stage 1 mask-aware DAE architecture. This experiment uses only its encoder, initialized randomly. There is no lab checkpoint or auxiliary lab-reconstruction loss.
- **Preprocessing**: existing Pipeline1_v2 CXR/ECG adapters are reused. Stored SYMILE CXR resizing/cropping cannot be reversed. JF checkpoint-era preprocessing is applied after reversing stored ImageNet normalization. No raw MIMIC download is required.

## Deliberate implementation changes

One pooled CXR vector replaces six gene-expression groups. ECG and lab tokens replace WSI patch conditioning. Timestep information is added directly to the encoded noisy vector; three residual cross-attention/transformer blocks retain the conditioning structure with batch-first PyTorch attention. This supports a single target token without losing time information through a single-key attention operation.

Schedules are registered buffers, per-example schedule coefficients broadcast correctly, posterior noise uses its standard deviation, and intermediate states are not clamped. Train/validation remain separate and test is reserved for final evaluation. The denoiser width is 1024, three blocks, eight heads, feed-forward width 4096, dropout 0.1; these are adaptation settings rather than original model dimensions.

The prediction head is the agreed simple concatenation MLP, **not MCAT_GR**. Its supervised loss is masked BCE with logits for 14 findings; it trains on real CXR features. Proposed and reference inference use the same head. A separate ECG/labs head is trained for the baseline.
