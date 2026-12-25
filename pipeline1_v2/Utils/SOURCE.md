# Code sources

- `Models/net1d.py` and `Models/ecg_founder.py` reuse Pipeline1's official ECGFounder architecture and wrapper. Unused imports were removed. Stage 2 now trains the full backbone.
- `Models/labs_dae.py` and `Modules/labs_lit.py` reuse Pipeline1's import-safe adaptation of PACX-MAE's mask-aware lab DAE and training code.
- `Modules/pacx_lit.py` reuses Pipeline1's reversed PACX contrastive and independent regression objectives. The teacher is JF DenseNet, its feature dimension is 1024, and ECG gets its own learning-rate parameter group.
- `Modules/cl_lit.py`, `Models/prediction.py`, and the Stage 3 data/runner flow reuse Pipeline1's clinical linear probe and masked metrics. Student loading checks the V2 protocol.
- `third_party/jfhealthcare/model` comes from the existing clone of https://github.com/jfhealthcare/Chexpert at commit `4efbb4b251e7908cf855e4494ea6b9d2b8f4fbaa`. Architecture computations are retained. Absolute imports are qualified with the vendored package path.
- The JF preprocessing order comes from commit `6fe16f2` in `data/dataset.py`, preserved as `third_party/jfhealthcare/dataset_checkpoint_era.py`. The adapter uses its inference operations with the released 512/128/64 configuration.
- The optional CXR Lightning wrapper extracts the original `get_loss` function from JF `bin/train.py`. Local dataset paths, training augmentation, and logging are adapted as documented in the README.
- `third_party/ecgfounder` preserves the official downstream notebook and helper source from the existing https://github.com/PKUDigitalHealth/ECGFounder clone. Notebook execution outputs are cleared. MIT licensing is retained.

The default weights remain in their existing Research folders. There are no duplicated weight or dataset files in V2.
