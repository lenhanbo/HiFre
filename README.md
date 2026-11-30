# HiGAN-Frequency

HiGAN-Frequency keeps the original HiGAN generator, discriminator, recognizer,
writer identifier, objectives, and adaptive gradient balancing. Three
band-specific encoders are fused into one learned 96-D style representation:

```text
[low32, original32, high32] → cross-band fusion → fused style96
                                                    ↓
                                     [noise32 | fused style96]
```

The original image passes through the pipeline's single learned frequency gate:
FFT, a complementary low/high softmax mask at every frequency bin, and one IFFT
for each branch. There is no fixed cutoff and no additional gating inside the
encoders. Low uses a multi-scale 2-D glyph encoder, original pixels use the
unchanged HiGAN `StyleEncoder`, and high uses horizontal `1xL` and vertical
`Lx1` kernels. Cross-band attention and an MLP fuse all three encoder features
before HiGAN splits the unified style hierarchically. There is no fixed
band-to-GBlock assignment. The original-pixel HiGAN encoder remains the VAE
anchor for KL; style reconstruction operates on the fused 96-D style.

The learned FFT split is computed independently over every valid word width,
uses `float32`, reflection padding, and remains differentiable. Because its masks
change during training, low/high bands cannot be precomputed or cached.

## Data protocol

Training uses all 66,603 images and 339 writers in `train_32.hdf5`. There is no
validation split, validation loader, best-checkpoint selection, or per-epoch
FID/KID. `test_32.hdf5` is not opened during training.

After the final epoch, `train.py` loads `checkpoints/last.pth` and evaluates it
exactly once on all 25,766 test images. Every image is its own style reference
and its transcript is regenerated. Global FID/KID use the released SpiS-GAN
fixed 32×128 white-pad/crop preprocessing. These metrics are reporting-only.

The official artifacts are hosted in the
[DAIR-Group/SpiS-GAN Hugging Face repository](https://huggingface.co/DAIR-Group/SpiS-GAN).
The downloader pins their published SHA-256 values and validates the HDF5 schema,
counts, writers, and 81-class alphabet.

## Run

```bash
python -m pip install -r requirements.txt
python scripts/download_spisgan.py --output-dir data
python -m pytest -q
python train.py --config configs/config.yaml --dataset-root data --output outputs/run
```

For a one-batch backward-pass check that never opens the test file:

```bash
python train.py --config configs/config.yaml --dataset-root data \
  --output outputs/smoke --smoke-test
```

Configuration lives in [configs/config.yaml](configs/config.yaml). The relevant
switches are:

```yaml
frequency:
  padding_mode: reflect
  encoder_variant: single_gate_band_fusion_v5
  band_encoders:
    low_kernel_sizes: [3, 5]
    high_directional_lengths: [3, 5, 7]
    fusion_heads: 4
    fusion_hidden_dim: 192
training:
  max_hours: 4.0
  style_reconstruction: true
  save_every_epochs: 5
  preview_every_steps: 2000
  preview_items: 16
```

The upstream HiGAN `Generator`, `Discriminator`, `Recognizer`, and
`WriterIdentifier` remain unchanged. Frequency conditioning supplies the
hierarchical Generator latent in `[noise, low, original, high]` order.

Training writes an annotated panel and companion JSON metadata file under
`OUTPUT/previews/step_NNNNNNNN.{png,json}` every `preview_every_steps` optimizer
iterations. Each row records its writer index, reference text, generated query,
valid widths, deterministic preview seed, and shows the original reference,
FFT-shifted low/high softmax masks, both branches after IFFT, one shared random
style, and the fused multiband reference style. The JSON companion records mask
means and the per-sample softmax-sum error.
Setting `preview_every_steps: 0` disables training previews. The smoke test always
writes one preview, and final evaluation writes an annotated `preview.png` plus
`preview.json` without opening the test split during training.

## Optional generated-style SupCon

SupCon is adapted from the sibling `HiGAN-Contrastive` implementation and is off
by default. Enable it in the single config with `supcon.enabled: true`. Enabled
batches contain two distinct words for each of `writers_per_batch` writers. One
shared noise vector is combined with each fused reference style, the generated
images are encoded again, and supervised contrastive loss groups the resulting
96-D styles by writer. `text_mode` accepts `per_item` or `shared`; `start_step`
and `ramp_steps` control the optional linear weight warm-up. The batch size must
equal `2 * writers_per_batch`. When disabled, training retains the baseline
shuffled loader and does not construct the SupCon graph.

`training.max_hours` is a soft wall-clock limit checked after every completed
batch. At the limit, training writes a final annotated preview and `last.pth`,
then the normal one-shot final evaluation runs from that checkpoint. The current
configuration allows 4 training hours; set it to `0` to disable the limit. A partial epoch never receives an
`epoch_NNN.pth` name.

When style reconstruction is disabled, `info_loss`, `grad_fake_info`, `gp_info`,
and the associated generator-loss term are skipped; `info_loss` and `gp_info`
are logged as zero.

## Kaggle

Open [kaggle/higan_frequency.ipynb](kaggle/higan_frequency.ipynb), edit its single
configuration cell, enable GPU and Internet, then run all cells. The notebook
clones/pulls the chosen branch, downloads and verifies both HDF5 files, runs
compile/unit/smoke checks, trains, performs the final-only evaluation, and shows
the checkpoints, preview, and FID/KID report.

This repository intentionally does not include resume/optimizer-state machinery
or the SupCon/CTC-guided trainer from HiGAN-Contrastive.
"# HiFre" 
"# HiFre" 
