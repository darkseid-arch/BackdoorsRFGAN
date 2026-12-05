# Model implementation

Source: supplied Remote Sensing 2023, 15, 2580 article, method §§3.1–3.5 and experimental settings §4.2. The author has reviewed this code against the original. This file records the behavior of the packaged version and the details needed to interpret its results.

- RobGF: channel covariance is eigenvalue-square-root normalized, global pooled to a channel descriptor. Spatial mean/max maps are fused. ENLAM uses embedded Gaussian nonlocal attention at at most 16x16 positions. Full feature-resolution attention would be quadratic in image area.
- RobEF: six transformer blocks (3 down, 3 up), four auxiliary boundary maps. Adaptive spatial pooling and interpolation align the token and feature resolutions.
- Generator: three conv encoder stages, gated residual bridge and three skip decoder stages. Output is RGB sigmoid. Intermediate channel widths and residual counts are defined in `model.py`.
- LF-UNet: two downsamplings, ASPP rates 12/24/36, ECA at two decoder levels. Widths are configurable.
- Eq. 42 brightness/contrast/Sobel similarity is implemented with image-level means/standard deviations and gradient energy. Eq. 44 states cGAN loss but does not define a separate real/fake critic (its “discriminator” is a segmentation network). The packaged training script optimizes L1 with weight .4, gradient similarity with weight .6, semantic CE and boundary auxiliary losses. It currently does not optimize the cGAN term; report this distinction when describing training runs made with this package.
- The data loader requires trusted RGB images and class-ID masks, ignores 255 in CE/metrics and uses geographic groups to prevent split leakage. It does not implement trigger generation or label poisoning. Dataset files and official palette mappings must be provided by the user.
- SGD hyperparameters match the reported settings, but poly LR and augmentation are omitted and explicitly documented. Full 1000-epoch training, GPU capacity, true defense efficacy and published accuracy are unverified.
