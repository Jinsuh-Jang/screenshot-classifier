# Model Card

## Model

- Architecture: EfficientNet-B0
- Initialization: ImageNet pretrained weights
- Input: RGB screenshot resized to `384x216`
- Output: seven activity classes

## Fine-tuning

- Epochs 1-5: classifier head only
- Epoch 6 onward: final two EfficientNet feature blocks unfrozen
- Classifier learning rate: `3e-4`
- Backbone learning rate: `3e-5`
- Selection metric: validation macro F1

The exact reproducible configuration is stored in [`../configs/train.toml`](../configs/train.toml).

## Intended Use

Personal desktop activity classification from local screenshots. The model should not be treated as a general-purpose user-intent detector.

The bundled application uses CPU inference by default. This keeps installation independent of the user's GPU and CUDA environment; the 10-second inference interval does not require continuous GPU acceleration.

## Limitations

- Training data comes from a limited set of applications and websites.
- Rare classes have substantially less coverage.
- Similar UI layouts can be confused across classes.
- Screenshots can contain sensitive information and should remain local.
