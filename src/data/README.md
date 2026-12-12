# Data pipeline

This package contains dataset loading, train/validation/test splitting, and
image preprocessing for the CNN and CNN-Transformer models.

The CIFAR-10 training split uses random crops and horizontal flips. Validation
and test images are only converted to tensors and normalized so evaluation
remains deterministic.
