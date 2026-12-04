# PyTorch adapter

Use `collate` for the existing image-only adapter and `collate_targets` for dense and localization supervision. Verify finite masked loss, pinning, and equal training batch counts with the torch extra. Check clipped boxes and the in-frame mask with a chart that leaves the image.

| Module | Responsibility |
| --- | --- |
| [`torch/__init__.py`](../../../../../src/synth_plot/torch/__init__.py) | Optional PyTorch adapter. Import this module after installing the torch extra. |
| [`torch/batch.py`](../../../../../src/synth_plot/torch/batch.py) | Image-only collation and custom batch pinning. |
| [`torch/targets.py`](../../../../../src/synth_plot/torch/targets.py) | Dense and ragged target collation with supervision masks. |
| [`torch/types.py`](../../../../../src/synth_plot/torch/types.py) | Field types for padded PyTorch batches. |

Focused checks: [`tests/test_torch.py`](../../../../../tests/test_torch.py).

```related-files
[torch]
prefixes = ["src/synth_plot/torch/"]
files = [
    "notebooks/05-pytorch-training.ipynb",
    "docs/usage.md",
    "src/synth_plot/sample/localization.py",
    "tests/test_torch.py",
]
```
