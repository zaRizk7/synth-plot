# PyTorch adapter

Start with the adapter exports in `__init__.py`. Keep the optional import boundary and check the sampler and tensor conversion with the torch extra.

| Module | Responsibility |
| --- | --- |
| [`torch/__init__.py`](../../../../../src/synth_plot/torch/__init__.py) | Optional PyTorch adapter. Import this module after installing the torch extra. |
| [`torch/types.py`](../../../../../src/synth_plot/torch/types.py) | Field types for padded PyTorch batches. |

Focused checks: [`tests/test_torch.py`](../../../../../tests/test_torch.py).

```related-files
[torch]
prefixes = ["src/synth_plot/torch/"]
files = [
    "notebooks/05-pytorch-training.ipynb",
    "tests/test_torch.py",
]
```
