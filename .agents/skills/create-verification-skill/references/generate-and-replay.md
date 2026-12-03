# Generate and replay two charts

Run from the checkout with the locked environment installed. Use a disposable
output path. Save the command output and exit status in ignored `reports/`.

```sh
work=$(mktemp -d)
uv run --locked --no-sync synth-plot --help
uv run --locked --no-sync synth-plot generate "$work/samples" --seed skill-smoke --count 2 --format spec --set 'space.sizes=[[192,128]]' --set 'space.quality=[]'
uv run --locked --no-sync python - "$work/samples" <<'PY'
import sys
import numpy as np
from synth_plot import Dataset
from synth_plot.config import load_config

config = load_config(settings=("space.sizes=[[192,128]]", "space.quality=[]"))
source = config.generator(seed="skill-smoke")
archive = Dataset.offline(sys.argv[1])
assert len(archive) == 2
for i in range(len(archive)):
    online, offline = source[i], archive[i]
    assert online.metadata["sample_id"] == offline.metadata["sample_id"]
    np.testing.assert_array_equal(online.image, offline.image)
print("Both sample IDs and images match")
PY
```

Check the output count and parity result. Remove the temporary directory
created by the recipe after the checks. Keep the run log under `reports/`.
