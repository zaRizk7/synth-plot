"""Normalize saved teaching notebook metadata and keep lesson outputs."""

import argparse
import json
from pathlib import Path


def normalized_notebook(path: Path) -> bytes:
    """Return stable notebook JSON with source, figures, and results intact."""
    notebook = json.loads(path.read_bytes())
    for name in ("language_info", "widgets", "signature"):
        notebook["metadata"].pop(name, None)
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        cell["execution_count"] = None
        for name in ("execution", "ExecuteTime", "collapsed", "scrolled"):
            cell["metadata"].pop(name, None)
        for output in cell["outputs"]:
            if "execution_count" in output:
                output["execution_count"] = None
    return (
        json.dumps(notebook, ensure_ascii=False, indent=1, sort_keys=True) + "\n"
    ).encode()


def main() -> None:
    """Normalize notebooks in place or report files that need normalization."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    changed = []
    for path in args.paths:
        content = normalized_notebook(path)
        if content != path.read_bytes():
            if not args.check:
                path.write_bytes(content)
            changed.append(str(path))
    if args.check and changed:
        parser.exit(1, "Normalize notebooks: " + ", ".join(changed) + "\n")


if __name__ == "__main__":
    main()
