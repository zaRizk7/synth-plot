"""Isolate the test session from the repository that runs it."""

import os
import subprocess

# Git hooks export the hook repository through variables such as GIT_DIR.
# Clear them so each git fixture acts on its own temporary repository.
for name in subprocess.run(
    ["git", "rev-parse", "--local-env-vars"],
    check=True,
    capture_output=True,
    text=True,
).stdout.split():
    os.environ.pop(name, None)
