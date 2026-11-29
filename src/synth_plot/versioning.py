"""Map project commits to package-version increments."""

from commitizen.config.base_config import BaseConfig
from commitizen.cz.conventional_commits.conventional_commits import (
    ConventionalCommitsCz,
)
from commitizen.providers import get_provider


class SynthPlotCommitizen(ConventionalCommitsCz):
    """Use a minor bump for breaking changes while the package is below one."""

    def __init__(self, config: BaseConfig) -> None:
        super().__init__(config)
        current = get_provider(config).get_version()
        breaking = "MINOR" if current.split(".", 1)[0] == "0" else "MAJOR"
        self.bump_map = {
            r"^.+!$": breaking,
            r"^BREAKING[\-\ ]CHANGE": breaking,
            r"^feat": "MINOR",
            r"^fix": "PATCH",
            r"^perf": "PATCH",
        }
        self.bump_map_major_version_zero = self.bump_map
