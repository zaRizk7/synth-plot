"""Field types for dataset release identities."""

from typing import Annotated

from ..utils.metadata import describe_field

type _DatasetVersion = Annotated[
    str,
    describe_field("Version of the generated dataset release."),
]
type _PackageVersion = Annotated[
    str,
    describe_field("Version of the package that generated the release."),
]
type _RootSeed = Annotated[
    str,
    describe_field("Root seed used to resolve samples in the manifest."),
]
type _ManifestRoot = Annotated[
    str,
    describe_field("Merkle root of the release manifest."),
]
type _ConfigBound = Annotated[
    bool, describe_field("Whether the manifest root binds its configuration.")
]
