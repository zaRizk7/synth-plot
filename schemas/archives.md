# Archive schema history

ZIP and indexed archives have independent `MAJOR.MINOR` schema versions.
ZIP stores its version in the manifest and sample metadata. Indexed and
spec-only archives use the same version in the manifest and each record.
The embedded chart specification has its own [schema history](README.md).

Both layouts store `coordinates.plot_bounds` as `(left, bottom, right, top)`
image edges. The public `Coordinates` record uses `(left, top, right,
bottom)`. The readers and writers swap the second and fourth values. The
annotation digest uses the stored order. This conversion leaves the stored
layout unchanged.

The numbers in the tables identify storage milestones in the retained Git
history. Earlier commits wrote integers. The new writers emit the current
string for their format. The readers require that string. Use the writing
package to read an older archive, or generate a new archive.

## ZIP

| Minor | Commit | Storage change |
| --- | --- | --- |
| 0.1 | `477a36f` | Store PNG images, target arrays, and metadata in ZIP bundles. Introduce integer marker `1`. |
| 0.2 | `b309f47` | Record the resolved sample ID and the sample schema and render semantics versions. |
| 0.3 | `7cb2db3` | Store plot bounds in the coordinate record. |
| 0.4 | `7bc9012` | Store retained coverage, paths, and the target profile for sparse samples. |
| 0.5 | `cfdb208` | Record the precise logit inverse when required. |
| 0.6 | `6b2e1fb` | Require the sample format and version pair in bundle metadata. Write standard JSON and remove the logit flag. |
| 0.7 | `6209137` | Include the sample schema in the archive configuration fingerprint. |
| 0.8 | Current | Require the string marker `"0.8"` and verify the header and target array checksums. Match array names against the header and require unique series IDs. |

## Indexed and spec-only

| Minor | Commit | Storage change |
| --- | --- | --- |
| 0.1 | `a4cd4f7` | Introduce indexed tar manifests with integer marker `2` and records with integer marker `1`. |
| 0.2 | `7e00768` | Add lossless array encodings and deferred masks. Write integer record marker `2`. |
| 0.3 | `7bc9012` | Retain paths and coverage for sparse samples. |
| 0.4 | `cfdb208` | Add the precise logit option to stored coordinates. |
| 0.5 | `6b2e1fb` | Remove the logit flag and accept only integer record marker `2`. Require the sample format identifier. |
| 0.6 | `6209137` | Include the sample schema in the archive configuration fingerprint. |
| 0.7 | Current | Require the string marker `"0.7"` in manifests and records. |

Add one row when the storage contract changes. Increase only the minor
before 1.0. A change to the package, sample schema, or render semantics
version alone does not require a change to the archive layout version.
