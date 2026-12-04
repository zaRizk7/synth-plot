# Sample schema history

The CLI emits the active schema with `synth-plot schema`. The other JSON
files record earlier contracts from the retained Git history. The reader
accepts only the active schema. See the [archive history](archives.md) for
ZIP and indexed storage versions.

| Schema | Source commit | Wire change |
| --- | --- | --- |
| [0.1](sample-0.1.json) | `b309f47` | Define the line chart specification. |
| [0.2](sample-0.2.json) | `7cb2db3` | Add axis reversal fields. |
| [0.3](sample-0.3.json) | `e90ae8d` | Add scale power, curve noise, upper uncertainty, and scene metadata. |
| [0.4](sample-0.4.json) | `348d335` | Record configured draws. |
| [0.5](sample-0.5.json) | `91e76a2` | Record draw order and legend order. |
| [0.6](sample-0.6.json) | `c81c0a6` | Add presentation metadata and expand axis scale choices. |
| [0.7](history/sample-0.7-3be2a1f.json) | `3be2a1f` | Add custom font identity. The schema file still declares 0.6 as the default. |
| [0.7](history/sample-0.7-5ac9daf.json) | `5ac9daf` | Add struct descriptions. |
| [0.7](sample-0.7.json) | `7bc9012` | Advance the render semantics default to 0.4. Retain the last 0.7 snapshot. |
| [0.8](sample-0.8.json) | `6b2e1fb` | Require a format identifier and constrain the supported version pair. |
| [0.9](sample-0.9.json) | `6209137` | Default to 0.9 and also accept 0.8. |
| [0.10](history/sample-0.10-551a943.json) | `551a943` | Require explicit schema and render semantics versions. Retire 0.8 and 0.9 inputs. |
| [0.10](sample-0.10.json) | Active schema | Render semantics 0.7 describes drawn chart elements and exposes the source landmarks for heatmaps. The specification layout stays the same. |

When the schema changes, save the new CLI output as `sample-MAJOR.MINOR.json`.
Add a row for the change. Record the introducing commit for the prior active
schema. If a snapshot changes without a bump, preserve the earlier revision
under `history/` and add a row for the change.
