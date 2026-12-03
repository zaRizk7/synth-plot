# Related-file review

Use the [module pages](modules/README.md) to find the owning files, current
public entry points, and affected tests. The pages also contain the declarations
for the generated index at
[`.agents/verification/related-files.toml`](../../../verification/related-files.toml).

## Resolve the pointers before committing

1. Check the relevant module pages before editing. Update the module table
   and its task guidance when files, signatures, entry points, or contracts
   change. Add a pointer when a new contract links code with docs, tests,
   or a skill. Remove obsolete paths and symbols.
2. Run `uv run --locked --no-sync python tools/related_review.py generate`
   from the repository root. Inspect and stage the generated index when
   membership changes. To regenerate from staged input, use
   `generate --staged`. The command writes the worktree copy of the index.
3. Stage the complete change. Run
   `uv run --locked --no-sync python tools/related_review.py staged`.
   Review each affected group, including removed paths and static import
   notices. Run the relevant tests or verify the contract another way.
   Keep accurate guidance as it is.
4. Put each emitted `Related-Review:` line in the commit message. Replace
   `<review result>` with the evidence or a specific reason. Recalculate
   the line after another staged change touches the group.

The hooks read the Git index. A path identifies what to inspect. The digest
ties the review record to the staged group. The history and pre-push checks
also validate the committed snapshot. Check both the former and current group
members when a file leaves a group.

For an amendment, run the staged command with `--amend`. Use
`SYNTH_PLOT_AMEND=1 git commit --amend -F FILE` to give the hooks the
same comparison base. It is the first parent of the commit being amended.
The history check also uses this parent. Retain matching review records
or replace them after a new review.

## Declare a group

Place a fenced `related-files` block on the owning module page. Use the
group ID as a TOML table name. List exact repository-relative paths under
`files`. Use a directory ending in `/` under `prefixes` to cover that
directory's Python files. Use `symbols` for stable definitions in the
form `source.py:Class.method`. Each declaration includes its containing
page. A file can belong to several groups. Use `fallback = true` on one group to
catch tracked files that have no specific pointer. Review new or changed
fallback members for missing tests, documents, and skill links. Move them
to a specific group when they support a named contract. Unmapped Python
files still need an explicit owner. Never add private or generated local
outputs to Git for review.

The checker parses named Python definitions and shows changes to direct
internal imports. Add explicit pointers for runtime dependencies, CLI and
archive contracts, documents, skills, and tests. An import notice is a
prompt to investigate the dependency. Follow runtime registries and archive
headers by hand. Static imports alone cannot identify these dependencies.
