"""Explore two shard publications, interruptions, and reader checks."""

import argparse
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class State:
    """Track visible slot counts and the progress of one serialized write."""

    manifest: int = 0
    tar: tuple[int, int] = (0, 0)
    index: tuple[int, int] = (0, 0)
    goal: int = 0
    step: int = 0


def transitions(state: State, *, early_manifest: bool) -> Iterator[tuple[str, State]]:
    """Yield every next writer event, including interruption and retry."""
    if state.goal == 0:
        for goal in range(state.manifest + 1, 4):
            yield f"start write for {goal}", replace(state, goal=goal)
        return
    yield "interrupt writer", replace(state, goal=0, step=0)
    counts = (min(state.goal, 2), max(0, state.goal - 2))
    required_steps = 2 * (1 + bool(counts[1]))
    if state.step < required_steps:
        shard, component = divmod(state.step, 2)
        name = ("tar", "index")[component]
        prefix = list(getattr(state, name))
        prefix[shard] = counts[shard]
        yield (
            f"replace shard {shard} {name}",
            replace(state, **{name: tuple(prefix), "step": state.step + 1}),
        )
    if state.step == required_steps or early_manifest:
        yield "publish manifest", replace(state, manifest=state.goal, goal=0, step=0)


def accepts_entry(
    state: State, index: int, *, matching_member: bool, skip_integrity: bool
) -> bool:
    """Return whether a reader accepts a slot with the given member identity."""
    shard, slot = divmod(index, 2)
    return (
        index < state.manifest
        and slot < min(state.tar[shard], state.index[shard])
        and (matching_member or skip_integrity)
    )


def check(*, early_manifest: bool, skip_integrity: bool) -> int:
    """Visit every reachable state and check reader availability and integrity."""
    pending = deque([(State(), ())])
    seen = {State()}
    while pending:
        state, trace = pending.popleft()
        for index in range(state.manifest):
            if not accepts_entry(
                state, index, matching_member=True, skip_integrity=skip_integrity
            ):
                raise ValueError(f"{' → '.join(trace)} leaves entry {index} unreadable")
            if accepts_entry(
                state, index, matching_member=False, skip_integrity=skip_integrity
            ):
                raise ValueError(
                    f"{' → '.join(trace)} accepts mismatched entry {index}"
                )
        for event, next_state in transitions(state, early_manifest=early_manifest):
            if next_state not in seen:
                seen.add(next_state)
                pending.append((next_state, (*trace, event)))
    return len(seen)


def main() -> None:
    """Run the bounded search or one deliberate failure control."""
    parser = argparse.ArgumentParser(description=__doc__)
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--early-manifest", action="store_true")
    controls.add_argument("--skip-integrity", action="store_true")
    args = parser.parse_args()
    try:
        count = check(
            early_manifest=args.early_manifest,
            skip_integrity=args.skip_integrity,
        )
    except ValueError as error:
        parser.exit(1, f"Counterexample: {error}\n")
    print(f"Checked {count} reachable states")


if __name__ == "__main__":
    main()
