"""Section 5.2 — relative source grids and fixed N32."""

from collections import defaultdict
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from solver import CASCADIC_YOUNG, COARSE_N, cascadic_grids, cascadic_young, warm_up_young
from experiment import COMPILED, DEVICE, GRIDS, REPEATS, experiment_references, rotating_schedule, timed_run, warm_up
from problems import CASES
from results import median_wall_row, output_directory, record_observation, summarize_observation, write_csv, write_json


PROBLEMS = CASES
FIXED_SOURCE = f'Fixed N{COARSE_N}'


def source_policies(target):
    """List relative policies that select a source above N32 at the target."""
    sources = reversed(cascadic_grids(target)[1:-1])
    policies = {f'N/{target // source}': target // source for source in sources}
    policies[FIXED_SOURCE] = None
    return policies


def main():
    output = output_directory(__file__, device=DEVICE, compiled=COMPILED)
    references = experiment_references(PROBLEMS, GRIDS, (CASCADIC_YOUNG,))
    grid_levels = cascadic_grids(max(GRIDS))
    if len(grid_levels) == 1:
        raise ValueError(f'Compare source schedules on a target grid of at least N{2 * COARSE_N}')
    policies_by_grid = {n: source_policies(n) for n in GRIDS}

    for regime in dict.fromkeys(case[0] for case in PROBLEMS):
        sample = next(case for case in PROBLEMS if case[0] == regime)
        warm_up(sample, grid_levels, 'N', 'red-black', device=DEVICE, compiled=COMPILED)
    warm_up_young(grid_levels[:-1], COMPILED)

    runs = []
    by_cell = defaultdict(list)
    schedule = (
        job
        for index, (n, policies) in enumerate(policies_by_grid.items())
        for job in rotating_schedule((n,), PROBLEMS, policies, REPEATS, first_cell=index * len(PROBLEMS))
    )
    for case, target, repeat, policy in schedule:
        with timed_run(case, target, device=DEVICE, compiled=COMPILED) as run:
            cascadic_young(run, target, source_divisor=policies_by_grid[target][policy])
        result = run.result
        row = record_observation(
            output, case, policy, repeat, result, compiled=COMPILED,
            reference=references[case, target, CASCADIC_YOUNG],
        )
        runs.append(row)
        by_cell[case, policy, target].append(row)

    # Pick one run using full-precision wall time, breaking ties by repeat number.
    selected = {key: median_wall_row(repeats) for key, repeats in by_cell.items()}
    table = []
    for case, n in product(PROBLEMS, GRIDS):
        for policy in policies_by_grid[n]:
            row = selected[case, policy, n]
            # At the coarser target, an omitted relative policy follows the fixed source.
            previous = selected.get((case, policy, n // 2), selected.get((case, FIXED_SOURCE, n // 2)))
            summary = summarize_observation(row, previous, by_cell[case, policy, n])
            table.append({
                'regime': case[0], 'problem': case[1], 'N': n, 'source_policy': policy,
                **summary,
            })
            print(f'{case[0]}/{case[1]} N{n} {policy}: '
                  f'{row["sweeps"]} sweeps, {row["wall_ms"]:.2f} ms, {row["status"]}')
    write_csv(output / 'results.csv', table)
    write_json(output / 'runs.json', runs)
    print(output)


if __name__ == '__main__':
    main()
