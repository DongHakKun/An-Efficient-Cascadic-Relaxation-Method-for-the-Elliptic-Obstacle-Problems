"""Section 5.3.2 — lexicographic (G) versus red–black (H) on Cascade-SOR/N/LKK."""

from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from solver import Method, cascadic_grids, solve_method
from experiment import COMPILED, DEVICE, GRIDS, REPEATS, experiment_references, timed_run, warm_up
from problems import CASES
from results import median_wall_row, output_directory, record_observation, summarize_observation, write_csv, write_json


PROBLEMS = CASES
METHODS = (
    Method('Cascade-SOR', 'N', 'lexicographic', 'LKK'),
    Method('Cascade-SOR', 'N', 'red-black', 'LKK'),
)


def main():
    output = output_directory(__file__, device=DEVICE, compiled=COMPILED)
    references = experiment_references(PROBLEMS, GRIDS, METHODS)

    for regime in dict.fromkeys(case[0] for case in PROBLEMS):
        sample = next(case for case in PROBLEMS if case[0] == regime)
        warm_up(sample, cascadic_grids(max(GRIDS)), 'N', 'lexicographic', device=DEVICE, compiled=COMPILED)
        warm_up(sample, cascadic_grids(max(GRIDS)), 'N', 'red-black', device=DEVICE, compiled=COMPILED)

    runs = []
    by_cell = defaultdict(list)
    for case in PROBLEMS:
        for target in GRIDS:
            # The N-stencil and LKK weight are shared. Change the sweep order at every level.
            for repeat in range(1, REPEATS + 1):
                for method in METHODS:
                    with timed_run(case, target, device=DEVICE, compiled=COMPILED) as run:
                        solve_method(run, target, method)
                    row = record_observation(
                        output, case, method, repeat, run.result, compiled=COMPILED,
                        reference=references[case, target, method],
                    )
                    runs.append(row)
                    by_cell[case, method, target].append(row)

    # Pick one run using full-precision wall time, breaking ties by repeat number.
    selected = {key: median_wall_row(repeats) for key, repeats in by_cell.items()}
    table = []
    for (case, method, n), row in selected.items():
        previous = selected.get((case, method, n // 2))
        summary = summarize_observation(row, previous, by_cell[case, method, n])
        solver, stencil, ordering, relaxation = method
        table.append({
            'regime': case[0], 'problem': case[1], 'N': n,
            'solver': solver, 'stencil': stencil, 'ordering': ordering, 'relaxation': relaxation,
            **summary,
        })
        print(f'{case[0]}/{case[1]} N{n} {method.name}: '
              f'{row["sweeps"]} sweeps, {row["wall_ms"]:.2f} ms, {row["status"]}')
    write_csv(output / 'results.csv', table)
    write_json(output / 'runs.json', runs)
    print(output)


if __name__ == '__main__':
    main()
