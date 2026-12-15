"""Run the five configurations used by the four Section 3 comparisons."""

from argparse import ArgumentParser, BooleanOptionalAction
from collections import defaultdict
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment import COMPILED, DEVICE, GRIDS, REPEATS, experiment_references, rotating_schedule, timed_run, warm_up
from problems import CASES
from results import median_wall_row, output_directory, record_observation, summarize_observation, write_csv, write_json
from solver import CASCADIC_YOUNG, COARSE_N, Method, cascadic_grids, solve_method, warm_up_young


PROBLEMS = CASES
# The four comparisons share the N-stencil red–black LKK cascade.
METHODS = (
    Method('OSOR', 'N', 'red-black', 'LKK'),
    Method('Cascade-SOR', 'M', 'red-black', 'LKK'),
    Method('Cascade-SOR', 'N', 'lexicographic', 'LKK'),
    Method('Cascade-SOR', 'N', 'red-black', 'LKK'),
    CASCADIC_YOUNG,
)
EXECUTION_ORDER = (('cuda', False), ('cuda', True), ('cpu', False), ('cpu', True))


def main(*, device=DEVICE, compiled=COMPILED):
    output = output_directory(__file__, device=device, compiled=compiled)
    references = experiment_references(PROBLEMS, GRIDS, METHODS)

    kernels = dict.fromkeys((method.stencil, method.ordering) for method in METHODS)
    warmup_grids = cascadic_grids(max(GRIDS))
    for regime in dict.fromkeys(case[0] for case in PROBLEMS):
        sample = next(case for case in PROBLEMS if case[0] == regime)
        for stencil, ordering in kernels:
            warm_up(sample, warmup_grids, stencil, ordering, device=device, compiled=compiled)
    if max(GRIDS) > COARSE_N:
        warm_up_young((COARSE_N,), compiled)

    runs = []
    by_cell = defaultdict(list)
    mode = (str(device).split(':', 1)[0], compiled)
    first_cell = EXECUTION_ORDER.index(mode) * len(GRIDS) * len(PROBLEMS)
    schedule = rotating_schedule(GRIDS, PROBLEMS, METHODS, REPEATS, first_cell=first_cell)
    for case, target, repeat, method in schedule:
        with timed_run(case, target, device=device, compiled=compiled) as run:
            solve_method(run, target, method)
        row = record_observation(
            output, case, method, repeat, run.result, compiled=compiled,
            reference=references[case, target, method],
        )
        runs.append(row)
        by_cell[case, method, target].append(row)

    # Pick one run using full-precision wall time, breaking ties by repeat number.
    selected = {key: median_wall_row(repeats) for key, repeats in by_cell.items()}
    table = []
    for case, n, method in product(PROBLEMS, GRIDS, METHODS):
        row = selected[case, method, n]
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
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--device', default=DEVICE, help='PyTorch CPU or CUDA device')
    parser.add_argument('--compile', action=BooleanOptionalAction, default=COMPILED,
                        help='use torch.compile for the numerical kernels')
    options = parser.parse_args()
    main(device=options.device, compiled=options.compile)
