"""Compare original LKK OSOR and Cascadic Young, with PDL1P for linear problems."""

from collections import defaultdict
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment import COMPILED, DEVICE, GRIDS, REPEATS, experiment_references, measure, warm_up
from problems import CASES
from results import median_wall_row, output_directory, record_observation, summarize_observation, write_csv, write_json
from solver import (CASCADIC_YOUNG, COARSE_N, LINEAR_PDL1P, ORIGINAL_LKK, PDL1P, PDE_TOLERANCE, PSOR,
                    cascadic_grids, initial_field, lkk_omega, pdl1p_parameters, prolong_projected,
                    warm_up_young, young_parameter)


PROBLEMS = CASES


def original_lkk_osor(run, target):
    """Single-grid obstacle SOR with LKK's relaxation curve."""
    problem = run.problem(target)
    operator = PSOR(problem, 'M', 'lexicographic', run.compiled)
    level = run.start_level(operator, initial_field(problem))
    omega = lkk_omega(problem.h)
    while level.eta > PDE_TOLERANCE:
        level.sweep(omega)
    level.check_endpoint()
    return level.u


def fixed_coarse_young(run, target):
    """Cascadic SOR with the non-contact eigenvalue from the coarsest grid."""
    coarse_n, *finer_grids = cascadic_grids(target)
    coarse = run.problem(coarse_n)
    coarse_operator = PSOR(coarse, 'N', 'red-black', run.compiled)
    coarse_level = run.start_level(coarse_operator, initial_field(coarse))
    omega = lkk_omega(coarse.h)
    while coarse_level.eta > PDE_TOLERANCE:
        coarse_level.sweep(omega)
    coarse_level.check_endpoint()
    coarse_solution = coarse_level.u

    u = coarse_solution
    coarse_gap = None
    for n in finer_grids:
        problem = run.problem(n)
        u = prolong_projected(u, problem)
        operator = PSOR(problem, 'N', 'red-black', run.compiled)
        level = run.start_level(operator, u)
        if level.eta > PDE_TOLERANCE:
            # Scale the coarse gap by (h/h_coarse)^2 before applying Young's formula.
            coarse_gap, omega = young_parameter(
                level.record, coarse, coarse_solution, coarse_gap, run.check_deadline,
                target_h=problem.h, compiled=run.compiled,
            )
            while level.eta > PDE_TOLERANCE:
                level.sweep(omega)
        level.check_endpoint()
        u = level.u
    return u


def linear_pdl1p(run, target):
    """Primal–dual iteration with the two-sided L1 obstacle penalty."""
    problem = run.problem(target)
    u = initial_field(problem)
    r1, r2, mu = pdl1p_parameters(run.case[1])
    operator = PDL1P(problem, u, (r1, r2, mu), run.compiled)
    level = run.start_level(operator, u)
    while level.eta > PDE_TOLERANCE:
        level.sweep(None)
    level.check_endpoint()
    return level.u


def compare_on_grid(problem, n):
    yield ORIGINAL_LKK, measure(original_lkk_osor, problem, n, device=DEVICE, compiled=COMPILED)
    yield CASCADIC_YOUNG, measure(fixed_coarse_young, problem, n, device=DEVICE, compiled=COMPILED)
    if problem[0] == 'linear':
        yield LINEAR_PDL1P, measure(linear_pdl1p, problem, n, device=DEVICE, compiled=COMPILED)


def main():
    output = output_directory(__file__, device=DEVICE, compiled=COMPILED)
    references = experiment_references(PROBLEMS, GRIDS, (ORIGINAL_LKK, CASCADIC_YOUNG, LINEAR_PDL1P))
    warm_up_comparison()

    runs = []
    for problem, n, repeat in product(PROBLEMS, GRIDS, range(1, REPEATS + 1)):
        for method, result in compare_on_grid(problem, n):
            runs.append(record_observation(
                output, problem, method, repeat, result, compiled=COMPILED,
                reference=references[problem, n, method],
            ))

    save_comparison(output, runs)


def warm_up_comparison():
    for regime in dict.fromkeys(case[0] for case in PROBLEMS):
        sample = next(case for case in PROBLEMS if case[0] == regime)
        warm_up(sample, GRIDS, 'M', 'lexicographic', device=DEVICE, compiled=COMPILED)
        warm_up(sample, cascadic_grids(max(GRIDS)), 'N', 'red-black', device=DEVICE, compiled=COMPILED)
        if regime == 'linear':
            warm_up(sample, GRIDS, 'N', 'simultaneous', device=DEVICE, compiled=COMPILED)
    if max(GRIDS) > COARSE_N:
        warm_up_young((COARSE_N,), COMPILED)


def save_comparison(output, runs):
    repeats_by_method = defaultdict(list)
    for row in runs:
        key = row['regime'], row['problem'], row['N'], row['method']
        repeats_by_method[key].append(row)

    # Use the median wall-time observation and take its error and sweep count.
    selected = {key: median_wall_row(repeats) for key, repeats in repeats_by_method.items()}
    table = []
    for (regime, problem, n, method), row in selected.items():
        previous = selected.get((regime, problem, n // 2, method))
        summary = summarize_observation(row, previous, repeats_by_method[regime, problem, n, method])
        table.append({
            'regime': regime, 'problem': problem, 'N': n,
            **{key: row[key] for key in ('solver', 'stencil', 'ordering', 'relaxation')},
            **summary,
        })
        print(f'{regime}/{problem} N{n} {method}: '
              f'{row["sweeps"]} sweeps, {row["wall_ms"]:.2f} ms, {row["status"]}')
    write_csv(output / 'results.csv', table)
    write_json(output / 'runs.json', runs)
    print(output)


if __name__ == '__main__':
    main()
