"""Run the full LKK, Cascadic Young, and linear PDL1P benchmark."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from time import time_ns

import torch as th
from torch._dynamo.utils import counters

from experiment import (GRIDS, REFERENCE_N, REPEATS, WALL_CAP, experiment_references,
                        rotating_schedule, timed_run, warm_up)
from problems import ANALYTIC_CASES, CASES
from results import (execution_resources, median_wall_row, record_observation, scratch_directory,
                     summarize_observation, write_csv)
from solver import (CASCADIC_YOUNG, COARSE_N, LINEAR_PDL1P, ORIGINAL_LKK, Method, PDE_TOLERANCE,
                    cascadic_grids, methods_for_problem, solve_method, warm_up_young)


EXECUTION_ORDER = (('cuda', False), ('cuda', True), ('cpu', False), ('cpu', True))
METHODS = (
    Method('Cascade-SOR', 'N', 'lexicographic', 'LKK'),
    Method('Cascade-SOR', 'N', 'red-black', 'LKK'),
    Method('Cascade-SOR', 'M', 'lexicographic', 'LKK'),
    Method('Cascade-SOR', 'M', 'red-black', 'LKK'),
    Method('OSOR', 'N', 'lexicographic', 'LKK'),
    Method('OSOR', 'N', 'red-black', 'LKK'),
    ORIGINAL_LKK,
    Method('OSOR', 'M', 'red-black', 'LKK'),
    CASCADIC_YOUNG,
    LINEAR_PDL1P,
)
SOURCE_FILES = ('full_experiment.py', 'experiment.py', 'problems.py', 'results.py',
                'solver.py', 'settings.yaml', 'requirements.txt')


@dataclass(frozen=True)
class Job:
    device: str
    compiled: bool
    case: tuple[str, str]
    n: int
    repeat: int
    method: Method

    @property
    def cell(self):
        return self.device, self.compiled, self.case, self.n, self.method


def schedule(modes=EXECUTION_ORDER, cases=CASES, grids=GRIDS, repeats=REPEATS):
    jobs = []
    for device, compiled in modes:
        first_cell = EXECUTION_ORDER.index((device, compiled)) * len(cases) * len(grids)
        rows = rotating_schedule(
            grids, cases, lambda case: methods_for_problem(case, METHODS), repeats, first_cell=first_cell,
        )
        jobs.extend(Job(device, compiled, case, n, repeat, method) for case, n, repeat, method in rows)
    return jobs


def warm_up_mode(cases, grids, device, compiled):
    if not compiled:
        return
    for regime in dict.fromkeys(case[0] for case in cases):
        sample = next(case for case in cases if case[0] == regime)
        for stencil in ('M', 'N'):
            for ordering in ('lexicographic', 'red-black'):
                warm_up(sample, cascadic_grids(max(grids)), stencil, ordering,
                        device=device, compiled=compiled)
        if regime == 'linear':
            warm_up(sample, grids, 'N', 'simultaneous', device=device, compiled=compiled)
    if max(grids) > COARSE_N:
        warm_up_young((COARSE_N,), compiled)


def write_object(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def json_fields(fields):
    return {
        key: str(value) if isinstance(value, float) and not math.isfinite(value) else value
        for key, value in fields.items()
    }


def run_experiment(modes=EXECUTION_ORDER, cases=CASES, grids=GRIDS, repeats=REPEATS):
    jobs = schedule(modes, cases, grids, repeats)
    if any(job.device == 'cuda' for job in jobs) and not th.cuda.is_available():
        raise RuntimeError('CUDA is required for the selected execution modes')

    output = scratch_directory() / 'experiment_results' / 'full_experiment' / str(time_ns())
    output.mkdir(parents=True)
    print(output, flush=True)
    code = output / 'source'
    code.mkdir()
    source_hashes = {}
    for name in SOURCE_FILES:
        contents = Path(__file__).with_name(name).read_bytes()
        (code / name).write_bytes(contents)
        source_hashes[name] = hashlib.sha256(contents).hexdigest()

    write_object(output / 'config.json', {
        'jobs': [{**asdict(job), 'method': job.method._asdict()} for job in jobs],
        'planned_observations': len(jobs), 'planned_conditions': len({job.cell for job in jobs}),
        'methods': [method._asdict() for method in METHODS], 'source_sha256': source_hashes,
        'tolerance': PDE_TOLERANCE, 'wall_cap_seconds': WALL_CAP, 'reference_n': REFERENCE_N,
        'repeats': repeats, 'aggregation': 'median-wall-observation',
        'young': {'device': 'cpu', 'compiled': 'same as PDE', 'copy_in_eigensolve_ms': True},
    })
    references = experiment_references(cases, grids, METHODS)
    reference_hashes = {key: hashlib.sha256(field.tobytes()).hexdigest()
                        for key, field in references.items()}

    by_cell = defaultdict(list)
    active_mode = None
    with (output / 'runs.jsonl').open('x', encoding='utf-8') as ledger:
        for ordinal, job in enumerate(jobs, 1):
            mode = job.device, job.compiled
            if mode != active_mode:
                active_mode = mode
                label = f'{job.device}_{"compiled" if job.compiled else "eager"}'
                artifacts = output / label
                artifacts.mkdir()
                write_object(artifacts / 'resources.json', execution_resources(*mode))
                warm_up_mode(cases, grids, *mode)

            reference_key = job.case, job.n, job.method
            compile_check = th._dynamo.config.patch(error_on_recompile=True) if job.compiled else nullcontext()
            graphs_before = counters['stats']['unique_graphs']
            with compile_check, timed_run(job.case, job.n, device=job.device, compiled=job.compiled) as run:
                solve_method(run, job.n, job.method)
            new_graphs = counters['stats']['unique_graphs'] - graphs_before
            if new_graphs:
                raise RuntimeError(f'Graph compilation occurred during timed observation {ordinal}: {job}')
            row = record_observation(
                artifacts, job.case, job.method, job.repeat, run.result, compiled=job.compiled,
                reference=references[reference_key],
            )
            for key in ('npy', 'ply'):
                row[key] = str(Path(label) / row[key])
            row.update(
                ordinal=ordinal, compiled_graphs_during_run=new_graphs,
                reference_kind='analytic' if job.case in ANALYTIC_CASES else 'cpu-eager',
                reference_n=None if job.case in ANALYTIC_CASES else REFERENCE_N,
                reference_sha256=reference_hashes[reference_key],
                levels=[json_fields(asdict(level)) for level in run.result.levels],
            )
            ledger.write(json.dumps(json_fields(row), allow_nan=False) + '\n')
            ledger.flush()
            by_cell[job.cell].append(row)

    selected = {cell: median_wall_row(rows) for cell, rows in by_cell.items()}
    table = []
    for (device, compiled, case, n, method), row in selected.items():
        previous = selected.get((device, compiled, case, n // 2, method))
        table.append({
            'regime': case[0], 'problem': case[1], 'N': n, 'method': method.name,
            **method._asdict(),
            'selected_repeat': row['repeat'], 'selected_ordinal': row['ordinal'],
            **summarize_observation(row, previous, by_cell[device, compiled, case, n, method]),
        })
    write_csv(output / 'results.csv', table)
    write_object(output / 'completion.json', {
        'observations': sum(map(len, by_cell.values())), 'conditions': len(table),
        'statuses': dict(Counter(row['status'] for rows in by_cell.values() for row in rows)),
    })
    return output


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cuda', 'cpu'), nargs='+', default=('cuda', 'cpu'))
    parser.add_argument('--compile', choices=('false', 'true'), nargs='+', default=('false', 'true'))
    parser.add_argument('--plan', action='store_true', help='show the schedule size without running any solves')
    options = parser.parse_args()
    modes = tuple((d, c) for d, c in EXECUTION_ORDER
                  if d in options.device and str(c).lower() in options.compile)
    if options.plan:
        jobs = schedule(modes)
        print(f'{len(jobs)} observations, {len({job.cell for job in jobs})} conditions')
        for mode in modes:
            count = sum((job.device, job.compiled) == mode for job in jobs)
            print(f'{mode[0]} {"compiled" if mode[1] else "eager"}: {count}')
    else:
        run_experiment(modes)


if __name__ == '__main__':
    main()
