"""Prepare reference fields and run the timed paper experiments."""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache, partial
from itertools import product
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch as th
import yaml

from problems import ANALYTIC_CASES, Problem, analytic_solution, make_problem
from results import audit_endpoint, scratch_directory
from solver import Level, LevelSolve, PDL1P, PSOR, lkk_omega, methods_for_problem, pdl1p_parameters, solve_method


with Path(__file__).with_name('settings.yaml').open(encoding='utf-8') as stream:
    _settings = yaml.safe_load(stream)

_run_settings = _settings['experiment']
DEVICE = _run_settings['device']
COMPILED = _run_settings['compiled']
GRIDS = tuple(_run_settings['grids'])
REPEATS = _run_settings['repeats']
WALL_CAP = _run_settings['wall_cap_seconds']

REFERENCE_N = _settings['reference']['n']
REFERENCE_WALL_CAP = _settings['reference']['wall_cap_seconds']
REFERENCE_DIR = Path(__file__).resolve().parent / 'references'


@dataclass
class Result:
    solution: th.Tensor
    problem: Problem
    target_n: int
    stencil: str
    eta: float
    levels: list[Level]
    status: str
    seconds: float
    failure: str | None = None

    @property
    def sweeps(self):
        return sum(level.sweeps for level in self.levels)

    @property
    def selection_seconds(self):
        return sum(level.selection_seconds for level in self.levels)

    @property
    def eigensolve_seconds(self):
        return sum(level.eigensolve_seconds for level in self.levels)


class Run:
    def __init__(self, case, device, compiled, deadline):
        self.case = case
        self.device = device
        self.compiled = compiled
        self.deadline = deadline
        self.levels = []
        self.current = None
        self.result = None

    def check_deadline(self):
        if perf_counter() >= self.deadline:
            raise TimeoutError

    def problem(self, n):
        return make_problem(self.case, n, device=self.device)

    def start_level(self, operator, initial):
        level = LevelSolve(operator, initial, self.check_deadline)
        self.current = level
        self.levels.append(level.record)
        if not math.isfinite(level.eta):
            raise FloatingPointError('Nonfinite initial projected residual')
        return level


def rotating_schedule(grids, cases, methods, repeats, *, first_cell=0):
    """Cycle the starting method by grid, problem, and repeat."""
    if not callable(methods):
        methods = tuple(methods)
    for cell, (target, case) in enumerate(product(grids, cases), start=first_cell):
        case_methods = tuple(methods(case)) if callable(methods) else methods
        for repeat in range(1, repeats + 1):
            shift = (cell + repeat - 1) % len(case_methods)
            for method in case_methods[shift:] + case_methods[:shift]:
                yield case, target, repeat, method


@contextmanager
def timed_run(case, target, *, device='cpu', compiled=False, wall_cap=WALL_CAP):
    """Time the numerical steps in the experiment and record their endpoint."""
    if not math.isfinite(wall_cap) or wall_cap <= 0:
        raise ValueError('wall_cap must be positive and finite')
    cuda = th.device(device).type == 'cuda'
    with th.no_grad():
        if cuda:
            th.cuda.synchronize(device)
        start = perf_counter()
        run = Run(case, device, compiled, start + wall_cap)
        status, failure = 'converged', None
        try:
            yield run
        except TimeoutError:
            status = 'cap'
        except ArithmeticError as error:
            status, failure = 'failed', str(error)

        if cuda:
            th.cuda.synchronize(device)
        seconds = perf_counter() - start
        level = run.current
        run.result = Result(
            level.u, level.operator.problem, target, level.operator.stencil,
            level.eta, run.levels, status, seconds, failure,
        )
    if status != 'converged':
        reason = f' ({failure})' if failure else ''
        print(f'{"/".join(case)}: requested N{target}, stopped at N{level.record.n}: {status}{reason}', flush=True)


def measure(solver, case, target, *, device='cpu', compiled=False, wall_cap=WALL_CAP):
    """Time a reusable solver, as used for the N1024 reference fields."""
    with timed_run(case, target, device=device, compiled=compiled, wall_cap=wall_cap) as run:
        solver(run, target)
    return run.result


@th.no_grad()
def warm_up(case, grids, stencil, ordering, *, device='cpu', compiled=COMPILED):
    """Specialize the same tensor kernels on synthetic fields outside the timer."""
    if not compiled:
        return
    nonlinear = case[0] == 'nonlinear'
    for n in grids:
        axis = th.linspace(0, 1, n + 1, dtype=th.float64, device=device)
        y, x = th.meshgrid(axis, axis, indexing='ij')
        field = x * (1 - x) * y * (1 - y)
        zero = th.zeros_like(field)
        problem = Problem(n, 1 / n, nonlinear, x, y, zero, th.full_like(field, th.inf),
                          zero, zero)
        if ordering == 'simultaneous':
            operator = PDL1P(problem, field, pdl1p_parameters(case[1]), compiled)
            omega = None
        else:
            operator = PSOR(problem, stencil, ordering, compiled)
            omega = lkk_omega(problem.h)
        _, coefficients = operator.residual(field)
        field = operator.sweep(field, coefficients, omega)
        operator.residual(field)
    if th.device(device).type == 'cuda':
        th.cuda.synchronize(device)


def reference_path(case, method):
    regime, name = case
    return REFERENCE_DIR / f'{regime}_{name}_{method.name}_N{REFERENCE_N}.npz'


def load_reference(case, method):
    """Read one method-matched reference and check its stored endpoint afresh."""
    path = reference_path(case, method)
    if not path.is_file():
        return None
    return _read_certified_reference(path, case, method)


@lru_cache(maxsize=None)
def _read_certified_reference(path, case, method):
    with np.load(path, allow_pickle=False) as saved:
        values = saved['solution']
        metadata = str(saved['case']), str(saved['method']), int(saved['n'])
        if metadata != (':'.join(case), method.name, REFERENCE_N):
            raise ValueError(f'Reference metadata does not match {path.name}')
    _validate_reference(values, case, method, path)
    return values


def _validate_reference(values, case, method, path):
    p = make_problem(case, REFERENCE_N)
    if not audit_endpoint(values, p, method.stencil)['audit_passed']:
        raise ValueError(f'{path.name} does not pass the reference endpoint checks')


def ensure_reference(case, method):
    """Get a certified field, publishing a complete local file only once."""
    values = load_reference(case, method)
    if values is not None:
        return values

    scratch = scratch_directory() / 'reference_publish'
    scratch.mkdir(exist_ok=True)
    print(f'Computing CPU eager N{REFERENCE_N} reference for {":".join(case)} / {method.name}', flush=True)
    result = measure(
        partial(solve_method, method=method), case, REFERENCE_N,
        device='cpu', compiled=False, wall_cap=REFERENCE_WALL_CAP,
    )
    if result.status != 'converged':
        raise RuntimeError(f'Reference {":".join(case)} / {method.name}: {result.status}, eta={result.eta:.6g}')
    values = result.solution.numpy()

    path = reference_path(case, method)
    _validate_reference(values, case, method, path)
    path.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(
        mode='wb', dir=scratch, prefix=path.stem + '_', suffix='.npz', delete=False,
    ) as stream:
        np.savez_compressed(
            stream, solution=values, case=':'.join(case), method=method.name, n=REFERENCE_N,
            eta=result.eta, sweeps=result.sweeps, seconds=result.seconds,
        )
    try:
        os.link(stream.name, path)
    except FileExistsError:
        return _read_certified_reference(path, case, method)
    return values


def reference_on_grid(case, method, n):
    if case in ANALYTIC_CASES:
        p = make_problem(case, n)
        return analytic_solution(case, p.x, p.y).numpy()
    if n >= REFERENCE_N or REFERENCE_N % n:
        return None
    fine = ensure_reference(case, method)
    stride = REFERENCE_N // n
    return fine[::stride, ::stride]


def experiment_references(cases, grids, methods):
    fields = {
        (case, n, method): reference_on_grid(case, method, n)
        for case in cases for n in grids for method in methods_for_problem(case, methods)
    }
    for (case, n, _), field in fields.items():
        if field is None:
            raise ValueError(f'{":".join(case)} N{n} requires a target grid dividing N{REFERENCE_N} below it')
    return fields
