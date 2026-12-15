"""Obstacle solvers, projected transfer, and Young parameter selection."""

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import torch as th
import torch.nn.functional as F
import yaml


with Path(__file__).with_name('settings.yaml').open(encoding='utf-8') as stream:
    _solver_settings = yaml.safe_load(stream)['solver']

PDE_TOLERANCE = _solver_settings['pde_tolerance']
EIGEN_TOLERANCE = _solver_settings['eigen_tolerance']
EIGEN_MAX_ITERATIONS = _solver_settings['eigen_max_iterations']
DIRECTION_EPS_FACTOR = _solver_settings['direction_eps_factor']
COARSE_N = _solver_settings['coarse_n']


# Obstacle SOR and cascadic algorithms

def obstacle_sor(run, n, *, stencil='M', ordering='lexicographic'):
    """Solve on the target grid, starting from the projected obstacle."""
    problem = run.problem(n)
    return solve_lkk_grid(run, problem, initial_field(problem), stencil, ordering)


def cascade_lkk(run, target, *, stencil='N', ordering='red-black'):
    """Solve at N32 and use projected bilinear interpolation on each finer grid."""
    base, *finer_grids = cascadic_grids(target)
    u = obstacle_sor(run, base, stencil=stencil, ordering=ordering)
    for n in finer_grids:
        problem = run.problem(n)
        u = solve_lkk_grid(run, problem, prolong_projected(u, problem), stencil, ordering)
    return u


def cascadic_young(run, target, *, source_divisor):
    """Transfer the gap from the selected converged source at each finer grid."""
    if source_divisor is not None and (
        type(source_divisor) is not int or source_divisor < 2 or source_divisor & (source_divisor - 1)
    ):
        raise ValueError('The source divisor must be a power of two of at least 2')
    base, *finer_grids = cascadic_grids(target)
    coarse = run.problem(base)
    u = solve_lkk_grid(run, coarse, initial_field(coarse), 'N', 'red-black')

    solutions = {base: (coarse, u)}
    gaps = {}
    for n in finer_grids:
        problem = run.problem(n)
        operator = PSOR(problem, 'N', 'red-black', run.compiled)
        level = run.start_level(operator, prolong_projected(u, problem))

        omega = None
        if level.needs_sweep:
            source_n = source_grid(n, source_divisor)
            source, source_solution = solutions[source_n]
            gap, omega = young_parameter(
                level.record, source, source_solution, gaps.get(source_n), run.check_deadline,
                target_h=problem.h, compiled=run.compiled,
            )
            gaps[source_n] = gap
        u = level.finish(omega)
        if source_divisor is not None:
            solutions[n] = (problem, u)
    return u


def cascadic_young32(run, target):
    """Use the converged N32 grid as the source throughout the cascade."""
    return cascadic_young(run, target, source_divisor=None)


def pdl1p(run, target):
    """Solve the linear problem on the target grid with the common stopping rule."""
    problem = run.problem(target)
    initial = initial_field(problem)
    operator = PDL1P(problem, initial, pdl1p_parameters(run.case[1]), run.compiled)
    level = run.start_level(operator, initial)
    return level.finish(None)


# Grid levels and the LKK relaxation parameter

def cascadic_grids(target):
    if type(target) is not int or target < COARSE_N or target & (target - 1):
        raise ValueError(f'Cascade-SOR requires a power-of-two target of at least {COARSE_N}')
    return tuple(2**power for power in range(COARSE_N.bit_length() - 1, target.bit_length()))


def lkk_omega(h):
    """LKK's curve calibrated at h = 1/25 and ω = 1.61."""
    c0 = 25 * (2 / 1.61 - 1)
    return 2 / (1 + c0 * h)


def solve_lkk_grid(run, problem, initial, stencil, ordering):
    operator = PSOR(problem, stencil, ordering, run.compiled)
    level = run.start_level(operator, initial)
    return level.finish(lkk_omega(problem.h))


def source_grid(n, divisor):
    """Choose a completed level, with None selecting the fixed coarsest grid."""
    return COARSE_N if divisor is None else max(COARSE_N, n // divisor)


# Five-point discretization, projection, and sweep updates

class Stencil(NamedTuple):
    west: th.Tensor
    east: th.Tensor
    south: th.Tensor
    north: th.Tensor
    diagonal: th.Tensor
    load: th.Tensor
    residual_scale: th.Tensor


def freeze(u, rhs, h, nonlinear, kind):
    """Build the coefficients, scaled load and physical residual scale."""
    load = h.square() * rhs
    if not nonlinear:
        one = th.ones_like(load)
        diagonal = 4 * one
        return Stencil(one, one, one, one, diagonal, load, diagonal / h.square())

    # Each face uses a direct normal difference and averaged tangential ones.
    dx = (u[1:-1, 1:] - u[1:-1, :-1]) / h
    dy_at_x_face = ((u[2:, 1:] - u[:-2, 1:]) + (u[2:, :-1] - u[:-2, :-1])) / (4 * h)
    dy = (u[1:, 1:-1] - u[:-1, 1:-1]) / h
    dx_at_y_face = ((u[1:, 2:] - u[1:, :-2]) + (u[:-1, 2:] - u[:-1, :-2])) / (4 * h)
    x_length = (1 + dx.square() + dy_at_x_face.square()).sqrt()
    y_length = (1 + dy.square() + dx_at_y_face.square()).sqrt()
    w, e = x_length[:, :-1], x_length[:, 1:]
    s, n = y_length[:-1, :], y_length[1:, :]

    # N discretizes -div(grad u / d), where d = sqrt(1 + |grad u|^2).
    if kind == 'N':
        w, e, s, n = w.reciprocal(), e.reciprocal(), s.reciprocal(), n.reciprocal()
        diagonal = w + e + s + n
        return Stencil(w, e, s, n, diagonal, load, diagonal / h.square())

    # M uses directional harmonic means for the stencil and the face mean for d on the RHS.
    mean_length = (w + e + s + n) / 4
    diagonal = th.full_like(load, 4.0)
    return Stencil(2 * e / (w + e), 2 * w / (w + e),
                   2 * n / (s + n), 2 * s / (s + n),
                   diagonal, mean_length * load, diagonal / (h.square() * mean_length))


def candidate(u, a):
    """Evaluate the unprojected pointwise candidate on one input field."""
    return (
        a.west * u[1:-1, :-2] + a.east * u[1:-1, 2:]
        + a.south * u[:-2, 1:-1] + a.north * u[2:, 1:-1] + a.load
    ) / a.diagonal


def fresh(u, rhs, lower, upper, h, nonlinear, kind):
    a = freeze(u, rhs, h, nonlinear, kind)
    correction = candidate(u, a).clamp(min=lower, max=upper) - u[1:-1, 1:-1]
    return (a.residual_scale * correction).abs().amax(), a


def project_field(u, lower, upper, boundary):
    """Project the interior and impose exact Dirichlet data on all four sides."""
    projected = u.clamp(min=lower, max=upper)
    projected[0, :] = boundary[0, :]
    projected[-1, :] = boundary[-1, :]
    projected[:, 0] = boundary[:, 0]
    projected[:, -1] = boundary[:, -1]
    return projected


def initial_field(problem):
    return project_field(problem.lower, problem.lower, problem.upper, problem.boundary)


def prolong_projected(coarse, fine):
    """Interpolate to the finer grid and project onto its constraints."""
    interpolated = F.interpolate(
        coarse[None, None], size=fine.lower.shape, mode='bilinear', align_corners=True,
    )[0, 0]
    return project_field(interpolated, fine.lower, fine.upper, fine.boundary)


def red_black(u, a, lower, upper, red, omega):
    v = u.clone()
    for color in (red, ~red):
        interior = v[1:-1, 1:-1]
        trial = omega * candidate(v, a) + (1 - omega) * interior
        interior[:] = th.where(color, trial.clamp(min=lower, max=upper), interior)
    return v


def lex_diagonal(u, a, lower, upper, row, col, omega):
    """Update one independent wavefront of the row-major lexicographic sweep."""
    i, j = row - 1, col - 1
    numerator = (a.west[i, j] * u[row, col - 1] + a.east[i, j] * u[row, col + 1]
                 + a.south[i, j] * u[row - 1, col] + a.north[i, j] * u[row + 1, col]
                 + a.load[i, j])
    trial = omega * (numerator / a.diagonal[i, j]) + (1 - omega) * u[row, col]
    u[row, col] = trial.clamp(min=lower[i, j], max=upper[i, j])


def pdl1p_step(u, extrapolated, accumulator, lower, upper, load, r1, r2, mu):
    """One simultaneous primal–dual update with a two-sided L1 penalty."""
    center = u[1:-1, 1:-1]
    laplacian = (extrapolated[1:-1, :-2] + extrapolated[1:-1, 2:]
                 + extrapolated[:-2, 1:-1] + extrapolated[2:, 1:-1]
                 - 4 * extrapolated[1:-1, 1:-1])
    next_accumulator = (accumulator + r1 * (laplacian + load)) / (1 + r1)
    trial = center + r2 * next_accumulator
    updated = th.maximum(trial, th.minimum(trial + r2 * mu, lower))
    updated = th.minimum(updated, th.maximum(trial - r2 * mu, upper))
    next_u, next_extrapolated = u.clone(), extrapolated.clone()
    next_u[1:-1, 1:-1] = updated
    next_extrapolated[1:-1, 1:-1] = 2 * updated - center
    return next_u, next_extrapolated, next_accumulator


@lru_cache(maxsize=None)
def kernel(function, compiled):
    if compiled:
        return th.compile(function, backend='inductor', fullgraph=True, dynamic=True)
    return function


class GridOperator:
    """Data and projected physical residual for one problem grid."""

    def __init__(self, problem, stencil, compiled):
        self.problem = problem
        self.stencil = stencil
        self.lower = problem.lower[1:-1, 1:-1]
        self.upper = problem.upper[1:-1, 1:-1]
        self.h = problem.lower.new_tensor(problem.h)
        self.fresh_kernel = kernel(fresh, compiled)

    def residual(self, u):
        p = self.problem
        eta, coefficients = self.fresh_kernel(
            u, p.rhs[1:-1, 1:-1], self.lower, self.upper, self.h, p.nonlinear, self.stencil
        )
        return float(eta), coefficients


class PSOR(GridOperator):
    """Projected SOR with a lexicographic or red–black sweep order."""

    def __init__(self, problem, stencil, ordering, compiled):
        if stencil not in ('M', 'N') or ordering not in ('lexicographic', 'red-black'):
            raise ValueError('Choose the M- or N-stencil and a supported sweep order')
        super().__init__(problem, stencil, compiled)
        self.ordering = ordering
        indices = th.arange(1, problem.n, device=problem.lower.device)
        if ordering == 'red-black':
            self.red = (indices[:, None] + indices[None, :]) % 2 == 0
            self.sweep_kernel = kernel(red_black, compiled)
        else:
            self.diagonals = []
            for k in range(2, 2 * problem.n - 1):
                rows = indices[max(1, k - problem.n + 1) - 1 : min(problem.n - 1, k - 1)]
                self.diagonals.append((rows, k - rows))
            self.sweep_kernel = kernel(lex_diagonal, compiled)

    def sweep(self, u, coefficients, omega):
        weight = u.new_tensor(omega)
        if self.ordering == 'red-black':
            return self.sweep_kernel(u, coefficients, self.lower, self.upper, self.red, weight)
        v = u.clone()
        for row, col in self.diagonals:
            self.sweep_kernel(v, coefficients, self.lower, self.upper, row, col, weight)
        return v


def pdl1p_parameters(name):
    if name == 'phi1_thick':
        return 0.01, 12.5, 1e8
    # Use the steps of LKK Tables 2–3 and the Table 1 penalty for extra problems.
    return 0.008, 15.625, 0.1 if name in ('phi2', 'elastic_plastic_torsion') else 1e8


class PDL1P(GridOperator):
    """PDL1P state for the linear five-point obstacle problem."""

    def __init__(self, problem, initial, parameters, compiled):
        if problem.nonlinear:
            raise ValueError('PDL1P requires a linear obstacle problem')
        super().__init__(problem, 'N', compiled)
        self.extrapolated = initial.clone()
        self.accumulator = th.zeros_like(self.lower)
        self.load = self.h.square() * problem.rhs[1:-1, 1:-1]
        self.parameters = tuple(initial.new_tensor(value) for value in parameters)
        self.sweep_kernel = kernel(pdl1p_step, compiled)

    def sweep(self, u, _coefficients, _omega):
        u, self.extrapolated, self.accumulator = self.sweep_kernel(
            u, self.extrapolated, self.accumulator, self.lower, self.upper,
            self.load, *self.parameters,
        )
        return u


def feasible(u, problem):
    interior = u[1:-1, 1:-1]
    # The obstacle constrains interior nodes. Boundary nodes are fixed by Dirichlet data.
    return bool(
        th.isfinite(u).all()
        & (interior >= problem.lower[1:-1, 1:-1]).all()
        & (interior <= problem.upper[1:-1, 1:-1]).all()
        & (u[0, :] == problem.boundary[0, :]).all()
        & (u[-1, :] == problem.boundary[-1, :]).all()
        & (u[:, 0] == problem.boundary[:, 0]).all()
        & (u[:, -1] == problem.boundary[:, -1]).all()
    )


# Iteration on one grid and the projected-residual stopping test

@dataclass
class Level:
    n: int
    initial_eta: float
    eta: float
    sweeps: int = 0
    initial_omega: float | None = None
    omega: float | None = None
    source_n: int | None = None
    gap: float | None = None
    transferred_gap: float | None = None
    eigen_residual: float | None = None
    free_nodes: int | None = None
    new_gap: bool = False
    eigen_device: str | None = None
    eigen_compiled: bool | None = None
    selection_seconds: float = 0.0
    eigensolve_seconds: float = 0.0
    eigen_copy_seconds: float = 0.0


class LevelSolve:
    """One grid's iterate with its current coefficients and fresh residual."""

    def __init__(self, operator, u, check_deadline):
        self.operator = operator
        self.u = u
        self.check_deadline = check_deadline
        eta, self.coefficients = operator.residual(u)
        self.record = Level(operator.problem.n, eta, eta)

    @property
    def eta(self):
        return self.record.eta

    @property
    def needs_sweep(self):
        return self.eta > PDE_TOLERANCE

    def sweep(self, omega):
        self.check_deadline()
        if self.record.sweeps == 0:
            self.record.initial_omega = omega
        self.u = self.operator.sweep(self.u, self.coefficients, omega)
        self.record.omega = omega
        self.record.sweeps += 1
        self.record.eta, self.coefficients = self.operator.residual(self.u)
        if not math.isfinite(self.eta):
            raise FloatingPointError('Nonfinite projected residual')

    def finish(self, omega):
        while self.needs_sweep:
            self.sweep(omega)
        self.check_endpoint()
        return self.u

    def check_endpoint(self):
        self.check_deadline()
        if not feasible(self.u, self.operator.problem):
            raise ArithmeticError('Endpoint failed finiteness, obstacle or boundary checks')


# Coarse-grid eigenvalue and Young parameter

@dataclass(frozen=True)
class Gap:
    value: float | None
    residual: float | None
    free_nodes: int


def dst_i(value, dim):
    """Orthonormal DST-I via the imaginary part of an odd extension's FFT."""
    field = value.movedim(dim, -1)
    zero = th.zeros_like(field[..., :1])
    odd = th.cat((zero, field, zero, -field.flip((-1,))), dim=-1)
    modes = -th.fft.rfft(odd).imag[..., 1 : field.shape[-1] + 1]
    return (modes / math.sqrt(2 * (field.shape[-1] + 1))).movedim(-1, dim)


def dst_i_2d(value, sine_basis=None):
    """Apply the orthonormal DST-I on both grid axes."""
    if sine_basis is not None:
        return sine_basis @ (value @ sine_basis)
    return dst_i(dst_i(value, -1), -2)


def young_system(u, rhs, lower, upper, h, nonlinear):
    a = freeze(u, rhs, h, nonlinear, 'N')
    center = u[1:-1, 1:-1]
    free = (lower < center) & (center < upper)
    n = u.shape[0] - 1
    modes = th.arange(1, n, dtype=u.dtype, device=u.device)
    angles = modes * (math.pi / n)
    sine, cosine = angles.sin(), angles.cos()
    initial = sine[:, None] * sine[None, :]
    box_eigenvalues = 1 - (cosine[:, None] + cosine[None, :]) / 2
    # The 31 x 31 sine matrix fits in cache. Reuse it throughout this solve
    # to avoid repeated short batched FFTs. Larger sources retain the FFT.
    sine_basis = None
    if n == COARSE_N:
        phases = (modes[:, None] * modes[None, :]) * (math.pi / n)
        sine_basis = math.sqrt(2 / n) * phases.sin()
    return a, free, initial, box_eigenvalues, sine_basis


def apply_reduced_stencil(vector, indices, diagonal_root, a):
    box = th.zeros_like(a.diagonal).flatten().index_copy(0, indices, vector / diagonal_root)
    box = box.view_as(a.diagonal)
    padded = F.pad(box, (1, 1, 1, 1))
    action = (a.diagonal * box - a.west * padded[1:-1, :-2]
              - a.east * padded[1:-1, 2:] - a.south * padded[:-2, 1:-1]
              - a.north * padded[2:, 1:-1])
    return action.flatten().index_select(0, indices) / diagonal_root


def young_correction(residual, indices, box_eigenvalues, sine_basis, z, previous_direction):
    box = th.zeros_like(box_eigenvalues).flatten().index_copy(0, indices, residual)
    modes = dst_i_2d(box.view_as(box_eigenvalues), sine_basis)
    w = dst_i_2d(modes / box_eigenvalues, sine_basis).flatten().index_select(0, indices)
    w = w - (z @ w) * z
    if previous_direction is not None:
        w = w - (previous_direction @ w) * previous_direction
    return w, w.norm()


def young_ritz_step(z, az, w, w_norm, previous_direction, applied_direction, indices, diagonal_root, a):
    w = w / w_norm
    aw = apply_reduced_stencil(w, indices, diagonal_root, a)
    if previous_direction is None:
        basis = th.stack((z, w), dim=1)
        images = th.stack((az, aw), dim=1)
    else:
        basis = th.stack((z, w, previous_direction), dim=1)
        images = th.stack((az, aw, applied_direction), dim=1)
    small_matrix = basis.T @ images
    _, eigenvectors = th.linalg.eigh((small_matrix + small_matrix.T) / 2)
    weights = eigenvectors[:, 0]
    z = basis @ weights
    z_norm = z.norm()
    z = z / z_norm
    az = (images @ weights) / z_norm

    direction = basis[:, 1:] @ weights[1:]
    direction_image = images[:, 1:] @ weights[1:]
    component = z @ direction
    direction = direction - component * z
    direction_image = direction_image - component * az
    # Form the next residual in the same compiled call as the Ritz update.
    # Directions below the threshold are discarded by the caller.
    norm = direction.norm()
    safe_norm = norm.clamp_min(th.finfo(z.dtype).eps)
    return z, az, direction / safe_norm, direction_image / safe_norm, norm, young_eigen_residual(z, az)


def young_eigen_residual(z, az):
    theta = z @ az
    residual = az - theta * z
    return theta, residual, residual.norm()


@th.no_grad()
def warm_up_young(grids, compiled):
    """Specialize the CPU Young kernels for both Ritz subspace sizes without solving."""
    if not compiled:
        return
    for n in grids:
        axis = th.linspace(0, 1, n + 1, dtype=th.float64, device='cpu')
        y, x = th.meshgrid(axis, axis, indexing='ij')
        u = x * (1 - x) * y * (1 - y)
        interior = u[1:-1, 1:-1]
        rhs = th.zeros_like(u)[1:-1, 1:-1]
        lower = th.zeros_like(u)[1:-1, 1:-1]
        upper = th.ones_like(u)[1:-1, 1:-1]
        h = u.new_tensor(1 / n)
        for nonlinear in (False, True):
            a, _, initial, box_eigenvalues, sine_basis = kernel(young_system, True)(
                u, rhs, lower, upper, h, nonlinear,
            )
            # The reduced vector length depends on the contact set.
            for count in (interior.numel(), interior.numel() - 1):
                indices = th.arange(count, device='cpu')
                diagonal_root = a.diagonal.flatten().index_select(0, indices).sqrt()
                z = initial.flatten().index_select(0, indices) + 0.1
                z = z / z.norm()
                az = kernel(apply_reduced_stencil, True)(z, indices, diagonal_root, a)
                _, residual, _ = kernel(young_eigen_residual, True)(z, az)
                w, norm = kernel(young_correction, True)(residual, indices, box_eigenvalues, sine_basis, z, None)
                z, az, p, ap, _, (_, residual, _) = kernel(young_ritz_step, True)(
                    z, az, w, norm, None, None, indices, diagonal_root, a,
                )
                w, norm = kernel(young_correction, True)(residual, indices, box_eigenvalues, sine_basis, z, p)
                kernel(young_ritz_step, True)(z, az, w, norm, p, ap, indices, diagonal_root, a)


def estimate_gap(problem, u, check_deadline, *, compiled=False, record=None):
    """Acquire one CPU gap, including any transfer in the caller's eigen timer."""
    check_deadline()
    rhs, lower, upper = problem.rhs, problem.lower, problem.upper
    if u.device.type != 'cpu':
        start = perf_counter()
        u, rhs, lower, upper = u.cpu(), rhs.cpu(), lower.cpu(), upper.cpu()
        if record is not None:
            record.eigen_copy_seconds = perf_counter() - start
        check_deadline()
    if record is not None:
        record.eigen_device = str(u.device)
        record.eigen_compiled = compiled
    a, free, initial, box_eigenvalues, sine_basis = kernel(young_system, compiled)(
        u, rhs[1:-1, 1:-1], lower[1:-1, 1:-1], upper[1:-1, 1:-1], u.new_tensor(problem.h), problem.nonlinear,
    )
    indices = free.flatten().nonzero().flatten()
    free_nodes = indices.numel()
    if free_nodes == 0:
        return Gap(None, None, 0)

    apply = kernel(apply_reduced_stencil, compiled)
    eigen_residual = kernel(young_eigen_residual, compiled)
    correct = kernel(young_correction, compiled)
    ritz_step = kernel(young_ritz_step, compiled)
    diagonal_root = a.diagonal.flatten().index_select(0, indices).sqrt()
    z = initial.flatten().index_select(0, indices)
    z = z / z.norm()
    az = apply(z, indices, diagonal_root, a)
    # Avoid dividing by a numerically zero search direction.
    direction_tol = DIRECTION_EPS_FACTOR * th.finfo(u.dtype).eps
    previous_direction = None
    applied_direction = None
    theta, residual, residual_norm = eigen_residual(z, az)
    for iteration in range(EIGEN_MAX_ITERATIONS + 1):
        check_deadline()
        if float(residual_norm) <= EIGEN_TOLERANCE and float(theta) > 0:
            az = apply(z, indices, diagonal_root, a)
            theta, residual, error = eigen_residual(z, az)
            value, error = float(theta), float(error)
            if value > 0 and error <= EIGEN_TOLERANCE:
                check_deadline()
                return Gap(value, error, free_nodes)
        if iteration == EIGEN_MAX_ITERATIONS:
            break

        w, w_norm = correct(residual, indices, box_eigenvalues, sine_basis, z, previous_direction)
        if float(w_norm) <= direction_tol:
            break
        z, az, previous_direction, applied_direction, norm, estimate = ritz_step(
            z, az, w, w_norm, previous_direction, applied_direction, indices, diagonal_root, a,
        )
        theta, residual, residual_norm = estimate
        if float(norm) <= direction_tol:
            previous_direction = applied_direction = None

    raise ArithmeticError('DST–LOPCG did not certify the free-system eigenpair')


def young_omega(gap, source_n, target_n):
    transferred_gap = gap * (source_n / target_n) ** 2
    return 2 / (1 + math.sqrt(transferred_gap * (2 - transferred_gap))), transferred_gap


def young_parameter(record, coarse_problem, coarse_solution, cached_gap, check_deadline, *,
                    target_h, compiled=False):
    """Select Young's parameter from the source gap, or LKK's for an empty system."""
    check_deadline()
    start = perf_counter()
    record.source_n = coarse_problem.n
    gap = cached_gap
    try:
        if gap is None:
            eigen_start = perf_counter()
            try:
                gap = estimate_gap(coarse_problem, coarse_solution, check_deadline,
                                   compiled=compiled, record=record)
            finally:
                record.eigensolve_seconds = perf_counter() - eigen_start
            record.new_gap = True
        if gap.value is None:
            omega = lkk_omega(target_h)
            record.transferred_gap = None
        else:
            omega, record.transferred_gap = young_omega(gap.value, coarse_problem.n, record.n)
        record.gap = gap.value
        record.eigen_residual = gap.residual
        record.free_nodes = gap.free_nodes
    finally:
        record.selection_seconds = perf_counter() - start
    check_deadline()
    return gap, omega


# Solver configurations used in the paper's comparisons.

class Method(NamedTuple):
    solver: str
    stencil: str
    ordering: str
    relaxation: str

    @property
    def name(self):
        return '_'.join(self)


ORIGINAL_LKK = Method('OSOR', 'M', 'lexicographic', 'LKK')
CASCADIC_YOUNG = Method('Cascade-SOR', 'N', 'red-black', 'Young')
LINEAR_PDL1P = Method('PDL1P', 'N', 'simultaneous', 'none')


def methods_for_problem(case, methods):
    """PDL1P is included for linear problems."""
    return tuple(method for method in methods if method != LINEAR_PDL1P or case[0] == 'linear')


def solve_method(run, target, method):
    solver, stencil, ordering, relaxation = method
    if relaxation == 'Young':
        return cascadic_young32(run, target)
    if solver == 'OSOR':
        return obstacle_sor(run, target, stencil=stencil, ordering=ordering)
    if solver == 'PDL1P':
        return pdl1p(run, target)
    return cascade_lkk(run, target, stencil=stencil, ordering=ordering)
