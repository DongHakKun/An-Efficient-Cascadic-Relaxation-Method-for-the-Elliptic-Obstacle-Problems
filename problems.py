"""The eight obstacle problems used in the experiments."""

from dataclasses import dataclass
import math

import torch as th


LINEAR = ('phi1_thick', 'phi2', 'elastic_plastic_torsion', 'pyramid', 'spiral')
NONLINEAR = ('phi1_thick', 'phi2_exact', 'paraboloid')
CASES = tuple(('linear', name) for name in LINEAR) + tuple(
    ('nonlinear', name) for name in NONLINEAR
)
ANALYTIC_CASES = {('linear', 'phi2'), ('nonlinear', 'phi2_exact'), ('nonlinear', 'paraboloid')}


@dataclass
class Problem:
    n: int
    h: float
    nonlinear: bool
    x: th.Tensor
    y: th.Tensor
    lower: th.Tensor
    upper: th.Tensor
    rhs: th.Tensor
    boundary: th.Tensor


def thick_obstacle(x, y):
    diamond = (x - 0.6).abs() + (y - 0.6).abs() < 0.04
    circle = (x - 0.6).square() + (y - 0.25).square() < 0.001
    strip = ((y - 0.57).abs() <= 1 / 128) & (0.075 < x) & (x < 0.13)
    return th.where(circle | strip, 4.5, th.where(diamond, 5.0, 0.0))


def radial_profile(x, y, nonlinear):
    radius = th.hypot(x, y)
    contact_radius = 0.756903549868995 if nonlinear else 0.697965148223374
    cap = (1 - radius.square()).clamp_min(0).sqrt()
    return radius, contact_radius, cap


def radial_solution(x, y, nonlinear):
    radius, contact_radius, cap = radial_profile(x, y, nonlinear)
    if nonlinear:
        a = contact_radius**2
        outside = a * (math.acosh(2 / a) - th.acosh(radius.clamp_min(a + 1e-12) / a))
    else:
        a = contact_radius**2 / math.sqrt(1 - contact_radius**2)
        outside = -a * (radius.clamp_min(th.finfo(radius.dtype).tiny) / 2).log()
    return th.where(radius <= contact_radius, cap, outside)


def distance_to_unit_square(x, y):
    return th.minimum(th.minimum(x, 1 - x), th.minimum(y, 1 - y))


def torsion_force(x, y):
    # Each sixth of the unit interval is one side of the triangular wave g(x).
    g = th.zeros_like(x)
    for k in range(6):
        ramp = 6 * x - k
        side = ramp if k % 2 == 0 else 1 - ramp
        g = th.where((k / 6 <= x) & (x <= (k + 1) / 6), side, g)
    ordinary = th.where(x + y <= 1, -70.0, 15.0) * y.exp() * g
    patch = ((x - y).abs() <= 0.1) & (x <= 0.3)
    return th.where(patch, 300.0, ordinary)


def spiral_obstacle(x, y):
    radius = th.sqrt(x.square() + y.square())
    r = radius.clamp_min(1e-30)
    phase = 2 * math.pi / r + math.pi / 2 - th.atan2(y, x)
    value = phase.sin() + r * (r + 1) / (r - 2) - 3 * r + 3.6
    return th.where(radius == 0, 3.6, value)


def paraboloid_profile(x, y):
    a, b, contact_radius = 1.0, 1.5, 0.7
    rho = th.hypot(x / a, y / b)
    kappa = 2 * contact_radius**2 / math.sqrt(1 + 4 * contact_radius**2)
    return a, b, rho, contact_radius, kappa


def paraboloid_problem(x, y):
    a, b, rho, contact_radius, kappa = paraboloid_profile(x, y)
    # Outside contact u = c - kappa acosh(rho/kappa). Differentiate in rho,
    # then use the chain rule for the minimal-surface forcing.
    r = rho.clamp_min(contact_radius)
    t = (r.square() - kappa**2).sqrt()
    slope_over_r = -kappa / (r * t)
    derivative = kappa * (2 * r.square() - kappa**2) / (t**3 * r.square())
    grad_x = slope_over_r * x / a**2
    grad_y = slope_over_r * y / b**2
    u_xx = slope_over_r / a**2 + derivative * x.square() / (a**4 * r)
    u_yy = slope_over_r / b**2 + derivative * y.square() / (b**4 * r)
    u_xy = derivative * x * y / (a**2 * b**2 * r)
    numerator = (1 + grad_y.square()) * u_xx - 2 * grad_x * grad_y * u_xy
    numerator += (1 + grad_x.square()) * u_yy
    forcing = -numerator / (1 + grad_x.square() + grad_y.square()).pow(1.5)
    return 1 - rho.square(), th.where(rho <= contact_radius, 0.0, forcing)


def analytic_solution(case, x, y):
    """Evaluate the analytic solution at the supplied coordinates."""
    if case == ('nonlinear', 'paraboloid'):
        _, _, rho, contact_radius, kappa = paraboloid_profile(x, y)
        c = 1 - contact_radius**2 + kappa * math.acosh(contact_radius / kappa)
        r = rho.clamp_min(contact_radius)
        return th.where(rho <= contact_radius, 1 - rho.square(), c - kappa * th.acosh(r / kappa))
    if case in ANALYTIC_CASES:
        return radial_solution(x, y, nonlinear=(case[0] == 'nonlinear'))
    raise ValueError(f'No analytic solution for {case!r}')


def make_problem(case, n, *, device='cpu'):
    """Sample the square domain, obstacles, forcing and boundary in FP64."""
    if case not in CASES:
        raise ValueError(f'Unknown obstacle problem {case!r}')
    if type(n) is not int or n < 2:
        raise ValueError('N must be an integer of at least 2')
    regime, name = case
    left, right = 0.0, 1.0
    if name in {'phi2', 'phi2_exact', 'paraboloid'}:
        left, right = -2.0, 2.0
    elif name == 'spiral':
        left, right = -1.0, 1.0

    axis = th.linspace(left, right, n + 1, dtype=th.float64, device=device)
    y, x = th.meshgrid(axis, axis, indexing='ij')
    rhs = th.zeros_like(x)
    upper = th.full_like(x, th.inf)
    if name == 'phi1_thick':
        lower = thick_obstacle(x, y)
    elif name in {'phi2', 'phi2_exact'}:
        radius, contact_radius, cap = radial_profile(x, y, nonlinear=(name == 'phi2_exact'))
        lower = th.where(radius <= contact_radius, cap, -1.0)
    elif name == 'paraboloid':
        lower, rhs = paraboloid_problem(x, y)
    elif name == 'spiral':
        lower = spiral_obstacle(x, y)
    else:
        distance = distance_to_unit_square(x, y)
        lower = -distance
        if name == 'elastic_plastic_torsion':
            upper = th.full_like(x, 0.2)
            rhs = torsion_force(x, y)
        elif name == 'pyramid':
            upper = distance
            rhs = th.full_like(x, 10.0)

    boundary = th.zeros_like(x)
    if case in ANALYTIC_CASES:
        edge_x = th.stack((x[0, :], x[-1, :], x[:, 0], x[:, -1]))
        edge_y = th.stack((y[0, :], y[-1, :], y[:, 0], y[:, -1]))
        south, north, west, east = analytic_solution(case, edge_x, edge_y)
        boundary[0, :], boundary[-1, :] = south, north
        boundary[:, 0], boundary[:, -1] = west, east
    return Problem(n, (right - left) / n, regime == 'nonlinear',
                   x, y, lower.to(x), upper, rhs, boundary)
