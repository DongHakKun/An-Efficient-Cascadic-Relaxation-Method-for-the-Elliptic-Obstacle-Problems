"""Audit experiment endpoints, summarize results and write artifacts."""

import csv
import json
import math
import os
from pathlib import Path
import re
from time import time_ns

import numpy as np
import torch as th

from solver import Method, PDE_TOLERANCE


def scratch_directory():
    scratch = Path.cwd() / '.codex_tmp'
    if scratch.is_symlink():
        raise ValueError('.codex_tmp must be a local directory')
    scratch.mkdir(exist_ok=True)
    os.environ.update(
        TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch),
        TORCHINDUCTOR_CACHE_DIR=str(scratch / 'inductor'),
        TRITON_CACHE_DIR=str(scratch / 'triton'),
        CUDA_CACHE_PATH=str(scratch / 'cuda'),
    )
    return scratch


def output_directory(script, *, device, compiled):
    script = Path(script)
    scratch = scratch_directory()
    output = scratch / 'experiment_results' / script.parent.name / script.stem / str(time_ns())
    output.mkdir(parents=True)
    resources = execution_resources(device, compiled)
    (output / 'resources.json').write_text(json.dumps(resources, indent=2) + '\n', encoding='utf-8')
    return output


def execution_resources(device, compiled):
    resources = {
        'device': str(device), 'compiled': compiled,
        'torch_version': th.__version__,
        'cuda_version': th.version.cuda,
        'cpu_count': os.cpu_count(),
        'cpu_affinity': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
        'torch_threads': th.get_num_threads(),
        'torch_interop_threads': th.get_num_interop_threads(),
        'parallel_info': th.__config__.parallel_info(),
        'thread_environment': {
            name: os.getenv(name) for name in (
                'OMP_NUM_THREADS', 'OMP_DYNAMIC', 'OMP_THREAD_LIMIT', 'MKL_NUM_THREADS',
                'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'TORCHINDUCTOR_COMPILE_THREADS',
                'TORCHINDUCTOR_CPP_THREADS',
            )
        },
    }
    if th.device(device).type == 'cuda':
        resources['gpu_name'] = th.cuda.get_device_name(device)
    if compiled:
        from torch._inductor import config
        resources['inductor_compile_threads'] = config.compile_threads
    return resources


def write_ply(path, u, problem):
    """Write the full physical grid as a binary FP64 triangle mesh."""
    x = problem.x.detach().cpu().numpy()
    y = problem.y.detach().cpu().numpy()
    vertices = np.stack((x, y, u), axis=-1).astype('<f8', copy=False)
    indices = np.arange(u.size, dtype=np.int32).reshape(u.shape)
    lower_left, lower_right = indices[:-1, :-1].ravel(), indices[:-1, 1:].ravel()
    upper_left, upper_right = indices[1:, :-1].ravel(), indices[1:, 1:].ravel()
    faces = np.empty(2 * lower_left.size, dtype=[('size', 'u1'), ('indices', '<i4', 3)])
    faces['size'] = 3
    faces['indices'][::2] = np.column_stack((lower_left, lower_right, upper_right))
    faces['indices'][1::2] = np.column_stack((lower_left, upper_right, upper_left))
    header = (
        f'ply\nformat binary_little_endian 1.0\nelement vertex {u.size}\n'
        'property double x\nproperty double y\nproperty double z\n'
        f'element face {faces.size}\nproperty list uchar int vertex_indices\nend_header\n'
    )
    with path.open('xb') as stream:
        stream.write(header.encode('ascii'))
        vertices.tofile(stream)
        faces.tofile(stream)


def _physical_residual(u, problem, stencil, lower, upper):
    """Evaluate the equation in flux form and project its residual correction."""
    h = problem.h
    rhs = problem.rhs.detach().cpu().numpy()[1:-1, 1:-1]
    center = u[1:-1, 1:-1]
    west = u[1:-1, :-2] - center
    east = u[1:-1, 2:] - center
    south = u[:-2, 1:-1] - center
    north = u[2:, 1:-1] - center
    if not problem.nonlinear:
        defect = rhs + (west + east + south + north) / h**2
        diagonal = 4 / h**2
    else:
        dx = np.diff(u, axis=1)[1:-1, :] / h
        dy = np.diff(u, axis=0)[:, 1:-1] / h
        cross_y = (u[2:, :] - u[:-2, :]) / (2 * h)
        cross_x = (u[:, 2:] - u[:, :-2]) / (2 * h)
        x_lengths = np.sqrt(1 + dx**2 + ((cross_y[:, :-1] + cross_y[:, 1:]) / 2)**2)
        y_lengths = np.sqrt(1 + dy**2 + ((cross_x[:-1, :] + cross_x[1:, :]) / 2)**2)
        w, e = x_lengths[:, :-1], x_lengths[:, 1:]
        s, n = y_lengths[:-1, :], y_lengths[1:, :]
        if stencil == 'N':
            defect = rhs + (west / w + east / e + south / s + north / n) / h**2
            diagonal = (1 / w + 1 / e + 1 / s + 1 / n) / h**2
        else:
            mean = (w + e + s + n) / 4
            defect = rhs + (2 * (e * west + w * east) / (w + e)
                            + 2 * (n * south + s * north) / (s + n)) / (h**2 * mean)
            diagonal = 4 / (h**2 * mean)
    # Offset the bounds by u to avoid cancellation in the projected correction.
    correction = np.clip(defect / diagonal, lower - center, upper - center)
    return float(np.max(diagonal * np.abs(correction)))


def audit_endpoint(u, problem, stencil):
    """Check the returned array without invoking a solver kernel."""
    expected_shape = (problem.n + 1, problem.n + 1)
    if u.shape != expected_shape or u.dtype != np.float64:
        raise ValueError(f'Expected an FP64 array with shape {expected_shape}')
    lower = problem.lower.detach().cpu().numpy()[1:-1, 1:-1]
    upper = problem.upper.detach().cpu().numpy()[1:-1, 1:-1]
    boundary = problem.boundary.detach().cpu().numpy()
    interior = u[1:-1, 1:-1]
    finite = bool(np.isfinite(u).all())
    feasible = finite and bool(((lower <= interior) & (interior <= upper)).all())
    boundary_exact = (
        np.array_equal(u[[0, -1], :], boundary[[0, -1], :])
        and np.array_equal(u[:, [0, -1]], boundary[:, [0, -1]])
    )
    eta = _physical_residual(u, problem, stencil, lower, upper) if finite else float('inf')
    return {
        'audit_eta': eta,
        'audit_feasible': feasible,
        'audit_boundary_exact': boundary_exact,
        'audit_passed': feasible and boundary_exact and eta <= PDE_TOLERANCE,
    }


def record_observation(output, case, method, repeat, result, *, compiled, reference=None):
    """Audit, score, and export the actual endpoint outside the method timer."""
    configuration = method._asdict() if isinstance(method, Method) else {}
    method = method.name if isinstance(method, Method) else method
    u = result.solution.detach().cpu().numpy()
    last_n, target_n = result.problem.n, result.target_n
    audit = audit_endpoint(u, result.problem, result.stencil)
    status, failure = result.status, result.failure
    if status == 'converged' and not audit['audit_passed']:
        status, failure = 'failed', 'Independent endpoint audit did not pass'
        print(f'{"/".join(case)} N{last_n} {method}: {failure}, eta={audit["audit_eta"]:.3g}', flush=True)

    error = None
    if reference is not None and last_n == target_n:
        error = float(np.abs(u - reference).max())
        if not math.isfinite(error):
            error = None
    tag = re.sub(r'[^A-Za-z0-9_.-]', '_', method)
    stem = f'{case[0]}_{case[1]}_{tag}_targetN{target_n}_lastN{last_n}_r{repeat}'
    npy = output / 'artifacts' / f'{stem}.npy'
    ply = output / 'ply' / f'{stem}.ply'
    npy.parent.mkdir(exist_ok=True)
    ply.parent.mkdir(exist_ok=True)
    with npy.open('xb') as stream:
        np.save(stream, u, allow_pickle=False)
    write_ply(ply, u, result.problem)
    # Device and compilation above describe the PDE. A converged seed may
    # need no eigenvalue at all, so report only actual acquisitions.
    acquisitions = [level for level in result.levels if level.eigen_device is not None]
    return {
        'regime': case[0], 'problem': case[1], 'N': target_n, 'last_N': last_n,
        'method': method, 'repeat': repeat, 'device': str(result.solution.device), 'compiled': compiled,
        **configuration,
        'sweeps': result.sweeps,
        'target_sweeps': result.levels[-1].sweeps if last_n == target_n else 0,
        'wall_s': result.seconds, 'wall_ms': 1000 * result.seconds,
        'selection_ms': 1000 * result.selection_seconds,
        'eigensolve_ms': 1000 * result.eigensolve_seconds,
        'eigen_device': acquisitions[0].eigen_device if acquisitions else None,
        'eigen_compiled': acquisitions[0].eigen_compiled if acquisitions else None,
        'eigen_calls': len(acquisitions),
        'eigen_copy_ms': 1000 * sum(level.eigen_copy_seconds for level in result.levels),
        'selection_pct': 100 * result.selection_seconds / result.seconds,
        'eta': result.eta, 'status': status, 'failure': failure, 'error_linf': error,
        **audit, 'npy': str(npy.relative_to(output)), 'ply': str(ply.relative_to(output)),
    }


def median_wall_row(repeats):
    ordered = sorted(repeats, key=lambda row: (row['wall_s'], row['repeat']))
    return ordered[len(ordered) // 2]


def summarize_observation(row, previous, repeats):
    error = row['error_linf']
    coarse_error = previous['error_linf'] if previous is not None else None
    order = math.log2(coarse_error / error) if coarse_error and error else None
    caps = sum(run['status'] == 'cap' for run in repeats)
    failures = sum(run['status'] == 'failed' for run in repeats)
    notes = []
    if caps:
        notes.append(f'{caps} capped')
    if failures:
        notes.append(f'{failures} failed')
    if row['last_N'] != row['N']:
        notes.append(f'stopped at N{row["last_N"]}')
    if error is not None and row['status'] == 'cap':
        notes.append('error from capped endpoint')
    if order is not None and (row['status'] == 'cap' or previous['status'] == 'cap'):
        notes.append('p includes capped endpoint')
    return {
        **{key: row[key] for key in (
            'device', 'compiled', 'last_N', 'sweeps', 'target_sweeps', 'wall_ms',
            'selection_ms', 'eigensolve_ms', 'eigen_device', 'eigen_compiled', 'eigen_calls',
            'eigen_copy_ms', 'selection_pct', 'error_linf', 'status',
        )},
        'p': order, 'notes': ', '.join(notes),
    }


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        table = csv.DictWriter(stream, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def write_json(path, rows):
    data = [{
        key: str(value) if isinstance(value, float) and not math.isfinite(value) else value
        for key, value in row.items()
    } for row in rows]
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
