# -*- coding: utf-8 -*-
"""Numba-backed fast solver for the formal `LCDM_SG.SGWB_iter()` fast profile.

The user-facing fast preset combines fixed-step tensor propagation, an exact
reheating-kink split, a goal-oriented frequency grid, and PCHIP bolometric
integration. Historical accuracy modes remain available for validation
compatibility; the independent continuous-sigma reference lives in
`reference.py`. LSODA fallback is controlled by the high-level API and is never
implicit when fallback is disabled.

The fast path is not bit-identical to LSODA. Accuracy and runtime statements
are scoped to dated artifacts and protocols; see `docs/accuracy.md`,
`docs/benchmarks.md`, and `docs/experiment_catalog.md`. Point-local error
telemetry is not a uniform certification over parameter space.

Numba compiles and caches kernels on first use. Separate cold/JIT startup from
warm timing and record the thread/resource configuration with each benchmark.

中文说明：本模块实现唯一正式的用户可见 fast 求解档位，包含固定步长张量传播、精确再加热
kink 拆分、goal 频率网格和默认 PCHIP 玻尔积分。旧精度档位只为验证兼容保留；独立连续
`sigma(N)` reference 位于 `reference.py`。LSODA 回退由高层 API 显式控制，未启用时不会
静默切换。fast 与 LSODA 的数值结果不保证逐位相同；精度、速度和局部误差遥测都须结合
对应日期的实验协议阅读，局部预算也不代表全参数空间认证。Numba 首次编译成本应与预热后
耗时分开记录。
"""

import math
import os as _os
from contextlib import nullcontext
from dataclasses import fields, replace
from functools import lru_cache
from threading import RLock

import numpy as np
from numba import config as numba_config
from numba import (
    get_num_threads,
    get_parallel_chunksize,
    njit,
    prange,
    set_num_threads,
    set_parallel_chunksize,
    threading_layer,
)
from scipy import integrate, interpolate

from . import global_param as gp
from ._resources import package_path
from ._wkb_transfer import wkb_transfer_embedded as _wkb_transfer_embedded
from .config import FastSolverConfig
from .functions import int_FD
from .LCDM_stiff_Neff import _has_exact_zero_tensor_amplitude

_FAST_SOLVER_CONFIG_KEYS = frozenset(
    field.name for field in fields(FastSolverConfig) if field.init
)

__all__ = [
    "SGWB_iter_fast",
    "gen_fast",
    "set_threads",
    "set_col_step",
    "set_h",
    "set_z_tail",
    "get_settings",
    "apply_accuracy_mode",
    "ACCURACY_MODES",
    "USER_FAST_PROFILES",
    "FAST_PROFILES",
    "normalize_accuracy_mode",
    "is_validation_mode",
    "MODE_ROLE",
    "FastSolverConfig",
    "get_config",
    "resolve_config",
    "max_threads",
    "integrate_frequency_pchip",
    "integrate_frequency_quadrature",
    "estimate_frequency_quadrature_local",
    "pchip_integral_breakdown",
]

# Numba's configured pool limit can exceed the current thread mask if the host
# lowered it before importing this module. Keep both values distinct.
# 最大线程数取 Numba 的 NUMBA_NUM_THREADS 配置；宿主可能已先缩小当前线程掩码。
_MAX_THREADS = numba_config.NUMBA_NUM_THREADS
_THREADS = get_num_threads()
_NUMBA_CONFIG_LOCK = RLock()
_WKB3_ERROR_TOLERANCE = 1.0e-5
_PHASE_CURVATURE_TOLERANCE = 1.0e-5
# Limit the terminal rotation error from phase quadrature to 0.1 mrad.
_PRESENT_PHASE_LOG_ERROR_LIMIT = math.log(1.0e-4)
_STATE_RESIDUAL_REL_TOLERANCE = 1.0e-2
_STATE_RESIDUAL_PANEL_DEFECT = 5.0e-1
_WKB3_MIN_SUBSTEPS = 64


def _numba_layer_is_threadsafe():
    """Return whether the initialized Numba parallel backend supports concurrent calls.

    中文：只有已初始化的 TBB/OpenMP 后端允许并发调用；未初始化时保守返回 False。
    """
    try:
        return threading_layer() in ("tbb", "omp")
    except ValueError:
        return False


_fast_threads_env = _os.environ.get("FAST_THREADS")
if _fast_threads_env is not None:
    _THREADS = int(_fast_threads_env)
    if not 1 <= _THREADS <= _MAX_THREADS:
        raise ValueError("FAST_THREADS must be an integer in [1, %d], got %r" % (_MAX_THREADS, _fast_threads_env))
    set_num_threads(_THREADS)

# Legacy module-global default; the public `fast` preset sets col_step=8.
# 这是旧模块全局默认值；正式 `fast` 预设使用 col_step=8。
_COL_STEP = 4
_fast_col_step_env = _os.environ.get("FAST_COL_STEP")
if _fast_col_step_env is not None:
    _COL_STEP = int(_fast_col_step_env)
    if not 1 <= _COL_STEP <= 8:
        raise ValueError("FAST_COL_STEP must be an integer in [1, 8], got %r" % _fast_col_step_env)

# Legacy fixed-step/Nv-grid setting. The public `fast` preset overrides it with
# h=0.005; this module default remains for manual-settings compatibility.
# 该值是旧模块手动设置的默认 h；正式 `fast` 预设会覆盖为 h=0.005。
_FAST_H = 0.01
_fast_h_env = _os.environ.get("FAST_H")
if _fast_h_env is not None:
    _FAST_H = float(_fast_h_env)
    if not 1e-4 <= _FAST_H <= 0.1:
        raise ValueError("FAST_H must be in [1e-4, 0.1], got %r" % _fast_h_env)

# Deep-subhorizon analytic-tail threshold (z = ln(k/aH) at which the numerical
# stepping hands over to the analytic tail).  The original LSODA path uses the
# same z_tail value when configured (see functions.solve_SGWB).
# z_tail 是数值积分切换到解析尾部时的深亚视界阈值；原始 LSODA 路径配置后也使用该值。
_Z_TAIL = 5.0
_fast_ztail_env = _os.environ.get("FAST_Z_TAIL")
if _fast_ztail_env is not None:
    _Z_TAIL = float(_fast_ztail_env)
    if not 2.0 <= _Z_TAIL <= 15.0:
        raise ValueError("FAST_Z_TAIL must be in [2.0, 15.0], got %r" % _fast_ztail_env)

# Maximum phase increment per (sub-)step, dTheta = e^z * dh <= _PHASE_MAX,
# used by horizon-crossing step control. Zero disables sub-stepping. This is
# the legacy module default; the public `fast` preset uses phase_max=0.25.
# 零值表示旧模块设置下关闭相位子步进；正式 `fast` 预设使用 phase_max=0.25。
_PHASE_MAX = 0.0
_fast_phase_env = _os.environ.get("FAST_PHASE_MAX")
if _fast_phase_env is not None:
    _PHASE_MAX = float(_fast_phase_env)
    if not 0.0 <= _PHASE_MAX <= 10.0:
        raise ValueError("FAST_PHASE_MAX must be in [0, 10], got %r" % _fast_phase_env)

# Legacy module default frequency-grid builder. The public `fast` preset uses
# `goal`; a per-call config or explicit `freq_grid` can select another builder.
# 旧模块全局默认使用 construct 网格；正式 `fast` 预设使用 goal 网格。
_FREQ_GRID = "construct"
# Legacy manual-settings default; the public `fast` preset enables exact kink splitting.
# 旧手动设置默认关闭 kink 拆分；正式 `fast` 预设会启用精确拆分。
_KINK_SPLIT = False

MAX_ITER = 60  # 外层二分迭代上限。
ln10 = math.log(10.0)
# 小幅外层更新时，节点背景变化低于此阈值可复用 exact primitive。
_EXACT_PRIMITIVE_REUSE_TOL = 1.0e-4
# goal 频率网格的正式路径可在更新后背景仍处于局部包络内时复用首轮完整外层求解。
# 该开关保持为内部实现，使验证/旧兼容路径继续保留两次求解语义，正式 fast
# 路径则可以独立进行 A/B 验证。
_OUTER_FULL_REUSE_ENABLED = True
_OUTER_FULL_REUSE_SIGMA_TOL = 1.0e-4
_OUTER_FULL_REUSE_FHOR_TOL = 1.0e-4
_FEEDBACK_SECANT_MIN_SPAN = math.sqrt(np.finfo(np.float64).eps)


def _feedback_allows_background_reuse(cached_dn, current_dn, slope, gw, tol):
    """Estimate the effect of cached background drift on the fixed-point map.

    中文：割线只提供局部敏感性估计。缺少可分辨的割线时沿用原背景包络门控。
    """
    if cached_dn is None:
        return False
    delta = abs(current_dn - cached_dn)
    if delta == 0.0 or slope is None:
        return True
    if not math.isfinite(slope) or abs(slope) >= 1.0:
        return False
    # 收缩假设下，根扰动由映射扰动除以 1-|F'| 控制。
    margin = 1.0 - abs(slope)
    return abs(slope) * delta <= tol * max(abs(gw), 1e-300) * margin


def _integer_setting(name, value):
    if isinstance(value, bool):
        raise ValueError("%s must be an integer, got %r" % (name, value))
    try:
        integer = int(value)
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("%s must be an integer, got %r" % (name, value)) from exc
    if not math.isfinite(numeric) or numeric != integer:
        raise ValueError("%s must be an integer, got %r" % (name, value))
    return integer


def set_threads(n):
    """Set the Numba worker count used by the frequency-parallel kernel.

    `n` must be an integer in [1, numba's detected thread count].

    中文：设置 Numba 并行内核的线程数，范围为 1 到 Numba 检测到的上限；这是兼容用的
    模块级设置，正式高层调用优先使用逐次配置。
    """
    global _THREADS
    n = _integer_setting("thread count", n)
    if not 1 <= n <= _MAX_THREADS:
        raise ValueError("thread count must be an integer in [1, %d], got %d" % (_MAX_THREADS, n))
    with _NUMBA_CONFIG_LOCK:
        _THREADS = n
        set_num_threads(_THREADS)


def max_threads():
    """返回当前 Numba 进程可用的最大线程数。"""
    return _MAX_THREADS


def set_col_step(n):
    """Set the legacy module output-column stride (1..8).

    The legacy module default is 4; the public ``fast`` preset uses 8.
    中文：此 setter 仅改旧模块级设置；正式 ``fast`` 预设使用 ``col_step=8``。
    """
    global _COL_STEP
    n = _integer_setting("column stride", n)
    if not 1 <= n <= 8:
        raise ValueError("column stride must be an integer in [1, 8], got %d" % n)
    with _NUMBA_CONFIG_LOCK:
        _COL_STEP = n


def set_h(h):
    """Set the legacy fixed step / expansion-grid spacing (``1e-4`` to ``0.1``).

    The legacy module default is 0.01; the public ``fast`` preset uses 0.005.
    中文：本 setter 修改旧模块级 ``h``；正式 ``fast`` 预设的步长为 0.005。
    """
    global _FAST_H
    h = float(h)
    if not 1e-4 <= h <= 0.1:
        raise ValueError("step size must be in [1e-4, 0.1], got %r" % h)
    with _NUMBA_CONFIG_LOCK:
        _FAST_H = h


def set_z_tail(z):
    """Set the legacy module analytic-tail threshold ``z_tail`` (2.0 to 15.0).

    中文：修改旧模块级尾部交接阈值；正式 ``fast`` 预设固定使用 ``z_tail=5``，逐次配置可覆盖。
    """
    global _Z_TAIL
    z = float(z)
    if not 2.0 <= z <= 15.0:
        raise ValueError("z_tail must be in [2.0, 15.0], got %r" % z)
    with _NUMBA_CONFIG_LOCK:
        _Z_TAIL = z


def set_phase_max(pm):
    """Set the legacy module maximum phase increment per sub-step.

    Zero disables phase-based sub-stepping. The formal ``fast`` preset uses
    ``phase_max=0.25``.
    中文：修改旧模块设置；零值关闭相位子步进，正式 ``fast`` 预设使用 ``phase_max=0.25``。
    """
    global _PHASE_MAX
    pm = float(pm)
    if not 0.0 <= pm <= 10.0:
        raise ValueError("phase_max must be in [0, 10], got %r" % pm)
    with _NUMBA_CONFIG_LOCK:
        _PHASE_MAX = pm


def set_freq_grid(name):
    """Set the legacy module default frequency-grid builder.

    中文：修改旧模块级网格构造方式；正式 ``fast`` 预设使用 ``goal``，具名配置按次生效。
    """
    global _FREQ_GRID
    if name not in ("construct", "grid_independent", "adaptive", "goal"):
        raise ValueError("freq_grid must be construct/grid_independent/adaptive/goal, got %r" % name)
    with _NUMBA_CONFIG_LOCK:
        _FREQ_GRID = name


def get_settings():
    """Snapshot legacy module settings, including the selected grid builder.

    中文：读取旧版模块级设置快照；具名正式配置应优先通过逐次调用配置对象传入。
    """
    with _NUMBA_CONFIG_LOCK:
        return dict(
            threads=_THREADS,
            col_step=_COL_STEP,
            h=_FAST_H,
            z_tail=_Z_TAIL,
            phase_max=_PHASE_MAX,
            freq_grid=_FREQ_GRID,
            kink_split=_KINK_SPLIT,
        )


# Named presets: `fast` is public; the other modes are retained for validation.
# Their accuracy trade-offs are historical, artifact-bound measurements, not
# guarantees for every current parameter point.
# 档位表仅 `fast` 面向用户；其余档位是带历史证据的验证配置，须按各自产物范围解读。
ACCURACY_MODES = {
    "debug": dict(
        h=0.005, col_step=1, z_tail=10.0, freq_res=2.0, tol=1e-8, threads=8, transition_refine=True, phase_max=0.25
    ),
    "fast": dict(
        h=0.005,
        col_step=8,
        z_tail=5.0,
        freq_res=1.0,
        tol=1e-6,
        threads=16,
        transition_refine=False,
        kink_split=True,
        phase_max=0.25,
        freq_grid="goal",
    ),
    # Backward-compatible alias of 'fast' (identical settings).
    # 这是兼容旧配置的 `fast` 别名，参数完全相同。
    "ultra-fast": dict(
        h=0.005,
        col_step=8,
        z_tail=5.0,
        freq_res=1.0,
        tol=1e-6,
        threads=16,
        transition_refine=False,
        kink_split=True,
        phase_max=0.25,
        freq_grid="goal",
    ),
    "reference": dict(
        h=0.00125, col_step=1, z_tail=10.0, freq_res=2.0, tol=1e-8, threads=8, transition_refine=True, phase_max=0.1
    ),
    "production": dict(
        h=0.01,
        col_step=4,
        z_tail=8.0,
        freq_res=1.0,
        tol=1e-7,
        threads=8,
        transition_refine=True,
        phase_max=0.5,
        freq_grid="adaptive",
    ),
    # Deep-tail variant of production: the frozen-tail (WKB handoff) error at
    # z_tail=8 is ~2.5e-4 relative per mode vs the deep limit, so production
    # already keeps the tail term subdominant in the error budget; this mode
    # pushes it to ~3e-5 for the validation chain.
    # production 配置在 z_tail=8 时的冻结尾部误差约为 2.5e-4；deep 将其降至约 3e-5，
    # 用于验证链，不是额外的用户档位。
    "deep": dict(
        h=0.01,
        col_step=4,
        z_tail=10.0,
        freq_res=1.0,
        tol=1e-7,
        threads=8,
        transition_refine=True,
        phase_max=0.25,
        freq_grid="adaptive",
    ),
}

# 档位说明：对外只提供一个组合后的 fast 档位；production/transition-refine
# 仅保留为向后兼容的验证入口。其余档位（debug/deep/reference）
# 是同一内部求解器的验证或基准变体，可用于认证，但不作为第三、第四个生产档位，
# 也不用于 MCMC 热路径；真正的精度锚点是连续 sigma 的
# ``stiffgwpy_fast.reference`` 流程（engine='reference'）。
USER_FAST_PROFILES = ("fast",)

# Alias -> canonical mode name (accepts the human-facing names used in docs).
# 历史别名在入口处统一规范化，避免下游配置解析分叉。
FAST_PROFILE_ALIASES = {
    "plain_grid": "fast",
    "plain-grid": "fast",
    "plain": "fast",
    "transition_refine": "production",
    "transition-refine": "production",
    "tr": "production",
}

# Role per canonical mode: 'fast' = user-facing fast profile, 'validation' =
# certification/benchmark variant (not a production tier).
# 该角色只用于区分公开档位与内部验证/基准档，不代表额外的生产模式。
MODE_ROLE = {
    "fast": "fast",
    "ultra-fast": "fast",  # alias of 'fast'; `fast` 的兼容别名。
    "production": "validation",
    "debug": "validation",
    "deep": "validation",
    "reference": "validation",
}

# The single user-facing profile. Historical modes remain in ACCURACY_MODES
# for validation compatibility; they are not additional user-facing presets.
# 对外只提供 `fast`；旧档位仅为验证兼容保留，不作为额外的用户档位。
FAST_PROFILES = {
    "fast": dict(ACCURACY_MODES["fast"], profile="goal-kink-hybrid", role="user_fast"),
}


def normalize_accuracy_mode(name):
    """Resolve an accuracy-mode name/alias to a canonical :data:`ACCURACY_MODES` key.

    Accepts ``fast`` as the single formal user profile plus historical aliases
    and validation keys retained for compatibility. ``None`` is returned unchanged.

    中文：把用户档位名或历史别名规范化为内部配置键。只有 `fast` 是正式用户档位；历史验证键
    仍可用于重放相应实验。传入 `None` 时返回 `None`。
    """
    if name is None:
        return None
    name = str(name)
    name = FAST_PROFILE_ALIASES.get(name, name)
    if name not in ACCURACY_MODES:
        raise ValueError(
            "unknown accuracy mode %r; choose from %s "
            "(user-facing fast profiles: %s)" % (name, sorted(ACCURACY_MODES), list(USER_FAST_PROFILES))
        )
    return name


def is_validation_mode(name):
    """Whether ``name`` is a validation/benchmark variant rather than a user profile.

    中文：判断名称是否对应验证/基准档位，而非用户可见的 fast 档位。
    """
    return MODE_ROLE.get(normalize_accuracy_mode(name), "fast") == "validation"


# Calibrated error-budget anchors from dated, fiducial-point studies; see
# docs/accuracy.md and docs/fast_v02_audit_report.md. These terms are not a
# uniform certification over the parameter space. ``model_bias`` represents
# the shared continuous-sigma/fixed-grid term (about 1% for the historical
# h=0.01 configuration); ``ode``/``quadrature`` are engine/grid terms, ``tail``
# is tied to ``z_tail``, and ``spectrum_dex`` describes pointwise log-spectrum
# error. Read the artifact scope before interpreting a budget value.
# 误差预算取自有日期的具名点校准，并非全参数空间保证；历史 h=0.01 的连续/固定网格
# model_bias 约为 1%。具体校准范围和结论见上面的文档链接。
ERROR_BUDGET = {
    # model_bias is the continuous-sigma (reference.py) vs fixed-grid sigma bias
    # at the mode's h, taken from the measured h-convergence curve (default point):
    # h=0.02 -> +3.9%, h=0.01 -> +1.3%, h=0.005 -> +0.55%,
    # h=0.0025 -> +0.46%, h=0.00125 -> +0.22%, h~0 -> +0.10%.
    # model_bias 表示 reference.py 连续 sigma 与固定 sigma 网格解在对应 h 下的相对偏差；
    # 以上数值来自默认参数点的 h 收敛曲线。
    # Compatibility note: ERROR_BUDGET['fast'].model_bias retains the original
    # h=0.02 anchor; the current user-facing fast preset uses h=0.005. This table
    # is a legacy broad budget, not a fresh calibration at the current preset.
    # 兼容说明：`fast` 项仍保留原 h=0.02 的 3.9% 锚点；当前正式 fast 使用 h=0.005。该表是
    # 历史预算，不代表当前预设重新校准后的偏差或认证结果。
    # 频率积分项按默认 PCHIP 积分核重新标定：相对 Oracle C WKB 锚点
    # 实测为 1.07e-5（default）、1.66e-4（lowT）、9.88e-6（highT）、1.15e-5（stiff）；
    # 同网格 reference 残差 2.94e-4 是尾部/传递与积分合并残差，不能全部
    # 归给积分项，故这里取 2.0e-4 作为上限。
    "fast": dict(model_bias=3.9e-2, ode=4.0e-5, quadrature=2.0e-4, tail=3.8e-3, spectrum_dex=0.20),
    "ultra-fast": dict(model_bias=3.9e-2, ode=4.0e-5, quadrature=2.0e-4, tail=3.8e-3, spectrum_dex=0.20),
    "production": dict(model_bias=1.3e-2, ode=1.0e-5, quadrature=1.0e-4, tail=2.0e-5, spectrum_dex=0.07),
    "deep": dict(model_bias=1.3e-2, ode=2.5e-6, quadrature=1.0e-4, tail=2.4e-7, spectrum_dex=0.02),
    "debug": dict(model_bias=5.5e-3, ode=5.0e-6, quadrature=5.0e-5, tail=2.4e-7, spectrum_dex=0.02),
    "reference": dict(model_bias=2.2e-3, ode=2.6e-7, quadrature=1.0e-5, tail=2.4e-7, spectrum_dex=0.002),
}


def apply_accuracy_mode(name):
    """Apply a named accuracy preset to the module settings and return its table.

    ``name`` must be a key of :data:`ACCURACY_MODES`.  The preset's
    threads/col_step/h/z_tail are applied through the usual setters (threads is
    clamped to the numba-detected maximum); the preset's freq_res/tol are
    returned in the table so the caller can forward them to
    :func:`SGWB_iter_fast`.  Module settings are process-global, as documented
    for the setters.

    中文：该兼容接口会调用旧 setter 并修改进程级模块状态；新代码优先使用
    ``resolve_config`` 生成不可变的逐次调用配置。
    """
    name = normalize_accuracy_mode(name)
    cfg = dict(ACCURACY_MODES[name])
    with _NUMBA_CONFIG_LOCK:
        set_col_step(cfg["col_step"])
        set_h(cfg["h"])
        set_z_tail(cfg["z_tail"])
        set_phase_max(cfg.get("phase_max", 0.0))
        set_freq_grid(cfg.get("freq_grid", "construct"))
        set_threads(min(cfg["threads"], _MAX_THREADS))
        global _KINK_SPLIT
        _KINK_SPLIT = bool(cfg.get("kink_split", False))
        return cfg


def get_config():
    """Return an immutable snapshot of the legacy module settings.

    中文：读取旧式模块级配置，并返回不可变快照；不会修改全局设置。
    """
    with _NUMBA_CONFIG_LOCK:
        return FastSolverConfig(
            h=_FAST_H,
            col_step=_COL_STEP,
            z_tail=_Z_TAIL,
            phase_max=_PHASE_MAX,
            freq_grid=_FREQ_GRID,
            threads=_THREADS,
            parallel_chunksize=None,
            kink_split=_KINK_SPLIT,
        )


def resolve_config(name=None, base=None, **overrides):
    """Resolve a named preset and explicit overrides without mutating globals.

    ``name=None`` snapshots the compatibility settings. A named preset is
    resolved from :data:`ACCURACY_MODES`; only keys with non-``None`` values in
    ``overrides`` replace it. Preset thread counts are clamped to the current
    Numba process budget, matching the historical preset behavior.

    中文：按“具名预设 → 非 None 显式覆盖”生成不可变快照，不修改模块全局设置。`name=None`
    仅为兼容而读取旧模块默认值；线程数会限制在当前 Numba 进程预算内。
    """
    unknown = sorted(set(overrides) - _FAST_SOLVER_CONFIG_KEYS)
    if unknown:
        raise TypeError("unknown FastSolverConfig override(s): %s" % ", ".join(unknown))
    explicit = {key: value for key, value in overrides.items() if value is not None}
    if base is not None:
        if not isinstance(base, FastSolverConfig):
            raise TypeError("base must be a FastSolverConfig")
        return replace(base, **explicit)
    elif name is None:
        return replace(get_config(), **explicit)
    else:
        canonical = normalize_accuracy_mode(name)
        preset = ACCURACY_MODES[canonical]
        values = dict(
            h=preset["h"],
            col_step=preset["col_step"],
            z_tail=preset["z_tail"],
            phase_max=preset.get("phase_max", 0.0),
            freq_grid=preset.get("freq_grid", "construct"),
            threads=min(int(preset["threads"]), _MAX_THREADS),
            parallel_chunksize=None,
            kink_split=bool(preset.get("kink_split", False)),
            transition_refine_radius=preset.get("transition_refine_radius", 2.0),
            transition_refine_factor=preset.get("transition_refine_factor", 8),
        )
        values.update(explicit)
        return FastSolverConfig(**values)


def estimate_error(name="production"):
    """Return the stored calibrated budget for a named legacy accuracy mode.

    The returned dict carries the per-stage relative-error anchors used by
    compatibility and validation callers (``DN_gw_error`` / ``spectrum_error`` /
    ``quadrature_error`` / ``integration_error``). The ``ode`` and ``quadrature``
    entries are calibrated terms, not a universal convergence threshold. The
    physically shared ``model_bias`` (continuous-sigma vs fixed-grid bias)
    cannot be detected by fast-vs-fast convergence, so its anchor comes from an
    independent reference benchmark. In particular, the ``fast`` model-bias
    entry retains the original ``h=0.02`` anchor while today's public fast
    preset uses ``h=0.005``. See ``docs/fast_v02_audit_report.md`` and
    ``docs/accuracy.md`` for scoped measurements. These stored values are not a
    fresh run result or a uniform per-parameter guarantee; use
    ``estimate_local_error`` for the last solve's telemetry and read its status.

    中文：返回旧档位/验证流程使用的经验误差预算，不是当前求解的实时误差结果，也不保证覆盖
    全参数空间。查看最近一次求解的遥测请使用 ``estimate_local_error`` 并检查其认证状态。
    """
    name = normalize_accuracy_mode(name)
    if name not in ERROR_BUDGET:
        raise ValueError("unknown accuracy mode %r; choose from %s" % (name, sorted(ERROR_BUDGET)))
    b = ERROR_BUDGET[name]
    integration = max(b["model_bias"], b["ode"], b["quadrature"], b["tail"])
    return dict(
        accuracy_mode=name,
        DN_gw_error=integration,
        spectrum_error=b["spectrum_dex"],
        quadrature_error=b["quadrature"],
        integration_error=integration,
        ODE_error=b["ode"],
        tail_error=b["tail"],
        model_bias_error=b["model_bias"],
    )


# Historical measured anchors for :func:`estimate_local_error` (default point;
# see docs/fast_v02_audit_report.md, docs/oracle_a_same_grid_z10_default.json,
# and the current scope summary in docs/accuracy.md):
# 以下是 `estimate_local_error` 使用的历史具名点校准值；适用范围见上述报告，不代表当前参数点
# 或全参数空间的误差保证：
#   * phase_max Richardson: |dDeltaN(pm 0.5 -> 0.125)| = 7.5e-6 relative,
#     so the frozen-z Magnus phase-truncation error at pm=0.5 is ~8e-6 (pm^2 scaling).
#     phase_max 从 0.5 降至 0.125 时 Richardson 差值为 7.5e-6；据平方缩放，0.5 处截断误差约为 8e-6。
#   * kink-breakpoint (transition_refine) residual envelope: ~1e-4.
#     transition_refine 拆分 kink 后的残差包络约为 1e-4。
#   * plain-grid sigma-kink residual: ~2.4e-3; sigma_exact residual at z8: ~4.2e-3.
#     plain 网格的 sigma-kink 残差约为 2.4e-3；z_tail=8 时 sigma_exact 残差约为 4.2e-3。
#   * frozen-tail aggregate: 2e-5 at z_tail=8, 2.4e-7 at z_tail=10 (z-decay e^-(z-8)).
#     冻结尾部的聚合残差在 z_tail=8/10 时分别为 2e-5/2.4e-7，按 e^-(z-8) 衰减。
#   * uniform grid_independent quadrature bias: 5.6e-4 at freq_res=1 (242 pt),
#     ~0 at freq_res>=2; construct-grid bias ~1.6e-3 (246 pt).
#     grid_independent 网格的求积偏差在 freq_res=1/2 时约为 5.6e-4/接近零；construct 网格约为 1.6e-3。
#   * col_step PCHIP interpolation: <1e-9 on Delta N_eff.
#     col_step 的 PCHIP 插值对 Delta_Neff 的偏差小于 1e-9。
_LOCAL_ODE_PM05 = 8.0e-6  # phase_max=0.5 时 Delta N_eff 的相对误差
_LOCAL_ODE_NO_SUBSTEP = 1.0e-5  # phase_max=0 时采用，按 h=0.01 固定步长校准。
_LOCAL_TRANSITION_REFINED = 1.0e-4
_LOCAL_TRANSITION_PLAIN = 2.4e-3
_LOCAL_TRANSITION_SIGMA_EXACT = 4.2e-3
_LOCAL_TAIL_ANCHOR = 2.0e-5  # z_tail=8 时 Delta N_eff 的相对误差
_LOCAL_TAIL_FLOOR = 2.4e-7  # z_tail=10 时的误差下限
_LOCAL_GRID_UNIFORM_1 = 5.6e-4  # grid_independent、freq_res=1、242 个节点
_LOCAL_GRID_UNIFORM_2 = 2.0e-5  # grid_independent、freq_res>=2 时的收敛值
_LOCAL_GRID_CONSTRUCT = 1.6e-3  # construct 网格、246 个节点
_LOCAL_INTERP = 1.0e-9
_LOCAL_SELF_CONS_FLOOR = 1.0e-5  # 未记录二分区间时采用的误差下限


def estimate_local_error(m):
    """A-posteriori, point-local error budget for the last fast solve on ``m``.

    Returns a dict with one entry per physics error category plus the combined
    ``DN_gw_error`` (relative error on the integrated Delta N_eff) and
    ``Delta_Neff_abs_error`` (absolute).  Each category carries ``value`` and
    ``kind``:

    * ``'local'`` -- computed a-posteriori from this solve's telemetry
      (``handoff_eps``, ``freq_grid_error``, ``phase_max_used``, ``z_tail_used``,
      ``quadrature_error_local``, ``dn_converged_delta``, ``cancellation_ratio``);
    * ``'calibrated'`` -- measured anchors (default-point fast-vs-reference,
      see the dated evidence in ``docs/fast_v02_audit_report.md``) scaled to the
      solve's settings.

    Categories (physics meaning): ``background_model`` (continuous-sigma vs
    fixed-grid / present-day-anchor bias), ``sigma_transition`` (reheating-kink
    grid-phase residual), ``ode_integration`` (frozen-z Magnus phase truncation),
    ``horizon_crossing`` (the z~0 crossing-band share of that truncation),
    ``wkb_handoff`` (adiabaticity defect at the WKB handoff node, per-mode max
    and weighted aggregate), ``interpolation`` (PCHIP fine-grid, col_step),
    ``frequency_grid`` (sampling of the spectral features), ``quadrature``
    (selected frequency-quadrature error; PCHIP is the fast default and Simpson
    remains selectable), ``tail_approximation``
    (frozen analytic tail beyond z_tail), ``floating_point`` (Ogw-Oj cancellation
    plus accumulation rounding), ``self_consistency`` (last-step change in
    ``DN_gw``, expressed relative to its magnitude).
    The combined error is systematic (max of model/transition) plus the RSS of
    the remaining independent terms.

    中文：本函数组合本次求解遥测与具名参考点的校准项。`certification_status` 会区分实测、
    fiducial 校准和未认证默认值；校准值不能解释为当前参数点或整个参数空间的误差保证。
    正式 `kink_split + goal` 路径缺少对应校准时，相关代理分项会列入 `uncertified_terms`。
    `self_consistency` 使用相邻两次 `DN_gw` 差值除以当前幅值；信号很小时该相对值可能很大，
    它表示迭代变化量，不是误差上界。
    """
    dn_gw = np.asarray(getattr(m, "DN_gw", [0.0]))
    dn = abs(float(dn_gw[-1])) if dn_gw.size else 0.0
    eps64 = np.finfo(float).eps
    he = getattr(m, "handoff_eps", None)
    if he is None:
        handoff = np.array([0.0])
    else:
        handoff = np.asarray(he, dtype=float)
        handoff = handoff[handoff >= 0.0]
    eps_max = float(np.max(handoff)) if handoff.size else 0.0
    eps_mean = float(np.mean(handoff)) if handoff.size else 0.0
    z_tail = float(getattr(m, "z_tail_used", 8.0))
    pm = float(getattr(m, "phase_max_used", 0.0))
    fg = getattr(m, "freq_grid_used", "construct")
    tr = bool(getattr(m, "transition_refine_used", False))
    ks = bool(getattr(m, "kink_split_used", False))
    se = bool(getattr(m, "sigma_exact_used", False))
    nf = int(getattr(m, "freq_grid_n", 0))

    # 1. Background/model error (present-day anchor + continuous-sigma bias).
    # 1. 背景/模型误差：包括当前时刻锚定和连续 sigma 偏差。
    if se:
        model = _LOCAL_TRANSITION_SIGMA_EXACT
    elif tr:
        model = _LOCAL_TRANSITION_REFINED
    else:
        model = _LOCAL_TRANSITION_PLAIN
    # 2. Sigma-transition error (reheating-kink grid-phase residual).
    # 2. sigma 转换误差：再加热 kink 的网格相位残差。
    transition = _LOCAL_TRANSITION_REFINED if tr else _LOCAL_TRANSITION_PLAIN
    # 3. ODE integration error: frozen-z Magnus phase truncation (local).
    # 3. ODE 积分误差：冻结 z 的 Magnus 相位截断误差（局部测量）。
    ode = _LOCAL_ODE_PM05 * (pm / 0.5) ** 2 if pm > 0.0 else _LOCAL_ODE_NO_SUBSTEP
    # 4. horizon-crossing error: the crossing band carries the leading
    #    observable (phase-averaged amplitude) effect of the same truncation.
    # 4. 视界穿越误差：穿越频带承载相同截断误差对相位平均振幅的主要可观测影响。
    horizon = ode
    # 5. WKB handoff error: per-mode adiabaticity defect at the handoff node
    #    (local, verifiable per mode).  The aggregate Delta N_eff effect is
    #    reported under tail_approximation (the frozen-tail weight share).
    # 5. WKB 交接误差：逐模式测量交接节点的绝热性偏差；对 Delta_Neff 的聚合影响计入冻结尾部权重。
    wkb_max = eps_max
    wkb_agg = eps_mean
    # 6. Interpolation error: col_step PCHIP fine-grid on Delta N_eff.
    # 6. 插值误差：由 col_step 控制的 PCHIP 细网格插值偏差。
    interp = _LOCAL_INTERP
    # 7. Frequency-grid error: adaptive uses local telemetry; other modes use
    # proxy or calibration values and may be marked uncertified below.
    # 7. 频率网格误差：adaptive 使用本次遥测；其它模式使用代理值或校准值，之后可能标记为未认证。
    if fg == "adaptive":
        freq_grid = max(float(getattr(m, "freq_grid_error", 0.0)), 0.0)
    elif fg == "grid_independent":
        fr = float(getattr(m, "freq_res_used", 1.0) or 1.0)
        freq_grid = _LOCAL_GRID_UNIFORM_2 if fr >= 2.0 else _LOCAL_GRID_UNIFORM_1
    else:
        freq_grid = _LOCAL_GRID_CONSTRUCT
    # 8. Quadrature error: local Richardson estimate on the final grid.
    # 8. 求积误差：在最终网格上用 Richardson 方法局部估算。
    quadrature = max(float(getattr(m, "quadrature_error_local", 0.0)), 0.0)
    # 9. Tail approximation error: calibrated anchor scaled by z_tail.
    # 9. 尾部近似误差：按 z_tail 缩放历史校准锚点。
    tail = max(_LOCAL_TAIL_FLOOR, _LOCAL_TAIL_ANCHOR * math.exp(-(z_tail - 8.0)))
    # 10. Floating-point/cancellation error (local).
    # 10. 浮点舍入/相消误差（局部测量）。
    fp_err = float(getattr(m, "floating_point_error", 0.0))
    if fp_err <= 0.0:
        fp_err = eps64 * math.sqrt(max(nf, 1))
    # 11. self-consistency iteration error: converged successive difference
    #     (local; the outer criterion bounds |DN_gw_new - DN_gw_prev|).
    # 11. 自洽迭代误差：收敛后相邻两次结果的差值；外层容差限制 DN_gw 的更新量。
    dn_delta = float(getattr(m, "dn_converged_delta", 0.0))
    if dn > 0.0 and dn_delta > 0.0:
        self_consistency = max(dn_delta / dn, _LOCAL_SELF_CONS_FLOOR)
    else:
        self_consistency = _LOCAL_SELF_CONS_FLOOR

    # Honest certification tagging: each term is either *measured from this
    # solve's telemetry* ('local-measured') or *anchored to a fiducial-point
    # measurement* ('calibrated-at-fiducial').  A calibrated term is NOT a
    # universal / per-point error estimate; it is an empirical bound measured
    # at the reference point and scaled by the solve's settings.
    # 如实区分本次遥测实测项与基准点校准项；校准值按当前设置缩放，但不构成逐点或全参数空间误差保证。
    frequency_grid_is_local = fg == "adaptive"

    cats = dict(
        background_model=dict(value=model, kind="calibrated", certification="calibrated-at-fiducial"),
        sigma_transition=dict(value=transition, kind="calibrated", certification="calibrated-at-fiducial"),
        ode_integration=dict(value=ode, kind="local", certification="calibrated-at-fiducial"),
        horizon_crossing=dict(value=horizon, kind="local", certification="calibrated-at-fiducial"),
        wkb_handoff=dict(value=wkb_max, aggregate=wkb_agg, kind="local", certification="local-measured"),
        interpolation=dict(value=interp, kind="calibrated", certification="calibrated-at-fiducial"),
        frequency_grid=dict(
            value=freq_grid,
            kind="local" if frequency_grid_is_local else "calibrated",
            certification=(
                "local-measured"
                if frequency_grid_is_local
                else "calibrated-at-fiducial"
            ),
        ),
        quadrature=dict(value=quadrature, kind="local", certification="local-measured"),
        tail_approximation=dict(value=tail, kind="calibrated", certification="calibrated-at-fiducial"),
        floating_point=dict(
            value=fp_err,
            cancellation_ratio=float(getattr(m, "cancellation_ratio", 0.0)),
            kind="local",
            certification="local-measured",
        ),
        self_consistency=dict(value=self_consistency, kind="local", certification="local-measured"),
    )
    uncertified_terms = []
    if ks and not tr:
        uncertified_terms.extend(("background_model", "sigma_transition"))
    if fg == "goal":
        uncertified_terms.append("frequency_grid")
    for name in uncertified_terms:
        cats[name]["certification"] = "uncertified-path-configuration"
    systematic = max(model, transition)
    rss = math.sqrt(
        sum(
            float(cats[k]["value"]) ** 2
            for k in cats
            if k not in ("background_model", "sigma_transition", "wkb_handoff")
        )
    )
    dn_gw_error = systematic + rss
    local_terms = [k for k, c in cats.items() if c["kind"] == "local"]
    calibrated_terms = [k for k, c in cats.items() if c["certification"] == "calibrated-at-fiducial"]
    # Has this solve produced the telemetry needed to certify a per-point
    # budget at all?  Without it the numbers are defaults, not a measurement.
    # 检查本次求解是否提供了评估预算所需的遥测；缺少时这些数值只是默认值，不是测量结果。
    has_telemetry = hasattr(m, "z_tail_used") and hasattr(m, "handoff_eps") and hasattr(m, "freq_grid_used")
    if not has_telemetry:
        certification_status = "uncertified"
    elif uncertified_terms:
        certification_status = "uncertified-path-configuration"
    else:
        # The dominant systematic terms (background_model / sigma_transition)
        # are always fiducial-calibrated, so the budget is point-local only
        # in the random terms (RSS), never fully certified per point.
        # 主导系统项始终来自基准点校准，因此预算只有随机项按当前点计算，不能视为当前点的完整认证。
        certification_status = "certified-fiducial-calibrated"
    return dict(
        categories=cats,
        DN_gw_error=dn_gw_error,
        Delta_Neff_abs_error=dn_gw_error * dn,
        systematic_error=systematic,
        random_rss=rss,
        handoff_eps_max=wkb_max,
        handoff_eps_mean=wkb_agg,
        z_tail_used=z_tail,
        phase_max_used=pm,
        freq_grid_used=fg,
        # Honest certification metadata (see module docstring).
        # 以下字段标明误差分项的校准状态和适用范围。
        certification_status=certification_status,
        local_terms=local_terms,
        calibrated_terms=calibrated_terms,
        uncertified_terms=uncertified_terms,
        explicit_uncertainty="uncertainty is a mix of point-local and "
        "fiducial-calibrated terms; calibrated terms are "
        "NOT universal per-point error estimates",
    )


# ================= module-level tables (once) / 模块级表（仅构建一次） =================
def _build_fd_table():
    """Fermi-Dirac rho/p table, loaded from a cached copy when available.

    A precomputed table is shipped inside the package (``fd_table.npz``); when
    that is missing (e.g. an editable install without data files) we fall back
    to the user cache and finally to recomputation, saving the result to the
    user cache so the next import is cheap.
    中文：优先读取随包 ``fd_table.npz``；缺失时依次尝试用户缓存和重新计算，并将重算表写入缓存供后续导入复用。
    """
    try:
        with package_path("stiffgwpy_fast", "fd_table.npz") as pkg_file:
            with np.load(pkg_file) as data:
                nu, vals = data["nu"], data["vals"]
                if nu.shape == (3001,) and vals.shape == (3001, 2):
                    return nu, vals
    except (OSError, ValueError, KeyError):
        pass
    cache_file = _os.path.join(_os.path.expanduser("~"), ".cache", "stiffgwpy_fast", "fd_table.npz")
    try:
        with np.load(cache_file) as data:
            nu, vals = data["nu"], data["vals"]
            if nu.shape == (3001,) and vals.shape == (3001, 2):
                return nu, vals
    except (OSError, ValueError, KeyError):
        pass
    nu = np.logspace(-1.0, 2.0, 3001)
    vals = np.array([int_FD(u) for u in nu])
    try:
        cache_dir = _os.path.join(_os.path.expanduser("~"), ".cache", "stiffgwpy_fast")
        _os.makedirs(cache_dir, exist_ok=True)
        np.savez(_os.path.join(cache_dir, "fd_table.npz"), nu=nu, vals=vals)
    except OSError:
        pass
    return nu, vals


_FD_NU, _FD_VALS = _build_fd_table()
_FD_RHO = interpolate.CubicSpline(np.log10(_FD_NU), _FD_VALS[:, 0])
_FD_P = interpolate.CubicSpline(np.log10(_FD_NU), _FD_VALS[:, 1])
_FD_X0 = float(np.log10(_FD_NU[0]))
_FD_DX = float(np.log10(_FD_NU[1]) - _FD_X0)
_FD_C_RHO = np.ascontiguousarray(_FD_RHO.c)
_FD_C_P = np.ascontiguousarray(_FD_P.c)
_TH_X = np.ascontiguousarray(gp.spl_rho.x)
_TH_C_RHO = np.ascontiguousarray(gp.spl_rho.c)
_TH_C_RHOP = np.ascontiguousarray(gp.spl_rhop.c)


@njit(cache=True)
def cubic_uniform(x, x0, dx, c):
    nseg = c.shape[1]
    i = int((x - x0) / dx)
    if i < 0:
        i = 0
    if i > nseg - 1:
        i = nseg - 1
    t = x - (x0 + i * dx)
    return ((c[0, i] * t + c[1, i]) * t + c[2, i]) * t + c[3, i]


@njit(cache=True)
def cubic_any(x, breaks, c):
    n = len(breaks)
    lo = 0
    hi = n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if breaks[mid] <= x:
            lo = mid
        else:
            hi = mid
    nseg = c.shape[1]
    if lo < 0:
        lo = 0
    if lo > nseg - 1:
        lo = nseg - 1
    t = x - breaks[lo]
    return ((c[0, lo] * t + c[1, lo]) * t + c[2, lo]) * t + c[3, lo]


# ================= expansion generation in Numba / Numba 膨胀史生成 =================
_LOG_MAX_FLOAT = math.log(np.finfo(np.float64).max)
_LOG_MIN_SUBNORMAL = math.log(float(np.nextafter(0.0, 1.0)))
_SQRT_MAX_FLOAT = math.sqrt(np.finfo(np.float64).max)
_LOG_FLOAT64_ROUNDOFF_MARGIN = -math.log(np.finfo(np.float64).eps)
_H2_SIGMA_RATIO_SCALE_THRESHOLD = 0.25 * np.finfo(np.float64).max


@njit(cache=True, inline="always")
def _scaled_exp_product_numba(coefficient, exponent):
    """Evaluate c*exp(x) in the log domain when exp(x) alone overflows."""
    if coefficient == 0.0:
        return 0.0
    log_value = math.log(abs(coefficient)) + exponent
    if log_value > _LOG_MAX_FLOAT:
        return math.copysign(math.inf, coefficient)
    if log_value < _LOG_MIN_SUBNORMAL:
        return math.copysign(0.0, coefficient)
    return math.copysign(math.exp(log_value), coefficient)


@njit(cache=True, inline="always")
def _exp_from_log_numba(log_value):
    if log_value > _LOG_MAX_FLOAT:
        return math.inf
    if log_value < _LOG_MIN_SUBNORMAL:
        return 0.0
    return math.exp(log_value)


@njit(cache=True, inline="always")
def _log_add_exp_numba(left, right):
    if left == -math.inf:
        return right
    if right == -math.inf:
        return left
    if left >= right:
        return left + math.log1p(math.exp(right - left))
    return right + math.log1p(math.exp(left - right))


@njit(cache=True)
def _stiff_dominated_log_h2(Osh2, log_Osh2, three_delta, delta,
                            sigma_other, Omh2, H2_today_anchor,
                            OLh2_base, coefficient_bound):
    """Return log(H2) when the stiff term dominates float64 by a roundoff margin."""
    if (not math.isfinite(log_Osh2) or not math.isfinite(three_delta)
            or not math.isfinite(delta) or not math.isfinite(Omh2)
            or not math.isfinite(H2_today_anchor) or not math.isfinite(OLh2_base)
            or not math.isfinite(coefficient_bound) or coefficient_bound <= 0.0
            or math.isnan(sigma_other)):
        return False, 0.0
    log_stiff = log_Osh2 + three_delta
    if not math.isfinite(log_stiff) or log_stiff <= _LOG_MAX_FLOAT:
        return False, 0.0
    if not math.isinf(sigma_other):
        log_other = -math.inf
        if sigma_other != 0.0:
            log_other = _log_add_exp_numba(log_other, math.log(abs(sigma_other)))
        if Omh2 != 0.0:
            log_other = _log_add_exp_numba(log_other, math.log(abs(Omh2)))
        if H2_today_anchor != 0.0:
            log_other = _log_add_exp_numba(
                log_other, math.log(abs(H2_today_anchor)) - three_delta
            )
        if OLh2_base != 0.0:
            log_other = _log_add_exp_numba(
                log_other, math.log(abs(OLh2_base)) - three_delta
            )
    else:
        # For delta >= log(float64.max), a conservative sum of every
        # non-stiff coefficient times exp(delta) bounds all other branches.
        log_other = math.log(coefficient_bound) + delta
    if log_stiff - log_other <= _LOG_FLOAT64_ROUNDOFF_MARGIN:
        return False, 0.0
    return True, log_stiff


@njit(cache=True)
def gen_kernel(
    Nv,
    Sv,
    f_hor,
    index_re,
    Omh2,
    Osh2,
    Oerh2,
    Otrh2_base,
    Otreh2_base,
    OLh2_base,
    H2_today_anchor,
    stable_h2_closure,
    log_Osh2,
    nonstiff_coefficient_bound,
    Omega_mnuh2,
    Omega_ph2,
    Omega_nh2,
    nu_today,
    N_fin,
    N_max,
    FD_X0,
    FD_DX,
    FD_C_RHO,
    FD_C_P,
    TH_X,
    TH_C_RHO,
    TH_C_RHOP,
    Delta_f,
    ln10v,
):
    n = len(Nv)
    Nlast = Nv[n - 1]
    for i in range(index_re, n):
        delta_N = Nlast - Nv[i]
        eN = math.exp(delta_N)
        three_delta = 3.0 * delta_N
        decay = math.exp(-three_delta)
        if three_delta <= _LOG_MAX_FLOAT:
            e3N = eN * eN * eN
            inverse_e3 = 1.0 / e3N
            stiff_h2 = Osh2 * e3N
            lambda_term = OLh2_base / e3N
        else:
            inverse_e3 = decay
            stiff_h2 = (
                _exp_from_log_numba(log_Osh2 + three_delta)
                if Osh2 == 0.0 and math.isfinite(log_Osh2)
                else _scaled_exp_product_numba(Osh2, three_delta)
            )
            lambda_term = OLh2_base * decay
        if stable_h2_closure:
            if three_delta <= _LOG_MAX_FLOAT:
                if Osh2 == 0.0 and math.isfinite(log_Osh2):
                    stiff_difference = stiff_h2
                else:
                    stiff_difference = 2.0 * Osh2 * math.sinh(three_delta)
                closed_h2_base = (Omh2 * (-math.expm1(-three_delta))
                                  + stiff_difference + H2_today_anchor * decay)
            else:
                closed_h2_base = (
                    Omh2 * (-math.expm1(-three_delta))
                    + stiff_h2 - Osh2 * decay
                    + H2_today_anchor * decay
                )
        # Keep the large extra-radiation term out of the present-day closure
        # subtraction.  At eN=1 these contributions cancel analytically; adding
        # Oerh2 and OLh2 separately loses the finite H0^2 term when DN_eff is large.
        # 将额外辐射与今天的闭合项合并计算；eN=1 时两者解析抵消，分开相加会在大 DN_eff 时丢失有限的 H0^2。
        if Oerh2 == 0.0:
            extra_radiation_h2 = 0.0
        else:
            extra_radiation_h2 = Oerh2 * (eN - inverse_e3)
        nu = nu_today / eN
        if nu > 100.0:
            if stable_h2_closure:
                H2 = (closed_h2_base + Omega_mnuh2
                      + (Omega_ph2 + 2.0 / 3.0 * Omega_nh2) * eN
                      + extra_radiation_h2)
            else:
                H2 = (
                    Omh2 + Omega_mnuh2
                    + (Omega_ph2 + 2.0 / 3.0 * Omega_nh2) * eN
                    + stiff_h2 + extra_radiation_h2 + lambda_term
                )
            sigma_other = (
                Omh2 + Omega_mnuh2 + 4.0 / 3.0 * (Omega_ph2 + 2.0 / 3.0 * Omega_nh2 + Oerh2) * eN
            )
        elif nu >= 0.1:
            lnnu = math.log10(nu)
            rho_nu = cubic_uniform(lnnu, FD_X0, FD_DX, FD_C_RHO)
            p_nu = cubic_uniform(lnnu, FD_X0, FD_DX, FD_C_P)
            if stable_h2_closure:
                H2 = (closed_h2_base
                      + (Omega_ph2 + (2.0 / 3.0 + rho_nu / 3.0) * Omega_nh2) * eN
                      + extra_radiation_h2)
            else:
                H2 = (
                    Omh2
                    + (Omega_ph2 + (2.0 / 3.0 + rho_nu / 3.0) * Omega_nh2) * eN
                    + stiff_h2 + extra_radiation_h2 + lambda_term
                )
            sigma_other = (
                Omh2
                + 4.0 / 3.0 * (Omega_ph2 + 2.0 / 3.0 * Omega_nh2 + Oerh2) * eN
                + (rho_nu + p_nu) * Omega_nh2 / 3.0 * eN
            )
        elif Nv[i] > Nlast - N_fin:
            if stable_h2_closure:
                H2 = closed_h2_base + Otrh2_base * eN + extra_radiation_h2
            else:
                H2 = Omh2 + Otrh2_base * eN + stiff_h2 + extra_radiation_h2 + lambda_term
            sigma_other = Omh2 + 4.0 / 3.0 * (Otrh2_base + Oerh2) * eN
        elif Nv[i] >= Nlast - N_max:
            Nl = Nlast - Nv[i]
            rho_i = cubic_any(Nl, TH_X, TH_C_RHO)
            rhop_i = cubic_any(Nl, TH_X, TH_C_RHOP)
            if stable_h2_closure:
                H2 = closed_h2_base + Omega_ph2 * rho_i * eN + extra_radiation_h2
            else:
                H2 = Omh2 + Omega_ph2 * rho_i * eN + stiff_h2 + extra_radiation_h2 + lambda_term
            sigma_other = Omh2 + (Omega_ph2 * rhop_i + 4.0 / 3.0 * Oerh2) * eN
        else:
            if stable_h2_closure:
                H2 = closed_h2_base + Otreh2_base * eN + extra_radiation_h2
            else:
                H2 = Omh2 + Otreh2_base * eN + stiff_h2 + extra_radiation_h2 + lambda_term
            sigma_other = Omh2 + 4.0 / 3.0 * (Otreh2_base + Oerh2) * eN
        if not math.isfinite(H2):
            stiff_dominates, log_h2 = _stiff_dominated_log_h2(
                Osh2, log_Osh2, three_delta, delta_N, sigma_other, Omh2,
                H2_today_anchor, OLh2_base, nonstiff_coefficient_bound,
            )
            if stiff_dominates:
                Sv[i] = 2.0
                f_hor[i] = -0.5 * Nv[i] + 0.5 * log_h2
                continue
        # H² 非正时实数膨胀率与 sigma 均无定义；返回节点号，避免除零或对数域异常。
        # Nonpositive H² has no real expansion rate at this node; report it before division/log.
        if H2 <= 0.0:
            return i + 1
        if H2 >= _H2_SIGMA_RATIO_SCALE_THRESHOLD:
            Sv[i] = sigma_other / H2 + 2.0 * (stiff_h2 / H2)
        else:
            if three_delta <= _LOG_MAX_FLOAT:
                stiff_sigma = (2.0 * stiff_h2 if Osh2 == 0.0
                               and math.isfinite(log_Osh2)
                               else 2.0 * Osh2 * e3N)
                sigma_numerator = sigma_other + stiff_sigma
            else:
                sigma_numerator = sigma_other + 2.0 * stiff_h2
            Sv[i] = sigma_numerator / H2
        f_hor[i] = -0.5 * Nv[i] + 0.5 * math.log(H2)
    fv_re = f_hor[index_re]
    Nv_re = Nv[index_re]
    for i in range(index_re):
        Sv[i] = 1.0
        f_hor[i] = fv_re - 0.5 * (Nv[i] - Nv_re)
    f0 = f_hor[n - 1] + Delta_f
    for i in range(n):
        f_hor[i] = (f_hor[i] - f0) / ln10v
    return 0


def gen_fast(m, h=0.01, kink_split=False):
    """Generate the expansion grid, optionally inserting only ``N_re``.

    ``kink_split`` is an internal Phase-A validation switch.  The expansion
    kernel already supports arbitrary node coordinates, so inserting the one
    reheating node here keeps the hot background construction on the same
    Numba path as the plain grid instead of calling the slower Python helper.

    中文：生成背景膨胀网格，并可选地精确插入再加热边界 ``N_re``。
    ``kink_split`` 是 Phase A 验证开关；内核支持非均匀节点，插入转折点后仍使用原有 Numba
    背景路径，无需调用较慢的 Python 网格辅助函数。
    """
    d = m.derived_param
    p = m.cosmo_param
    Omh2 = d["Omega_mh2"]
    Osh2 = d["Omega_sh2"]
    Oerh2 = gp.Omega_ph2 * 7 / 8 * (4 / 11) ** (4 / 3) * p["DN_eff"]
    Otrh2_base = gp.Omega_orh2
    Otreh2_base = gp.Omega_ph2 * gp.rho_th[-1]
    OLh2_base = d["h"] ** 2 - Omh2 - gp.Omega_mnuh2 - gp.Omega_nh2 * 2 / 3 - gp.Omega_ph2 - Osh2
    H2_today_anchor = d["h"] ** 2 - gp.Omega_mnuh2 - gp.Omega_nh2 * 2 / 3 - gp.Omega_ph2
    stable_h2_closure = (
        np.finfo(np.float64).eps * (abs(Omh2) + abs(Osh2))
        > math.sqrt(np.finfo(np.float64).eps) * abs(H2_today_anchor)
    )
    log_Osh2 = float(d.get("log_Omega_sh2", -math.inf))
    thermal_rho_bound = float(np.max(np.abs(gp.rho_th)))
    thermal_rhop_bound = float(np.max(np.abs(gp.rhop_th)))
    nonstiff_coefficient_bound = (
        abs(Omh2) + abs(gp.Omega_mnuh2) + abs(H2_today_anchor)
        + abs(OLh2_base) + abs(Osh2) + abs(Oerh2) + abs(Otrh2_base)
        + abs(Otreh2_base)
        + 4.0 / 3.0 * abs(gp.Omega_ph2)
        * (1.0 + thermal_rho_bound + thermal_rhop_bound)
        + 4.0 / 3.0 * abs(gp.Omega_nh2)
        * (2.0 + thermal_rho_bound + thermal_rhop_bound)
    )
    if math.isfinite(nonstiff_coefficient_bound):
        nonstiff_coefficient_bound = max(1.0, nonstiff_coefficient_bound)
    # Use the *continuous* present-day anchor N_inf (not the grid-quantised
    # floor(N_inf/h)*h) so the fast path is anchored identically to the
    # continuous-sigma reference.  The floor(N_inf/h)*h anchor attenuates the
    # analytic-tail amplitude by exp(N_inf - floor(N_inf/h)*h) ~ 0.996 -> a ~0.4%
    # systematic bias (grid-anchor error, not a numerical-order issue).
    # 使用连续的当前时刻锚点 N_inf，使 fast 与连续 sigma 参考解对齐。向下取整到网格会把解析尾部振幅
    # 缩小到约 0.996，造成约 0.4% 的网格锚定系统偏差；这不是数值阶数误差。
    len_inf = math.floor(d["N_inf"] / h) + 1
    Nv = np.arange(0, len_inf) * h
    n_re_abs = d["N_inf"] - d["N_re"]
    nodes = [d["N_inf"]]
    if kink_split:
        nodes.append(n_re_abs)
    # 等距网格本身已严格递增，只需把尚未落格的额外节点并入一次 O(n) 归并；
    # 原先对全部 nv 个节点做 np.unique(np.sort(...)) 是 O(n log n) 的冗余工作。
    merged = np.concatenate((Nv, np.asarray(nodes, dtype=float)))
    merged.sort(kind="stable")
    keep = np.empty(merged.size, dtype=bool)
    keep[0] = True
    np.not_equal(merged[1:], merged[:-1], out=keep[1:])
    Nv = merged[keep]
    index_re = int(np.argmin(np.abs(Nv - n_re_abs)))
    Sv = np.empty(len(Nv))
    f_hor = np.empty(len(Nv))
    Delta_f = math.log(2 * math.pi / d["H_0"])
    background_status = gen_kernel(
        Nv,
        Sv,
        f_hor,
        index_re,
        Omh2,
        Osh2,
        Oerh2,
        Otrh2_base,
        Otreh2_base,
        OLh2_base,
        H2_today_anchor,
        stable_h2_closure,
        log_Osh2,
        nonstiff_coefficient_bound,
        gp.Omega_mnuh2,
        gp.Omega_ph2,
        gp.Omega_nh2,
        gp.nu_today,
        gp.N_fin,
        gp.N_max,
        _FD_X0,
        _FD_DX,
        _FD_C_RHO,
        _FD_C_P,
        _TH_X,
        _TH_C_RHO,
        _TH_C_RHOP,
        Delta_f,
        ln10,
    )
    m._fast_background_failure = None
    m._fast_background_failure_detail = None
    m._fast_background_failure_index = None
    if background_status != 0:
        m._fast_background_failure = "nonpositive_h2"
        m._fast_background_failure_detail = "H2 <= 0"
        m._fast_background_failure_index = background_status - 1
        return
    m.Nv = Nv
    m.N = Nv - Nv[-1]
    m.sigma = Sv
    m.f_hor = f_hor
    m.f_re = f_hor[index_re]
    return len_inf, index_re


def _retain_outer_background_snapshot(Nv, sigma, f_hor):
    """Retain generation-owned arrays until the next background generation.

    中文：保留本轮背景生成的数组引用，供下一轮生成前检查外层迭代是否可复用背景；此处不复制数组。
    """
    return Nv, sigma, f_hor


def _terminal_phase_stable(m, previous):
    """Allow complete-result reuse only for a negligible terminal phase shift."""
    current = m.Nv
    shift = current[-1] - previous[-1]
    if abs(shift) >= 1.0e-9 or not np.array_equal(current[:-1], previous[:-1]):
        return False
    # Both endpoints must be on the same smooth, present-day H² branch.
    # 两个端点都必须落在现今的同一平滑背景分支。
    d = m.derived_param
    branch_width = min(math.log(gp.nu_today / 100.0), d['N_re'])
    if min(current[-1], previous[-1]) <= d['N_inf'] - branch_width:
        return False

    from .exact_background import _log_H2_vec

    log_h2 = _log_H2_vec(
        np.array([previous[-1], current[-1]]), m, m.cosmo_param['DN_eff']
    )
    if not np.isfinite(log_h2).all():
        return False
    phi_shift = 0.5 * (shift - (log_h2[1] - log_h2[0]))
    return bool(abs(phi_shift) <= math.sqrt(np.finfo(np.float64).eps))


def _correct_kink_background(m):
    """Correct the nearest-grid-node convention for the internal kink split.

    中文：修正内部转折分段与最近网格节点约定之间的差异，并返回精确转折所在区间及其相对位置。
    """
    from .exact_background import H2_vec, _log_H2_vec

    d = m.derived_param
    n_re = float(d["N_inf"] - d["N_re"])
    index = int(np.searchsorted(m.Nv, n_re, side="right") - 1)
    if not 0 <= index < len(m.Nv) - 1:
        return -1, 0.0
    left = float(m.Nv[index])
    right = float(m.Nv[index + 1])
    fraction = (n_re - left) / (right - left)
    if not 0.0 < fraction < 1.0:
        return -1, 0.0
    # gen_kernel starts the post-reheating branch at the nearest node.  For a
    # split interval that node is still on the matter-like side, so restore its
    # pre-transition sigma and anchor the pre-transition f_hor at exact N_re.
    # gen_kernel 从最近网格点开始再加热后分支；若该点仍在物质主导一侧，就恢复转换前的 sigma，
    # 并用精确的 N_re 锚定转换前的 f_hor。
    m.sigma[index] = 1.0
    h2_values = H2_vec(np.array([n_re, m.Nv[-1]]), m, m.cosmo_param["DN_eff"])
    log_h2_values = np.empty(2, dtype=np.float64)
    for i, (node, h2) in enumerate(zip((n_re, float(m.Nv[-1])), h2_values)):
        value = float(h2)
        if math.isfinite(value) and value > 0.0:
            log_h2_values[i] = math.log(value)
        elif value == math.inf:
            log_h2_values[i] = _log_H2_vec(
                np.asarray([node]), m, m.cosmo_param["DN_eff"]
            )[0]
        else:
            log_h2_values[i] = math.nan
            if math.isfinite(value) and value <= 0.0:
                m._fast_background_failure = "nonpositive_h2"
                m._fast_background_failure_detail = "H2 <= 0 at reheating match"
                m._fast_background_failure_index = index
    if getattr(m, "_fast_background_failure", None) is not None:
        return index, fraction
    raw_re = -0.5 * n_re + 0.5 * log_h2_values[0]
    raw_last = -0.5 * float(m.Nv[-1]) + 0.5 * log_h2_values[1]
    f_re = (raw_re - raw_last - math.log(2.0 * math.pi / d["H_0"])) / ln10
    m.f_hor[: index + 1] = f_re - 0.5 * (m.Nv[: index + 1] - n_re) / ln10
    m.f_re = f_re
    return index, fraction


# ================= Numba preparation / Numba 预处理（样条、原函数及频率初值） =================
@njit(cache=True)
def prep_kernel(Nv, Sv, f_hor, freqs, h, ln10v, Phi_grid, Phi_mid, Psi, S2, S2inv, j0s, z0s, fp_minus, relative_scale=False):
    nv = len(Nv)
    nseg = nv - 1
    M = np.empty(nv)
    inv_h2 = 1.0 / (h * h)
    M[1] = (Sv[0] - 2.0 * Sv[1] + Sv[2]) * inv_h2
    M[nv - 2] = (Sv[nv - 3] - 2.0 * Sv[nv - 2] + Sv[nv - 1]) * inv_h2
    m = nv - 4
    aa = np.empty(m)
    bb = np.empty(m)
    cc = np.empty(m)
    dd = np.empty(m)
    for i in range(m):
        k = i + 2
        aa[i] = 1.0
        bb[i] = 4.0
        cc[i] = 1.0
        dd[i] = 6.0 * (Sv[k - 1] - 2.0 * Sv[k] + Sv[k + 1]) * inv_h2
    dd[0] -= M[1]
    dd[m - 1] -= M[nv - 2]
    for i in range(1, m):
        w = aa[i] / bb[i - 1]
        bb[i] -= w * cc[i - 1]
        dd[i] -= w * dd[i - 1]
    M[m + 1] = dd[m - 1] / bb[m - 1]
    for i in range(m - 2, -1, -1):
        M[i + 2] = (dd[i] - cc[i] * M[i + 3]) / bb[i]
    M[0] = 2.0 * M[1] - M[2]
    M[nv - 1] = 2.0 * M[nv - 2] - M[nv - 3]
    F = np.empty(nv)
    F[0] = 0.0
    for i in range(nseg):
        Mi = M[i]
        Mi1 = M[i + 1]
        a = (Mi1 - Mi) / (6.0 * h)
        b = Mi / 2.0
        c = (Sv[i + 1] - Sv[i]) / h - h * (2.0 * Mi + Mi1) / 6.0
        d = Sv[i]
        F[i + 1] = F[i] + (a / 4.0 * h**4 + b / 3.0 * h**3 + c / 2.0 * h**2 + d * h)
    N0 = Nv[0]
    for i in range(nv):
        Phi_grid[i] = 1.5 * F[i] - Nv[i] + N0
        Psi[i] = 3.0 * F[i] - 4.0 * Nv[i]
    all_psi_finite = True
    outside_float_range = False
    for i in range(nv):
        psi = Psi[i]
        if not math.isfinite(psi):
            all_psi_finite = False
        elif (psi > _LOG_MAX_FLOAT or psi < _LOG_MIN_SUBNORMAL
              or -0.5 * psi > _LOG_MAX_FLOAT
              or -0.5 * psi < _LOG_MIN_SUBNORMAL):
            outside_float_range = True
    relative_scale_used = all_psi_finite and (relative_scale or outside_float_range)
    for i in range(nv):
        S2[i] = 1.0 if relative_scale_used else math.exp(Psi[i])
        S2inv[i] = 1.0 if relative_scale_used else math.exp(-0.5 * Psi[i])
    for i in range(nv):
        if i < nseg:
            seg = i
            dx = 0.5 * h
        else:
            seg = nseg - 1
            dx = 1.5 * h
        Mi = M[seg]
        Mi1 = M[seg + 1]
        a = (Mi1 - Mi) / (6.0 * h)
        b = Mi / 2.0
        c = (Sv[seg + 1] - Sv[seg]) / h - h * (2.0 * Mi + Mi1) / 6.0
        d = Sv[seg]
        prim = F[seg] + (a / 4.0 * dx**4 + b / 3.0 * dx**3 + c / 2.0 * dx**2 + d * dx)
        xm = Nv[i] + 0.5 * h
        Phi_mid[i] = 1.5 * prim - xm + N0
    for j in range(nv):
        fp_minus[j] = math.exp(-f_hor[j] * ln10v)
    Nf = len(freqs)
    for mm in range(Nf):
        freq3 = freqs[mm] + 3.0
        lo = 0
        hi = nv
        while lo < hi:
            mid = (lo + hi) // 2
            if f_hor[mid] >= freq3:
                lo = mid + 1
            else:
                hi = mid
        j0 = lo - 1
        if j0 < 0:
            j0 = 0
        if j0 > nv - 1:
            j0 = nv - 1
        j0s[mm] = j0
        z0s[mm] = (freqs[mm] - f_hor[j0]) * ln10v


@njit(cache=True)
def prep_frequency_kernel(f_hor, freqs, ln10v, j0s, z0s, fp_minus):
    """Prepare frequency starts for a non-uniform e-fold grid.

    The spline/primitive preparation in :func:`prep_kernel` assumes a uniform
    spacing.  Phase A inserts only the reheating breakpoint, so it uses this
    small independent preparation path and fills the background primitives
    with ``exact_phi_s2_grid`` instead of applying a uniform-grid spline.

    中文：为非均匀 e-fold 网格准备频率起点。常规预处理假定网格等距；Phase A 只插入再加热转折点，
    因此单独走此准备路径，并用 ``exact_phi_s2_grid`` 生成背景原函数。
    """
    for j in range(len(f_hor)):
        fp_minus[j] = math.exp(-f_hor[j] * ln10v)
    for mm in range(len(freqs)):
        freq3 = freqs[mm] + 3.0
        lo = 0
        hi = len(f_hor)
        while lo < hi:
            mid = (lo + hi) // 2
            if f_hor[mid] >= freq3:
                lo = mid + 1
            else:
                hi = mid
        j0 = lo - 1
        if j0 < 0:
            j0 = 0
        if j0 > len(f_hor) - 1:
            j0 = len(f_hor) - 1
        j0s[mm] = j0
        z0s[mm] = (freqs[mm] - f_hor[j0]) * ln10v


def _fast_frequency_workspace(m, nv, nf):
    workspace = getattr(m, "_fast_frequency_workspace", None)
    if workspace is None or workspace["nv"] != nv or workspace["nf"] != nf:
        workspace = {
            "nv": nv,
            "nf": nf,
            "fp_minus": np.empty(nv, dtype=np.float64),
            "j0s": np.empty(nf, dtype=np.int64),
            "z0s": np.empty(nf, dtype=np.float64),
        }
        m._fast_frequency_workspace = workspace
    return workspace


def prep_frequency_only(m, Nv, freqs):
    """Prepare frequency starts using model-local, overwritten work buffers.

    中文：使用模型实例内会被覆盖复用的工作缓冲区，准备频率求解起点。
    """
    workspace = _fast_frequency_workspace(m, len(Nv), len(freqs))
    prep_frequency_kernel(m.f_hor, freqs, ln10, workspace["j0s"], workspace["z0s"], workspace["fp_minus"])
    return (m.sigma, m.f_hor, workspace["j0s"], workspace["z0s"], workspace["fp_minus"])


@njit(cache=True)
def _thermal_start_coordinates(freqs, f_hor, Nv):
    """Interpolate the frozen initial surface on the descending horizon grid."""
    result = np.empty(freqs.size, dtype=np.float64)
    for mode in range(freqs.size):
        target = freqs[mode] + 12.0 / ln10
        lo, hi = 0, f_hor.size
        while lo < hi:
            mid = (lo + hi) // 2
            if f_hor[mid] > target:
                lo = mid + 1
            else:
                hi = mid
        if lo == 0:
            result[mode] = Nv[0]
        elif lo == f_hor.size:
            result[mode] = Nv[-1]
        else:
            fraction = (target - f_hor[lo]) / (f_hor[lo - 1] - f_hor[lo])
            result[mode] = Nv[lo] + fraction * (Nv[lo - 1] - Nv[lo])
    return result


def prep_fast(m, Nv, freqs, h, variable_grid=False, relative_scale=False):
    Sv = m.sigma
    f_hor = m.f_hor
    nv = len(Nv)
    Phi_grid = np.empty(nv)
    Phi_mid = np.empty(nv)
    Psi = np.empty(nv)
    S2 = np.empty(nv)
    S2inv = np.empty(nv)
    fp_minus = np.empty(nv)
    j0s = np.empty(len(freqs), dtype=np.int64)
    z0s = np.empty(len(freqs))
    if variable_grid:
        prep_frequency_kernel(f_hor, freqs, ln10, j0s, z0s, fp_minus)
        m._fast_relative_background_required = bool(relative_scale)
    else:
        prep_kernel(Nv, Sv, f_hor, freqs, h, ln10, Phi_grid, Phi_mid, Psi, S2, S2inv, j0s, z0s, fp_minus, relative_scale)
        auto_overflow = bool(
            not relative_scale
            and np.isfinite(Psi).all()
            and (
                np.any(Psi > _LOG_MAX_FLOAT)
                or np.any(Psi < _LOG_MIN_SUBNORMAL)
                or np.any(-0.5 * Psi > _LOG_MAX_FLOAT)
                or np.any(-0.5 * Psi < _LOG_MIN_SUBNORMAL)
            )
        )
        m._fast_relative_background_required = bool(relative_scale)
        if auto_overflow:
            from .exact_background import _replace_overflowed_primitive

            replacement = _replace_overflowed_primitive(
                m, Nv, m.cosmo_param["DN_eff"], Nv + 0.5 * h,
                auto_overflow=True, relative_scale=False,
            )
            if replacement is not None:
                phi, phi_mid, s2, s2inv, _, relative_used = replacement
                Phi_grid[:] = phi
                Phi_mid[:] = phi_mid
                S2[:] = s2
                S2inv[:] = s2inv
                m._fast_relative_background_required = bool(relative_used)
    return Sv, f_hor, Phi_grid, Phi_mid, Psi, S2, S2inv, j0s, z0s, fp_minus


def _first_nonfinite_primitive(arrays):
    """Return the first ``(name, index)`` with a non-finite background value.

    中文：按传入顺序返回背景原函数数组中首个非有限值的名称和索引；全有限时返回 ``None``。
    """
    for name, values in arrays:
        values = np.asarray(values, dtype=np.float64)
        if not np.isfinite(values).all():
            bad = np.flatnonzero(~np.isfinite(values))
            return name, int(bad[0])
    return None


def _scale_frequency_rows_by_log(values, log_scale):
    """Scale each frequency row without materializing an underflowed factor."""
    log_max = math.log(np.finfo(np.float64).max)
    log_min = math.log(np.nextafter(0.0, 1.0))
    for i in range(values.shape[0]):
        row = values[i]
        nonzero = row != 0.0
        if not np.any(nonzero):
            continue
        selected = row[nonzero]
        finite = np.isfinite(selected)
        log_abs = np.full(selected.shape, np.nan, dtype=np.float64)
        log_abs[finite] = np.log(np.abs(selected[finite])) + log_scale[i]
        scaled = np.zeros_like(selected)
        overflow = log_abs > log_max
        representable = (log_abs >= log_min) & ~overflow
        with np.errstate(over="ignore", under="ignore", invalid="raise"):
            scaled[representable] = np.copysign(
                np.exp(log_abs[representable]), selected[representable]
            )
        scaled[overflow] = np.copysign(np.inf, selected[overflow])
        scaled[~finite] = selected[~finite]
        row[nonzero] = scaled


# ================= stepping, assembly and kernel / 步进、组装与计算核 =================
def _uniform_step_terminal_width(Nv, h):
    """Return the final interval if all preceding grid steps equal ``h``.

    A transition grid whose kink lands on the base grid can use the scalar
    step path; any genuine interior refinement or tiny physical interval keeps
    the full width array. The tolerance only absorbs multiplication
    roundoff in the uniform ``arange`` nodes.

    中文：若转折网格除最后的当前时刻短区间外均为 ``h``，返回终点实际步长以走标量快路；
    存在真实内部细化或极短物理区间时返回零并保留完整步长数组。容差只吸收均匀网格乘法舍入误差。
    """
    Nv = np.asarray(Nv, dtype=np.float64)
    h = float(h)
    if Nv.ndim != 1 or Nv.size < 2 or not math.isfinite(h) or h <= 0.0:
        return 0.0
    steps = np.diff(Nv)
    tol = 64.0 * np.finfo(np.float64).eps * max(1.0, abs(float(Nv[-1])), abs(h))
    if steps.size > 1 and (
        np.any(steps[:-1] <= tol)
        or np.any(np.abs(steps[:-1] - h) > tol)
    ):
        return 0.0
    if steps[-1] <= 0.0:
        return 0.0
    return float(steps[-1])


@njit(cache=True)
def scaled_step(xh, yh, z_mid, h):
    xn, yn, _ = _scaled_step_with_w(xh, yh, z_mid, h)
    return xn, yn


@njit(cache=True, inline="always")
def _scaled_step_with_w(xh, yh, z_mid, h):
    w = math.exp(z_mid)
    w2 = w * w
    if w2 > 1.0:
        Om = math.sqrt(w2 - 1.0)
        c = math.cos(Om * h)
        si = math.sin(Om * h) / Om
    elif w2 == 1.0:
        c = 1.0
        si = h
    else:
        Om = math.sqrt(1.0 - w2)
        x = Om * h
        c = 1.0 + 0.5 * x * x
        si = h * (1.0 + x * x / 6.0)
    return (c - si) * xh - w * si * yh, w * si * xh + (c + si) * yh, w


@njit(cache=True)
def _pre_reheat_basis(s):
    """Fundamental solutions for q=1/2, using spherical Bessel orders 1 and 2."""
    w = .5*s
    if s < 1.:
        j1, j2 = s/3., s*s/15.
        t1, t2 = j1, j2
        for k in range(1, 10):
            t1 *= -s*s/(2*k*(2*k+3))
            t2 *= -s*s/(2*k*(2*k+5))
            j1 += t1
            j2 += t2
    else:
        j1 = math.sin(s)/(s*s)-math.cos(s)/s
        j2 = (3./s**3-1./s)*math.sin(s)-3.*math.cos(s)/(s*s)
    inv = 1./s
    sn, cs = math.sin(s), math.cos(s)
    y1 = -cs*inv*inv-sn*inv
    y2 = cs*inv-3.*sn*inv*inv-3.*cs*inv*inv*inv
    return w*j2, w*y2, -w*j1, -w*y1


@njit(cache=True)
def _pre_reheat_transfer(x, y, z, h):
    """Advance the exact sigma=1 background with z'=1/2.

    中文：令 s=2 exp(z)，基解为 (s/2)(j₂,-j₁) 和 (s/2)(y₂,-y₁)。
    基矩阵行列式为 −1/4。大相位采用相位增量，避免相减两个大角度。
    """
    if not (-19. <= z <= 220. and 0. <= h <= 200.):
        return math.nan, math.nan
    s0 = 2.*math.exp(z)
    s1 = s0*math.exp(.5*h)
    if s0 < 1.:
        a, b, c, d = _pre_reheat_basis(s0)
        e, f, g, j = _pre_reheat_basis(s1)
        u, v = -4.*(d*x-b*y), -4.*(-c*x+a*y)
        return e*u+f*v, g*u+j*v
    theta = s0*math.expm1(.5*h)
    sn, cs = math.sin(theta), math.cos(theta)
    inv0, inv1 = 1./s0, 1./s1
    a0, b0, c0 = 3.*inv0*inv0-1., -3.*inv0, -inv0
    a1, b1, c1 = 3.*inv1*inv1-1., -3.*inv1, -inv1
    u, v = c0*x-a0*y, x-b0*y
    return ((a1*sn+b1*cs)*u+(b1*sn-a1*cs)*v,
            (c1*sn+cs)*u+(sn-c1*cs)*v)


@njit(cache=True, inline="always")
def _phase_substeps(h_step, z_mid, phase_max):
    """Return the minimum sub-step count for a bounded phase increment.

    中文：计算使单步相位增量不超过 ``phase_max`` 所需的最少子步数；未启用相位限制时返回 1。
    """
    if phase_max <= 0.0 or z_mid <= 0.0:
        return 1
    n_sub = int(math.ceil(h_step * math.exp(z_mid) / phase_max))
    return n_sub if n_sub > 1 else 1


@njit(cache=True, inline="always")
def _phase_segment_base(xh, yh, z_start, z_end, h_step, phase_max):
    """Advance one segment, optionally using a constant-z phase envelope.

    中文：推进一个积分区间；若相位增量超过上限，则按子步中点的 ``z`` 逐步推进。
    未触发细分时直接使用区间中点 ``z`` 做单步更新。
    """
    z_mid = 0.5 * (z_start + z_end)
    n_sub = _phase_substeps(h_step, z_mid, phase_max)
    if n_sub == 1:
        return scaled_step(xh, yh, z_mid, h_step)
    h_sub = h_step / n_sub
    dz_half = z_mid - z_start
    for s in range(n_sub):
        zs = z_start + dz_half * (2.0 * s + 1.0) / n_sub
        xh, yh = scaled_step(xh, yh, zs, h_sub)
    return xh, yh


@njit(cache=True, inline="always")
def _phase_segment_wkb3(
    xh,
    yh,
    z_start,
    z_end,
    h_step,
    phase_max,
    error_tolerance,
    min_substeps,
):
    """Try the local embedded WKB3 map before expensive phase subdivision.

    中文：只有生产相位细分预计达到工作盈亏门槛时才尝试 WKB3；正频率与阶次缺陷
    不满足要求时逐位回退既有传递。
    """
    z_mid = 0.5 * (z_start + z_end)
    n_sub = _phase_substeps(h_step, z_mid, phase_max)
    if n_sub >= min_substeps:
        x_new, y_new, defect, accepted = _wkb_transfer_embedded(
            xh, yh, z_start, z_end, h_step, error_tolerance
        )
        if accepted:
            return x_new, y_new, True, n_sub, defect
    else:
        defect = math.inf
    x_new, y_new = _phase_segment_base(
        xh, yh, z_start, z_end, h_step, phase_max
    )
    return x_new, y_new, False, n_sub, defect


@njit(cache=True, inline="always")
def _phase_segment(xh, yh, z_start, z_end, h_step, phase_max):
    x_new, y_new, _, _, _ = _phase_segment_wkb3(
        xh,
        yh,
        z_start,
        z_end,
        h_step,
        phase_max,
        _WKB3_ERROR_TOLERANCE,
        _WKB3_MIN_SUBSTEPS,
    )
    return x_new, y_new


@njit(cache=True, inline="always")
def _has_panel_curvature_defect(
    Phi_grid, Phi_mid, kink_index, kink_fraction, defect_tol
):
    """Return early when a smooth transfer panel exceeds the z-defect gate.

    中文：无临时数组地扫描端点/中点原函数缺陷；跳过已精确拆分的再加热转折面板。
    """
    for i in range(len(Phi_mid)):
        if i == kink_index and 0.0 < kink_fraction < 1.0:
            continue
        defect = Phi_grid[i + 1] - 2.0 * Phi_mid[i] + Phi_grid[i]
        if abs(defect) > defect_tol:
            return True
    return False


@njit(cache=True, inline="always")
def _phase_segment_quarters(xh, yh, z_start, z_quarter, z_mid,
                            z_three_quarter, z_end, h_step, phase_max):
    """Advance through four panels using exact background z samples.

    中文：用精确背景原函数在四分点得到的 z 边界，将一个区间拆成四个常系数传递子区间。
    """
    h_quarter = 0.25 * h_step
    xh, yh = _phase_segment(
        xh, yh, z_start, z_quarter, h_quarter, phase_max
    )
    xh, yh = _phase_segment(xh, yh, z_quarter, z_mid, h_quarter, phase_max)
    xh, yh = _phase_segment(
        xh, yh, z_mid, z_three_quarter, h_quarter, phase_max
    )
    return _phase_segment(
        xh, yh, z_three_quarter, z_end, h_quarter, phase_max
    )


@njit(cache=True, inline="always")
def _phase_segment_quarters_with_residual(
    xh, yh, z_start, z_quarter, z_mid,
    z_three_quarter, z_end, h_step, phase_max,
):
    """Advance four background panels and integrate their endpoint defect.

    The defect is a cheap local indicator for ``U'=A(z)U``. It reuses the
    already-required four transfers and adds no state propagation.
    """
    h_quarter = 0.25 * h_step
    residual_x = 0.0
    residual_y = 0.0
    residual_valid = True
    boundaries = (z_start, z_quarter, z_mid, z_three_quarter, z_end)
    for q in range(4):
        za = boundaries[q]
        zb = boundaries[q + 1]
        zbar = 0.5 * (za + zb)
        xa, ya = xh, yh
        if _phase_substeps(h_quarter, zbar, phase_max) == 1:
            xh, yh, wbar = _scaled_step_with_w(xh, yh, zbar, h_quarter)
            da = wbar * (za - zbar)
            db = wbar * (zb - zbar)
            residual_x += -0.5 * h_quarter * (da * ya + db * yh)
            residual_y += 0.5 * h_quarter * (da * xa + db * xh)
        else:
            residual_valid = False
            xh, yh = _phase_segment(xh, yh, za, zb, h_quarter, phase_max)
    if not residual_valid:
        residual_x = 0.0
        residual_y = 0.0
    return xh, yh, residual_x, residual_y


@njit(cache=True, inline="always")
def _phase_segment_with_midpoint(
    xh, yh, z_start, z_mid, z_end, h_step, phase_max
):
    """Advance one half-step using its sampled background midpoint."""
    n_sub = _phase_substeps(h_step, z_mid, phase_max)
    if n_sub == 1:
        return scaled_step(xh, yh, z_mid, h_step)
    h_sub = h_step / n_sub
    dz_half = 0.5 * (z_end - z_start)
    for s in range(n_sub):
        z_sub_mid = z_start + dz_half * (2.0 * s + 1.0) / n_sub
        xh, yh = scaled_step(xh, yh, z_sub_mid, h_sub)
    return xh, yh


@njit(cache=True, inline="always")
def _present_phase_transfer(x, y, angle, width, drift_slope):
    """Rotate by the integrated phase and apply the integrated diagonal drift.

    In normalized phase time the drift is approximated by
    width + drift_slope * (1-2t), with integral exactly width. Integrate
    its two rotating components analytically, then exponentiate their
    symmetric traceless matrix.

    中文：先在相位坐标中解析积分对角项，再恢复端点旋转。对角项的积分为原面板宽度。
    """
    cosine, sine = math.cos(angle), math.sin(angle)
    if angle <= 0.001:
        square = angle * angle
        sinc = 1.0 + square * (-1.0 / 6.0 + square / 120.0)
        sinc_derivative = angle * (-1.0 / 3.0 + square / 30.0)
    else:
        sinc = sine / angle
        sinc_derivative = (cosine - sinc) / angle
    real = cosine * width * sinc - sine * drift_slope * sinc_derivative
    imag = sine * width * sinc + cosine * drift_slope * sinc_derivative
    norm_squared = real * real + imag * imag
    cosh = 1.0 + norm_squared * (0.5 + norm_squared / 24.0)
    sinhc = 1.0 + norm_squared * (1.0 / 6.0 + norm_squared / 120.0)
    a = (cosh - sinhc * real) * x + sinhc * imag * y
    b = sinhc * imag * x + (cosh + sinhc * real) * y
    return cosine * a - sine * b, sine * a + cosine * b


@njit(cache=True, inline="always")
def _tail_match_gamma(sigma):
    """Return the physical high-frequency amplitude-match coefficient.

    In the sub-horizon limit the tensor amplitude obeys ``T ~ a^-1`` for any
    slowly varying background.  With ``y = exp(z) T`` and ``x = T'``, the
    constant-amplitude quadrature is therefore ``x + y/exp(z)``.  Its leading
    coefficient is one; the older ``(3 - 1.5*sigma)/2`` coefficient belongs to
    the damping-removed variable and leaves an O(exp(-z)) matching error.
    ``sigma`` remains an argument to keep the physical dependency explicit at
    the call site and to make the invariant easy to test.
    中文：深次视界时 ``T ~ a^-1``；令 ``y=e^z T``、``x=T'`` 后，常振幅组合为
    ``x + y/e^z``，其匹配系数为 1。旧的 ``(3-1.5*sigma)/2`` 系数适用于去阻尼变量，会留下
    ``O(e^-z)`` 匹配误差。保留 ``sigma`` 参数是为了显式记录物理依赖并测试该不变量。
    """
    _ = sigma
    return 1.0


@njit(cache=True, inline="always")
def _phase_resolved_wkb_tail_state(xh, yh, z_h, z_end, delta_n, delta_phase):
    """Propagate one leading WKB mode while retaining its endpoint phase.

    ``x=h_N`` and ``y=exp(z) h`` at the handoff determine the two real
    oscillatory quadratures for ``h ~= A exp(-N) cos(theta)``.  The analytic
    phase average used by :func:`assemble_tail` discards these quadratures;
    this helper advances them by a supplied WKB phase increment instead.

    This is a research primitive.  It assumes a smooth, adiabatic tail and
    does not itself estimate the phase-integral or WKB remainder.
    """
    omega_h = math.exp(z_h)
    omega_end = math.exp(z_end)
    h_h = yh / omega_h
    amplitude = math.hypot(h_h, (xh + h_h) / omega_h)
    if amplitude == 0.0:
        return 0.0, 0.0

    cos_h = h_h / amplitude
    sin_h = -(xh + h_h) / (omega_h * amplitude)
    cos_delta = math.cos(delta_phase)
    sin_delta = math.sin(delta_phase)
    cos_end = cos_h * cos_delta - sin_h * sin_delta
    sin_end = sin_h * cos_delta + cos_h * sin_delta
    amplitude_end = amplitude * math.exp(-delta_n)
    h_end = amplitude_end * cos_end
    x_end = amplitude_end * (-cos_end - omega_end * sin_end)
    y_end = omega_end * h_end
    return x_end, y_end


@njit(cache=True, inline="always")
def _requires_phase_resolved_tail(z_today):
    """Use phase-resolved output when the leading endpoint ripple exceeds 1e-3 dex."""
    if z_today > 350.0:
        return False
    if z_today < -350.0:
        return True
    inv_omega = math.exp(-z_today)
    relative_ripple_bound = inv_omega + inv_omega * inv_omega
    return math.log1p(relative_ripple_bound) / math.log(10.0) > 1.0e-3


@njit(cache=True, inline="always")
def _phase_resolved_tail_weight(z_today):
    """Taper the phase correction so the remaining leading ripple is <= 5e-4 dex."""
    if z_today > 350.0:
        return 0.0
    if z_today < -350.0:
        return 1.0
    inv_omega = math.exp(-z_today)
    ripple_bound_dex = math.log1p(inv_omega + inv_omega * inv_omega) / math.log(10.0)
    if ripple_bound_dex <= 5.0e-4:
        return 0.0
    return 1.0 - 5.0e-4 / ripple_bound_dex


def _phase_resolved_tail_weights(z_today, z_tail, enabled):
    """Build ripple weights for the underflow path: 为下溢路径构造相位纹波权重。"""
    values = np.asarray(z_today, dtype=np.float64)
    weights = np.zeros_like(values)
    if not enabled:
        return weights
    inv_omega = np.exp(np.minimum(-values, 350.0))
    ripple_bound = np.log1p(inv_omega + inv_omega * inv_omega) / ln10
    active = (values > float(z_tail)) & (ripple_bound > 5.0e-4)
    weights[active] = 1.0 - 5.0e-4 / ripple_bound[active]
    return weights


def _z_today_threshold_for_ripple_dex(ripple_dex):
    """Solve the leading endpoint-ripple bound for a target dex tolerance.

    English description: Return the minimum today's z that bounds the leading
    oscillatory endpoint ripple. 中文说明：求使今天端点主导相位纹波不超过
    指定 dex 容差所需的最小 ``z_today``。
    """
    ripple_dex = float(ripple_dex)
    if not math.isfinite(ripple_dex) or ripple_dex <= 0.0:
        raise ValueError("ripple_dex must be positive and finite")
    excess = math.expm1(ripple_dex * ln10)
    inverse_omega = 2.0 * excess / (1.0 + math.sqrt(1.0 + 4.0 * excess))
    return -math.log(inverse_omega)


_DEFAULT_WKB_RIPPLE_DEX = 1.0e-3
_DEFAULT_ADAPTIVE_HANDOFF_BELOW = _z_today_threshold_for_ripple_dex(
    _DEFAULT_WKB_RIPPLE_DEX
)
_WKB_ADIABATICITY_LIMIT = 2.0e-2


def _adaptive_wkb_tail_thresholds(
    z_today, z_tail, defer_below, defer_to, phase_weight=None
):
    """Build per-mode thresholds for modes whose endpoint ripple exceeds tolerance.

    English description: Defer shallow modes even if their z crossed the scalar
    threshold earlier in a nonmonotone background. 中文说明：即使非单调背景中
    的模态曾越过标量阈值，只要今天端点纹波超限，仍延迟其交接。
    """
    if not math.isfinite(float(defer_below)) or not math.isfinite(float(defer_to)):
        raise ValueError("adaptive handoff thresholds must be finite")
    if float(defer_to) <= float(z_tail):
        raise ValueError("deferred handoff threshold must exceed z_tail")
    values = np.asarray(z_today, dtype=np.float64)
    thresholds = np.full(values.shape, float(z_tail), dtype=np.float64)
    delayed = values < float(defer_below)
    if phase_weight is not None:
        weights = np.asarray(phase_weight, dtype=np.float64)
        if weights.shape != values.shape:
            raise ValueError("phase_weight and z_today must have matching shapes")
        delayed &= weights <= 0.0
    thresholds[delayed] = float(defer_to)
    return thresholds


def _defer_nonadiabatic_wkb_tail(
    z_grid, sigma, *, z_tail, epsilon_limit=_WKB_ADIABATICITY_LIMIT,
    phase_active=False,
):
    """Defer WKB handoff past a future rise in the local adiabaticity.

    The WKB small parameter for ``omega=exp(z)`` is
    ``|omega'|/omega**2 = |z'| exp(-z) = |1.5*sigma - 1| exp(-z)``.
    If a mode first crosses its proposed handoff while a later background
    interval exceeds ``epsilon_limit``, the tail would cross a region where
    the WKB approximation becomes less adiabatic. Move the scalar handoff
    threshold above every ``z`` value in that unsafe segment. A later crossing
    remains possible after the adiabaticity returns below the limit.

    This is a local dispatch screen, not a rigorous bound on the full WKB
    remainder. Phase-resolved modes retain their established matching path.
    """
    if phase_active:
        return float(z_tail)
    if not math.isfinite(float(epsilon_limit)) or epsilon_limit <= 0.0:
        raise ValueError("epsilon_limit must be positive and finite")
    z_values = np.asarray(z_grid, dtype=np.float64)
    sigma_values = np.asarray(sigma, dtype=np.float64)
    if z_values.ndim != 1 or sigma_values.shape != z_values.shape:
        raise ValueError("z_grid and sigma must be matching one-dimensional arrays")
    if not np.isfinite(z_values).all() or not np.isfinite(sigma_values).all():
        raise ValueError("z_grid and sigma must be finite")
    crossing = np.flatnonzero(z_values >= float(z_tail))
    if crossing.size == 0:
        return float(z_tail)
    first_crossing = int(crossing[0])
    # The kernel hands off from the state at the node immediately before its
    # first z >= z_tail node. Include that predecessor in the adiabaticity
    # screen as well as future nodes.
    start = max(0, first_crossing - 1)
    derivative = np.abs(1.5 * sigma_values[start:] - 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_epsilon = np.log(derivative) - z_values[start:]
    unsafe = np.flatnonzero(log_epsilon > math.log(float(epsilon_limit)))
    if unsafe.size == 0:
        return float(z_tail)
    last_unsafe = start + int(unsafe[-1])
    safe_state = min(last_unsafe + 1, z_values.size - 1)
    defer_z_max = float(np.max(z_values[start:safe_state + 1]))
    return float(np.nextafter(max(float(z_tail), defer_z_max), math.inf))


@njit(cache=True)
def _defer_nonadiabatic_wkb_tails_kernel(
    candidate_tails, z0s, j0s, Phi_grid, sigma, phase_weight,
    has_phase_weight, epsilon_limit, summary_valid=False,
    summary_monotone_phi=True, summary_max_dphi=0.0,
    summary_max_derivative=0.0,
):
    """Fused per-mode WKB screen; avoid allocating/scanning NumPy arrays per mode."""
    n_modes = candidate_tails.size
    n_nodes = Phi_grid.size
    log_limit = math.log(epsilon_limit)
    monotone_phi = summary_monotone_phi
    max_dphi = summary_max_dphi
    max_derivative = summary_max_derivative
    if not summary_valid:
        monotone_phi = True
        max_dphi = 0.0
        max_derivative = 0.0
        for i in range(1, n_nodes):
            delta_phi = Phi_grid[i] - Phi_grid[i - 1]
            if delta_phi < 0.0:
                monotone_phi = False
            if delta_phi > max_dphi:
                max_dphi = delta_phi
            derivative = abs(1.5 * sigma[i] - 1.0)
            if derivative > max_derivative:
                max_derivative = derivative
        derivative = abs(1.5 * sigma[0] - 1.0)
        if derivative > max_derivative:
            max_derivative = derivative
    min_tail = candidate_tails[0]
    for mode in range(1, n_modes):
        if candidate_tails[mode] < min_tail:
            min_tail = candidate_tails[mode]
    if monotone_phi and max_derivative > 0.0:
        if math.log(max_derivative) - (min_tail - max_dphi) <= log_limit:
            return 0, 0
    elif max_derivative == 0.0:
        return 0, 0

    suffix_unsafe = np.empty(n_nodes, dtype=np.float64)
    suffix_unsafe[n_nodes - 1] = -math.inf
    derivative = abs(1.5 * sigma[n_nodes - 1] - 1.0)
    if derivative > 0.0:
        suffix_unsafe[n_nodes - 1] = math.log(derivative) - Phi_grid[n_nodes - 1]
    for i in range(n_nodes - 2, -1, -1):
        value = -math.inf
        derivative = abs(1.5 * sigma[i] - 1.0)
        if derivative > 0.0:
            value = math.log(derivative) - Phi_grid[i]
        suffix_unsafe[i] = max(value, suffix_unsafe[i + 1])
    deferred = 0
    unresolved = 0
    for mode in range(n_modes):
        if has_phase_weight and phase_weight[mode] > 0.0:
            continue
        j0 = int(j0s[mode])
        phi0 = Phi_grid[j0]
        first_crossing = -1
        if monotone_phi:
            target_phi = phi0 + candidate_tails[mode] - z0s[mode]
            low = j0
            high = n_nodes
            while low < high:
                middle = (low + high) // 2
                if Phi_grid[middle] >= target_phi:
                    high = middle
                else:
                    low = middle + 1
            if low < n_nodes:
                first_crossing = low
        else:
            for i in range(j0, n_nodes):
                z = z0s[mode] + Phi_grid[i] - phi0
                if z >= candidate_tails[mode]:
                    first_crossing = i
                    break
        if first_crossing < 0:
            continue
        start = max(j0, first_crossing - 1)
        threshold = log_limit + z0s[mode] - phi0
        last_unsafe = -1
        if suffix_unsafe[start] > threshold:
            if monotone_phi:
                # suffix_unsafe is nonincreasing; find the first suffix whose
                # maximum no longer exceeds the mode-specific threshold.
                low = start
                high = n_nodes
                while low < high:
                    middle = (low + high) // 2
                    if suffix_unsafe[middle] <= threshold:
                        high = middle
                    else:
                        low = middle + 1
                last_unsafe = low - 1
            else:
                for i in range(start, n_nodes):
                    derivative = abs(1.5 * sigma[i] - 1.0)
                    z = z0s[mode] + Phi_grid[i] - phi0
                    if derivative > 0.0 and math.log(derivative) - z > log_limit:
                        last_unsafe = i
        if last_unsafe < 0:
            continue
        if last_unsafe == n_nodes - 1:
            unresolved += 1
        safe_state = min(last_unsafe + 1, n_nodes - 1)
        if monotone_phi:
            max_z = z0s[mode] + Phi_grid[safe_state] - phi0
        else:
            max_z = -math.inf
            for i in range(start, safe_state + 1):
                z = z0s[mode] + Phi_grid[i] - phi0
                if z > max_z:
                    max_z = z
        tail = max(candidate_tails[mode], max_z)
        candidate_tails[mode] = np.nextafter(tail, math.inf)
        deferred += 1
    return deferred, unresolved


@njit(cache=True)
def _phase_integral_suffix(Nv, Phi_grid):
    """Return normalized suffix integrals of exp(Phi_grid) over N intervals."""
    suffix = np.zeros(Phi_grid.size, dtype=np.float64)
    phi_end = Phi_grid[-1]
    for i in range(Phi_grid.size - 2, -1, -1):
        delta_phi = Phi_grid[i + 1] - Phi_grid[i]
        if abs(delta_phi) < 1.0e-8:
            ratio = 1.0 + 0.5 * delta_phi + delta_phi * delta_phi / 6.0
        else:
            ratio = math.expm1(delta_phi) / delta_phi
        segment = (
            math.exp(Phi_grid[i] - phi_end)
            * (Nv[i + 1] - Nv[i])
            * ratio
        )
        suffix[i] = suffix[i + 1] + segment
    return suffix


@njit(cache=True, inline="always")
def _phase_tail_effective_weight(leading_weight, phase_after_tail):
    """Taper the phase correction by the fraction of one cycle after tail entry."""
    if leading_weight <= 0.0 or phase_after_tail <= 0.0:
        return 0.0
    cycle_fraction = phase_after_tail / (2.0 * math.pi)
    if cycle_fraction >= 1.0:
        cycle_fraction = 1.0
    return leading_weight * cycle_fraction


@njit(cache=True)
def _phase_after_tail_entry(
    Nv, Phi_grid, j0, z0, z_tail, kend, phase_start, phase_suffix
):
    """Integrate exp(z) only after the exact z=z_tail crossing."""
    if kend < 0 or kend >= len(Nv) - 1:
        return 0.0
    z_end = z0 + Phi_grid[-1] - Phi_grid[j0]
    if z_end <= z_tail:
        return 0.0
    for i in range(kend, len(Nv) - 1):
        z_left = z0 + Phi_grid[i] - Phi_grid[j0]
        z_right = z0 + Phi_grid[i + 1] - Phi_grid[j0]
        if z_right < z_tail:
            continue
        delta_phi = Phi_grid[i + 1] - Phi_grid[i]
        if delta_phi <= 0.0:
            return 0.0
        fraction = (z_tail - z_left) / delta_phi
        if fraction < 0.0:
            fraction = 0.0
        elif fraction > 1.0:
            fraction = 1.0
        remaining = 1.0 - fraction
        partial = 0.0
        if remaining > 0.0:
            partial_dphi = delta_phi * remaining
            if abs(partial_dphi) < 1.0e-8:
                ratio = 1.0 + 0.5 * partial_dphi + partial_dphi * partial_dphi / 6.0
            else:
                ratio = math.expm1(partial_dphi) / partial_dphi
            partial = (
                math.exp(z_tail)
                * (Nv[i + 1] - Nv[i])
                * remaining
                * ratio
            )
        suffix_index = i + 1 - phase_start
        if suffix_index < 0 or suffix_index >= phase_suffix.size:
            return 0.0
        return partial + math.exp(z_end) * phase_suffix[suffix_index]
    return 0.0


@njit(cache=True, inline="always")
def _blend_phase_tail_moments(
    avg_g, avg_oj, avg_op, phase_g, phase_oj, phase_op, weight
):
    """Mix all terminal quadratic moments with the same phase weight."""
    remaining = 1.0 - weight
    return (
        remaining * avg_g + weight * phase_g,
        remaining * avg_oj + weight * phase_oj,
        remaining * avg_op + weight * phase_op,
    )


def _terminal_base_signal(Ogw, Oj, Opgw, handoff_eps):
    """Recover terminal G without subtracting the analytic-tail cancellation."""
    analytic_tail = np.asarray(handoff_eps) >= 0.0
    return np.where(analytic_tail, 3.0 * np.asarray(Opgw), np.asarray(Ogw) - np.asarray(Oj))


@njit(cache=True)
def assemble_main(Ogw, Oj, Opgw, m, slot, s2, xh, yh, zz, Pt):
    ss = math.sqrt(s2)
    P = s2 * (xh * xh + yh * yh)
    Th = ss * yh * math.exp(-zz)
    oj = ss * xh * Th / 3.0 * Pt
    Oj[m, slot] = oj
    Ogw[m, slot] = P / 24.0 * Pt + oj
    Opgw[m, slot] = s2 * (-5.0 * xh * xh + 7.0 * yh * yh) / 72.0 * Pt


@njit(cache=True, inline="always")
def _signed_exp_from_log(log_abs_value, sign):
    if math.isnan(log_abs_value) or math.isnan(sign):
        return math.nan
    if sign == 0.0 or log_abs_value == -math.inf:
        return 0.0
    if log_abs_value > _LOG_MAX_FLOAT:
        return math.copysign(math.inf, sign)
    if log_abs_value < _LOG_MIN_SUBNORMAL:
        return math.copysign(0.0, sign)
    return math.copysign(math.exp(log_abs_value), sign)


def _scale_array_by_log_exponent(
    values, log_scale, log_prefactor, numerator=1.0, denominator=1.0
):
    """Apply an exponential scale, vectorizing representable products."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    log_scale = np.asarray(log_scale, dtype=np.float64).reshape(-1)
    result = np.empty(values.size, dtype=np.float64)
    invalid = np.isnan(values) | np.isnan(log_scale) | math.isnan(log_prefactor)
    zero = (~invalid) & (values == 0.0)
    result[invalid] = math.nan
    result[zero] = values[zero]
    direct_done = invalid | zero

    if numerator != 1.0 or denominator != 1.0:
        direct_indices = np.flatnonzero(
            (~direct_done)
            & (log_scale >= _LOG_MIN_SUBNORMAL)
            & (log_scale < _LOG_MAX_FLOAT)
        )
        if direct_indices.size:
            with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
                direct = (
                    numerator
                    * (values[direct_indices] * np.exp(log_scale[direct_indices]))
                    / denominator
                )
            direct_ok = np.isfinite(direct) & (direct != 0.0)
            result[direct_indices[direct_ok]] = direct[direct_ok]
            direct_done[direct_indices[direct_ok]] = True

    log_indices = np.flatnonzero(~direct_done)
    if log_indices.size:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            log_abs = np.log(np.abs(values[log_indices])) + log_scale[log_indices] + log_prefactor
            magnitude = np.exp(log_abs)
        result[log_indices] = np.copysign(magnitude, values[log_indices])
    return result


@njit(cache=True)
def assemble_main_log_scaled(
    Ogw, Oj, Opgw, m, slot, terminal_slot, s2, xh, yh, zz,
    state_log_scale, log_power, log_base_signal_out,
):
    """Assemble quadratic moments without restoring an unrepresentable state."""
    if s2 <= 0.0:
        Ogw[m, slot] = 0.0
        Oj[m, slot] = 0.0
        Opgw[m, slot] = 0.0
        if slot == terminal_slot:
            log_base_signal_out[m] = -math.inf
        return
    log_common = math.log(s2) + 2.0 * state_log_scale + log_power
    base = (xh * xh + yh * yh) / 24.0
    if slot == terminal_slot:
        log_base_signal_out[m] = (
            -math.inf if base == 0.0 else log_common + math.log(base)
        )
    g = _signed_exp_from_log(
        -math.inf if base == 0.0 else log_common + math.log(base), 1.0
    )
    if xh == 0.0 or yh == 0.0:
        oj = 0.0
    else:
        log_oj = (
            log_common + math.log(abs(xh)) + math.log(abs(yh))
            - zz - math.log(3.0)
        )
        oj_sign = 1.0 if ((xh > 0.0) == (yh > 0.0)) else -1.0
        oj = _signed_exp_from_log(log_oj, oj_sign)
    op_coefficient = (-5.0 * xh * xh + 7.0 * yh * yh) / 72.0
    if op_coefficient == 0.0:
        op = 0.0
    else:
        op = _signed_exp_from_log(
            log_common + math.log(abs(op_coefficient)), op_coefficient
        )
    Oj[m, slot] = oj
    Ogw[m, slot] = g + oj
    Opgw[m, slot] = op


@njit(cache=True)
def _apply_phase_resolved_terminal(
    Ogw, Oj, Opgw, phase_weight, tail_state, S2, Nv, Phi_grid,
    z_tail, j0s, z0s, log10_base_today, phase_start, phase_suffix,
):
    """Blend the tail-average and endpoint quadratic moments consistently."""
    for mode in range(len(j0s)):
        leading_weight = phase_weight[mode]
        kend = int(tail_state[mode, 3])
        if leading_weight <= 0.0 or kend < 0 or kend >= len(Nv) - 1:
            continue
        z_end = z0s[mode] + Phi_grid[-1] - Phi_grid[j0s[mode]]
        phase_after_tail = _phase_after_tail_entry(
            Nv, Phi_grid, j0s[mode], z0s[mode], z_tail,
            kend, phase_start, phase_suffix,
        )
        weight = _phase_tail_effective_weight(leading_weight, phase_after_tail)
        if weight <= 0.0:
            continue
        phase = math.exp(z_end) * phase_suffix[kend - phase_start]
        scale = math.sqrt(S2[kend])
        x_end, y_end = _phase_resolved_wkb_tail_state(
            scale * tail_state[mode, 0],
            scale * tail_state[mode, 1],
            tail_state[mode, 2],
            z_end,
            Nv[-1] - Nv[kend],
            phase,
        )
        phase_g = (x_end * x_end + y_end * y_end) / 24.0
        phase_oj = x_end * y_end * math.exp(-z_end) / 3.0
        phase_op = (-5.0 * x_end * x_end + 7.0 * y_end * y_end) / 72.0
        avg_base = 3.0 * Opgw[mode, -1]
        if avg_base <= 0.0 or phase_g <= 0.0:
            continue
        avg_oj = Oj[mode, -1]
        avg_op = Opgw[mode, -1]
        blend_g, blend_oj, blend_op = _blend_phase_tail_moments(
            avg_base, avg_oj, avg_op, phase_g, phase_oj, phase_op, weight
        )
        Oj[mode, -1] = blend_oj
        Opgw[mode, -1] = blend_op
        Ogw[mode, -1] = blend_oj + blend_g
        log10_base_today[mode] = math.log10(blend_g)


@njit(cache=True)
def assemble_tail(Ogw, Oj, Opgw, m, slot, kk2, coeff, eNz, fp_i, Pt, ev_minus, fp_minus):
    Th = coeff * eNz * ev_minus[kk2]
    xf = Th * fp_i * fp_minus[kk2]
    oj = -_square_times_power_numba(Th, Pt, 3.0)
    Op = _square_times_power_numba(xf, Pt, 36.0)
    Oj[m, slot] = oj
    Opgw[m, slot] = Op
    Ogw[m, slot] = 3.0 * Op + oj


@njit(cache=True, inline="always")
def _square_times_power_numba(value, power, divisor):
    """Evaluate value²*power/divisor without overflowing the unscaled square."""
    if abs(value) <= _SQRT_MAX_FLOAT:
        return value * value / divisor * power
    if math.isnan(value) or math.isnan(power) or math.isnan(divisor):
        return math.nan
    if power == 0.0:
        return 0.0
    if not math.isfinite(value):
        return math.inf
    log_moment = 2.0 * math.log(abs(value)) + math.log(power) - math.log(divisor)
    if log_moment > _LOG_MAX_FLOAT:
        return math.inf
    if log_moment < _LOG_MIN_SUBNORMAL:
        return 0.0
    return math.exp(log_moment)


@njit(cache=True, inline="always")
def _log_square_times_power_numba(log_abs_value, power, divisor):
    """Evaluate exp(2*log_abs_value)*power/divisor in float64 range."""
    if math.isnan(log_abs_value) or math.isnan(power) or math.isnan(divisor):
        return math.nan
    if power == 0.0 or log_abs_value == -math.inf:
        return 0.0
    if power < 0.0 or divisor <= 0.0:
        return math.nan
    log_moment = 2.0 * log_abs_value + math.log(power) - math.log(divisor)
    if log_moment > _LOG_MAX_FLOAT:
        return math.inf
    if log_moment < _LOG_MIN_SUBNORMAL:
        return 0.0
    return math.exp(log_moment)


@njit(cache=True, inline="always")
def _mode_state(x, y, index, start, log_gain, relative_background):
    if relative_background is None:
        return x, y
    log_scale = relative_background[0]
    # A common exact gauge at the mode start cancels in every observable.
    scale = math.exp((log_scale[index] - log_scale[start]) + log_gain)
    return scale * x, scale * y


@lru_cache(maxsize=16)
def _superhorizon_collocation_layout(h, col_step):
    """Prepare shared integration and output matrices for aligned four-e-fold blocks."""
    from numpy.polynomial import chebyshev as ch

    steps = int(4.0 / (h * col_step)) * col_step
    if steps < col_step:
        return None
    width = steps * h
    count = 20
    nodes = -np.cos(np.pi * np.arange(count) / (count - 1))
    t = (nodes + 1.0) / 2.0
    coefficients = np.linalg.solve(ch.chebvander(nodes, count - 1), np.eye(count))
    primitive = ch.chebint(coefficients, axis=0, lbnd=-1.0)
    q = 0.5 * width * ch.chebvander(nodes, count) @ primitive
    inverse = np.linalg.solve(np.eye(count) + 2.0 * q, np.eye(count))
    r = inverse @ q
    decay = inverse @ np.ones(count)
    positions = np.arange(col_step, steps + 1, col_step) / steps
    bary = (-1.0) ** np.arange(count)
    bary[[0, -1]] *= 0.5
    output = np.empty((positions.size, count))
    for i, position in enumerate(positions):
        delta = position - t
        hit = np.flatnonzero(np.abs(delta) < 1e-14)
        if hit.size:
            output[i] = 0.0
            output[i, hit[0]] = 1.0
        else:
            row = bary / delta
            output[i] = row / np.sum(row)
    return steps, width, t, q, r, decay, output, np.exp(width * positions)


@njit(cache=True)
def _superhorizon_collocation(x, y, phi, mid, start, z0, layout, iterations):
    """Solve T'=ωY, Y'=-2Y-ωT on a short-phase block.

    中文：用含阻尼的积分矩阵迭代。原状态为 e^N(Y,T)，
    在收缩变量中进行迭代，避免长区间的对角增长。
    """
    steps, width, nodes, q, r, decay, _, _ = layout
    n = nodes.size
    omega = np.empty(n)
    for i in range(n):
        position = nodes[i] * steps
        k = min(int(position), steps - 1)
        u = position - k
        a, b, c = phi[start + k], phi[start + k + 1], mid[start + k]
        value = a + u * (b - a) + 4.0 * u * (1.0 - u) * (c - 0.5 * (a + b))
        omega[i] = math.exp(z0 + value - phi[start])
    t = np.full(n, y)
    v = decay * x
    tmp = np.empty(n)
    for _ in range(iterations):
        for j in range(n):
            tmp[j] = omega[j] * v[j]
        for j in range(n):
            value = y
            for k in range(n):
                value += q[j, k] * tmp[k]
            t[j] = value
        for j in range(n):
            tmp[j] = omega[j] * t[j]
        for j in range(n):
            value = decay[j] * x
            for k in range(n):
                value -= r[j, k] * tmp[k]
            v[j] = value
    return t, v


@njit(cache=True)
def _superhorizon_interpolation_safe(phi, mid, start, steps, width, phase_bound):
    """Screen the block against an affine exponential interpolation bound.

    中文：以弦线指数余项及分段二次偏差筛查长块频率插值。
    """
    budget = 1.0e-7 * math.exp(-2.0 * width)
    if 4.0 * phase_bound <= budget:
        return True
    first = phi[start]
    change = phi[start + steps] - first
    deviation = 0.0
    for k in range(steps):
        a = phi[start + k] - (first + change * (k / steps))
        b = phi[start + k + 1] - (first + change * ((k + 1) / steps))
        c = mid[start + k] - (first + change * ((k + 0.5) / steps))
        deviation = max(deviation, max(abs(a), abs(b)) + abs(c - 0.5 * (a + b)))
    if deviation > 50.0 or abs(change) >= 50.0:
        return False
    # Twenty Lobatto nodes give a nodal-product bound of 2**(-38).
    remainder = abs(change)**20 * 2.0**(-38) / 2.43290200817664e18
    return phase_bound * (4.0 * math.expm1(deviation) + remainder) <= budget


@njit(parallel=True, cache=True)
def solve_kernel(
    Nv,
    Phi_grid,
    Phi_mid,
    S2,
    S2inv,
    j0s,
    z0s,
    P_t,
    ev_minus,
    fp_minus,
    fp_freq,
    assemble,
    n_coarse,
    col_step,
    h,
    z_tail,
    Ogw,
    Oj,
    Opgw,
    h_arr=None,
    Sv=None,
    phase_max=0.0,
    handoff_eps=None,
    kink_index=-1,
    kink_fraction=0.0,
    phi_re=0.0,
    h_final=0.0,
    phase_weight=None,
    tail_state=None,
    z_tail_by_mode=None,
    relative_background=None,
    Phi_quarters=None,
    log_power_scale=None,
    log_base_signal_out=None,
    present_phase=None,
    terminal_log_scale=None,
    geometric_freqs=None,
    superhorizon_layout=None,
    coarse_offset=0,
    protect_collocation=True,
):
    """Integrate independent modes and write their coarse output rows.

    ``assemble`` selects full sampled-column output or the final column needed
    for the outer convergence probe. Modes hand off to the analytic tail at
    ``z_tail``; an interior reheating kink is split using its index, fraction,
    and phase offset.

    中文：逐模积分并写入对应的粗采样输出行。`assemble` 控制完整列输出，或仅写外层收敛探测
    所需的末列；积分在 `z_tail` 处交给解析尾部。若再加热 kink 位于网格内部，则按索引、比例和
    相位偏移精确拆分。
    """
    nv = len(Nv)
    for m in prange(len(j0s)):
        mode_z_tail = z_tail if z_tail_by_mode is None else z_tail_by_mode[m]
        j0 = j0s[m]
        z0 = z0s[m]
        Pt = P_t[m]
        fp_i = fp_freq[m]
        Phi0 = Phi_grid[j0]
        xh, yh = 0.0, math.exp(z0) * S2inv[j0]
        log_gain = 0.0
        k = j0
        # Track the next coarse sample instead of taking a modulo every step.
        # 递增维护下一个粗采样列，避免每个积分步都执行取模。
        next_assembly_k = (j0 // col_step + 1) * col_step
        zz = z0 + Phi_grid[k] - Phi0
        lxh = 0.0
        lyh = yh
        last_gain = log_gain
        last_z = zz
        collocation_rejected_until = -1
        if k % col_step == 0:
            if assemble:
                slot = k // col_step
                if slot >= n_coarse - 1:
                    slot = n_coarse - 1
                if log_power_scale is not None:
                    state_log_scale = (
                        log_gain + relative_background[0][k] - relative_background[0][j0]
                    )
                    assemble_main_log_scaled(
                        Ogw, Oj, Opgw, m, slot - coarse_offset, n_coarse - 1 - coarse_offset, S2[k], xh, yh, zz,
                        state_log_scale, log_power_scale[m], log_base_signal_out,
                    )
                else:
                    ax, ay = _mode_state(xh, yh, k, j0, log_gain, relative_background)
                    assemble_main(Ogw, Oj, Opgw, m, slot - coarse_offset, S2[k], ax, ay, zz, Pt)
        elif k == nv - 1:
            if log_power_scale is not None:
                state_log_scale = (
                    log_gain + relative_background[0][k] - relative_background[0][j0]
                )
                assemble_main_log_scaled(
                    Ogw, Oj, Opgw, m, n_coarse - 1 - coarse_offset, n_coarse - 1 - coarse_offset, S2[k],
                    xh, yh, zz, state_log_scale, log_power_scale[m], log_base_signal_out,
                )
            else:
                ax, ay = _mode_state(xh, yh, k, j0, log_gain, relative_background)
                assemble_main(Ogw, Oj, Opgw, m, n_coarse - 1 - coarse_offset, S2[k], ax, ay, zz, Pt)
        if zz < mode_z_tail:
            while k < nv - 1 and zz < mode_z_tail:
                if h_arr is not None:
                    h_step = h_arr[k]
                elif k == nv - 2 and h_final > 0.0:
                    h_step = h_final
                else:
                    h_step = h
                z_node = zz
                z_mid_step = z0 + Phi_mid[k] - Phi0
                # 再加热前 σ=1，z'=1/2。直接跨到下一个输出节点或 kink 左端。
                # 若跨越尾部交接阈值，保留原路径确定交接前的最后一个节点。
                jump = k + 1
                if (
                    superhorizon_layout is not None
                    and (not protect_collocation or k >= collocation_rejected_until)
                    and kink_index >= 0 and k > kink_index
                    and k % col_step == 0
                ):
                    block_steps, block_width, _, _, _, _, output_matrix, gains = superhorizon_layout
                    target = k + block_steps
                    # 连续 Volterra 余项由相位长度控制。
                    # 仅在端点可能满足预算时扫描二次背景的 Bernstein 上界。
                    log_limit = math.log(4.0 / block_width)
                    if target < nv - 1 and max(
                        z_node, z0 + Phi_grid[target] - Phi0
                    ) <= log_limit:
                        upper = -math.inf
                        for panel in range(k, target):
                            bound = max(
                                Phi_grid[panel], Phi_grid[panel + 1],
                                2.0 * Phi_mid[panel]
                                - 0.5 * (Phi_grid[panel] + Phi_grid[panel + 1]),
                            )
                            upper = max(upper, bound)
                        if z0 + upper - Phi0 <= min(log_limit, mode_z_tail):
                            phase_bound = block_width * math.exp(z0 + upper - Phi0)
                            if protect_collocation and not _superhorizon_interpolation_safe(
                                Phi_grid, Phi_mid, k, block_steps, block_width, phase_bound
                            ):
                                collocation_rejected_until = target
                                continue
                            iterations = 6 if phase_bound <= 0.5 else 10 if phase_bound <= 2.0 else 15
                            tn, vn = _superhorizon_collocation(
                                xh, yh, Phi_grid, Phi_mid, k, z_node, superhorizon_layout,
                                iterations,
                            )
                            if assemble:
                                for row in range(gains.size):
                                    index = k + (row + 1) * col_step
                                    rx, ry = 0.0, 0.0
                                    for j in range(tn.size):
                                        rx += output_matrix[row, j] * vn[j]
                                        ry += output_matrix[row, j] * tn[j]
                                    rx *= gains[row]
                                    ry *= gains[row]
                                    zz_out = z0 + Phi_grid[index] - Phi0
                                    slot = index // col_step
                                    if log_power_scale is not None:
                                        state_log_scale = (
                                            log_gain + relative_background[0][index]
                                            - relative_background[0][j0]
                                        )
                                        assemble_main_log_scaled(
                                            Ogw, Oj, Opgw, m, slot - coarse_offset, n_coarse - 1 - coarse_offset, S2[index],
                                            rx, ry, zz_out, state_log_scale,
                                            log_power_scale[m], log_base_signal_out,
                                        )
                                    else:
                                        ax, ay = _mode_state(
                                            rx, ry, index, j0, log_gain, relative_background
                                        )
                                        assemble_main(Ogw, Oj, Opgw, m, slot - coarse_offset, S2[index], ax, ay, zz_out, Pt)
                            xh, yh = gains[-1] * vn[-1], gains[-1] * tn[-1]
                            jump = target
                            next_assembly_k = target + col_step
                if jump == k + 1 and kink_index > k and 0.0 < kink_fraction < 1.0:
                    target = min(kink_index, next_assembly_k if assemble else kink_index)
                    if target > k + 1 and z0 + Phi_grid[target] - Phi0 >= mode_z_tail:
                        lo, hi = k + 1, target
                        while lo < hi:
                            mid = (lo + hi) // 2
                            if z0 + Phi_grid[mid] - Phi0 < mode_z_tail:
                                lo = mid + 1
                            else:
                                hi = mid
                        target = lo - 1
                    if target > k + 1:
                        rx, ry = _pre_reheat_transfer(xh, yh, z_node, Nv[target] - Nv[k])
                        if math.isfinite(rx) and math.isfinite(ry):
                            xh, yh, jump = rx, ry, target
                if jump > k + 1:
                    pass
                elif k == kink_index and 0.0 < kink_fraction < 1.0:
                    # Split the unique interval containing N_re.  Phi_re is
                    # computed from the two background regimes, so neither
                    # transfer sub-step samples across the sigma kink.
                    # 将包含 N_re 的区间在 kink 处分开；Phi_re 由两侧背景计算，两个子步都不会跨过 sigma 不连续点。
                    z_break = z0 + phi_re - Phi0
                    z_end = z0 + Phi_grid[k + 1] - Phi0
                    h_left = h_step * kink_fraction
                    h_right = h_step - h_left
                    xh, yh = _phase_segment(xh, yh, z_node, z_break, h_left, phase_max)
                    xh, yh = _phase_segment(xh, yh, z_break, z_end, h_right, phase_max)
                else:
                    z_end = 2.0 * z_mid_step - z_node
                    if Phi_quarters is not None:
                        z_end_exact = z0 + Phi_grid[k + 1] - Phi0
                        defect = z_end_exact - z_end
                        if abs(defect) > _PHASE_CURVATURE_TOLERANCE:
                            z_quarter = z0 + Phi_quarters[0, k] - Phi0
                            z_three_quarter = z0 + Phi_quarters[1, k] - Phi0
                            present_angle = -1.0
                            drift_slope = 0.0
                            if present_phase is not None:
                                start, coefficients = present_phase
                                if k >= start and coefficients[0, k - start] > 0.0:
                                    slot = k - start
                                    log_phase = (z0 + Phi_grid[nv - 1] - Phi0
                                                 + math.log(coefficients[0, slot]))
                                    log_error = log_phase + math.log(coefficients[2, slot])
                                    if log_error <= _PRESENT_PHASE_LOG_ERROR_LIMIT:
                                        present_angle = math.exp(log_phase)
                                        drift_slope = coefficients[1, slot]
                            if present_angle >= 0.0:
                                xh, yh = _present_phase_transfer(
                                    xh, yh, present_angle, h_step, drift_slope
                                )
                            elif abs(defect) > _STATE_RESIDUAL_PANEL_DEFECT:
                                x_start, y_start = xh, yh
                                xh, yh, residual_x, residual_y = (
                                    _phase_segment_quarters_with_residual(
                                        xh, yh, z_node, z_quarter, z_mid_step,
                                        z_three_quarter, z_end_exact, h_step, phase_max,
                                    )
                                )
                                residual_size = math.hypot(residual_x, residual_y)
                                state_size = math.hypot(xh, yh)
                                if (
                                    not math.isfinite(residual_size)
                                    or not math.isfinite(state_size)
                                    or residual_size > _STATE_RESIDUAL_REL_TOLERANCE
                                    * max(state_size, 1.0e-300)
                                ):
                                    half_step = 0.5 * h_step
                                    xh, yh = _phase_segment_with_midpoint(
                                        x_start, y_start, z_node, z_quarter,
                                        z_mid_step, half_step, phase_max,
                                    )
                                    xh, yh = _phase_segment_with_midpoint(
                                        xh, yh, z_mid_step, z_three_quarter,
                                        z_end_exact, half_step, phase_max,
                                    )
                            else:
                                xh, yh = _phase_segment_quarters(
                                    xh, yh, z_node, z_quarter, z_mid_step,
                                    z_three_quarter, z_end_exact, h_step, phase_max,
                                )
                        else:
                            xh, yh = _phase_segment(
                                xh, yh, z_node, z_end, h_step, phase_max
                            )
                    else:
                        xh, yh = _phase_segment(
                            xh, yh, z_node, z_end, h_step, phase_max
                        )
                if relative_background is not None:
                    size = max(abs(xh), abs(yh))
                    if size > 2.0**450 or 0.0 < size < 2.0**-450:
                        xh /= size
                        yh /= size
                        log_gain += math.log(size)
                k = jump
                zz = z0 + Phi_grid[k] - Phi0
                if k == next_assembly_k:
                    if assemble or k == nv - 1:
                        slot = k // col_step
                        if slot >= n_coarse - 1:
                            slot = n_coarse - 1
                        if log_power_scale is not None:
                            state_log_scale = (
                                log_gain + relative_background[0][k]
                                - relative_background[0][j0]
                            )
                            assemble_main_log_scaled(
                                Ogw, Oj, Opgw, m, slot - coarse_offset, n_coarse - 1 - coarse_offset, S2[k],
                                xh, yh, zz, state_log_scale, log_power_scale[m],
                                log_base_signal_out,
                            )
                        else:
                            ax, ay = _mode_state(
                                xh, yh, k, j0, log_gain, relative_background
                            )
                            assemble_main(Ogw, Oj, Opgw, m, slot - coarse_offset, S2[k], ax, ay, zz, Pt)
                    next_assembly_k += col_step
                elif k == nv - 1:
                    if log_power_scale is not None:
                        state_log_scale = (
                            log_gain + relative_background[0][k]
                            - relative_background[0][j0]
                        )
                        assemble_main_log_scaled(
                            Ogw, Oj, Opgw, m, n_coarse - 1 - coarse_offset, n_coarse - 1 - coarse_offset,
                            S2[k], xh, yh, zz, state_log_scale,
                            log_power_scale[m], log_base_signal_out,
                        )
                    else:
                        ax, ay = _mode_state(
                            xh, yh, k, j0, log_gain, relative_background
                        )
                        assemble_main(Ogw, Oj, Opgw, m, n_coarse - 1 - coarse_offset, S2[k], ax, ay, zz, Pt)
                if zz < mode_z_tail:
                    lxh = xh
                    lyh = yh
                    last_gain = log_gain
                    last_z = zz
            if zz < mode_z_tail:
                kend = nv - 1
            else:
                kend = k - 1
                if kend < j0:
                    kend = j0
        else:
            kend = j0
        if log_power_scale is None:
            lxh, lyh = _mode_state(lxh, lyh, kend, j0, last_gain, relative_background)
            tail_state_log_scale = 0.0
        else:
            tail_state_log_scale = (
                last_gain + relative_background[0][kend] - relative_background[0][j0]
            )
        if tail_state is not None and phase_weight[m] > 0.0 and kend < nv - 1:
            tail_state[m, 0] = lxh
            tail_state[m, 1] = lyh
            tail_state[m, 2] = last_z
            tail_state[m, 3] = kend
        if kend == nv - 1 and terminal_log_scale is not None:
            factor = math.exp(terminal_log_scale[m])
            Ogw[m, -1] *= factor
            Oj[m, -1] *= factor
            Opgw[m, -1] *= factor
            if log_base_signal_out is not None:
                log_base_signal_out[m] += terminal_log_scale[m]
        if kend < nv - 1:
            s2k = S2[kend]
            e_z = math.exp(-last_z)
            if log_power_scale is not None:
                if Sv is not None:
                    gamma = _tail_match_gamma(Sv[kend])
                    amp2 = (
                        lxh * lxh
                        + lyh * lyh * (1.0 + gamma * gamma * e_z * e_z)
                        + 2.0 * gamma * lxh * lyh * e_z
                    )
                else:
                    amp2 = lxh * lxh + lyh * lyh
                if amp2 > 0.0 and s2k > 0.0:
                    log_coeff = (
                        0.5 * (math.log(0.5) + math.log(s2k) + math.log(amp2))
                        + tail_state_log_scale
                    )
                else:
                    log_coeff = -math.inf
            elif Sv is not None:
                gamma = _tail_match_gamma(Sv[kend])
                amp2 = lxh * lxh + lyh * lyh * (1.0 + gamma * gamma * e_z * e_z) + 2.0 * gamma * lxh * lyh * e_z
            else:
                amp2 = lxh * lxh + lyh * lyh
            if log_power_scale is None:
                coeff = math.sqrt(0.5 * s2k * amp2)
            eNz = math.exp(Nv[kend] - last_z) if relative_background is None else 0.0
            if handoff_eps is not None:
                if Sv is not None:
                    handoff_eps[m] = abs(1.5 * Sv[kend] - 1.0) * e_z
                else:
                    handoff_eps[m] = 0.0
            slot_start = kend // col_step
            if slot_start >= n_coarse - 1:
                slot_start = n_coarse - 1
            while slot_start < n_coarse:
                kk2 = col_step * slot_start
                if slot_start == n_coarse - 1:
                    kk2 = nv - 1
                if kk2 > kend:
                    break
                slot_start += 1
            for slot in range(slot_start, n_coarse):
                if not (assemble or slot == n_coarse - 1):
                    continue
                kk2 = col_step * slot
                if slot == n_coarse - 1:
                    kk2 = nv - 1
                if log_power_scale is not None:
                    horizon = relative_background[1]
                    decay = (Nv[kend] - Nv[kk2]) - last_z
                    log_q = (
                        (geometric_freqs[m] - horizon[kk2]) * ln10
                        if geometric_freqs is not None
                        else z0 + (horizon[j0] - horizon[kk2]) * ln10
                    )
                    log_coeff_decay = log_coeff + decay
                    log_power = log_power_scale[m]
                    if kk2 == nv - 1 and log_base_signal_out is not None:
                        log_base_signal_out[m] = (
                            2.0 * (log_coeff_decay + log_q)
                            + log_power - math.log(12.0)
                        )
                    oj = _signed_exp_from_log(
                        2.0 * log_coeff_decay + log_power - math.log(3.0), -1.0
                    )
                    op = _signed_exp_from_log(
                        2.0 * (log_coeff_decay + log_q)
                        + log_power - math.log(36.0), 1.0
                    )
                    Oj[m, slot - coarse_offset] = oj
                    Opgw[m, slot - coarse_offset] = op
                    Ogw[m, slot - coarse_offset] = 3.0 * op + oj
                elif relative_background is None:
                    assemble_tail(Ogw, Oj, Opgw, m, slot - coarse_offset, kk2, coeff, eNz, fp_i, Pt, ev_minus, fp_minus)
                else:
                    horizon = relative_background[1]
                    decay = (Nv[kend] - Nv[kk2]) - last_z
                    log_q = (
                        (geometric_freqs[m] - horizon[kk2]) * ln10
                        if geometric_freqs is not None
                        else z0 + (horizon[j0] - horizon[kk2]) * ln10
                    )
                    if coeff == 0.0:
                        oj = 0.0
                        op = 0.0
                    else:
                        log_coeff_decay = math.log(coeff) + decay
                        log_xf = log_coeff_decay + log_q
                        direct_tail_safe = (
                            decay <= _LOG_MAX_FLOAT
                            and decay + log_q <= _LOG_MAX_FLOAT
                            and 2.0 * log_coeff_decay <= _LOG_MAX_FLOAT
                            and 2.0 * log_xf <= _LOG_MAX_FLOAT
                        )
                        if direct_tail_safe:
                            th = coeff * math.exp(decay)
                            xf = coeff * math.exp(decay + log_q)
                            oj = -th * th / 3.0 * Pt
                            op = xf * xf / 36.0 * Pt
                        else:
                            oj = -_log_square_times_power_numba(
                                log_coeff_decay, Pt, 3.0
                            )
                            op = _log_square_times_power_numba(
                                log_xf, Pt, 36.0
                            )
                    Oj[m, slot - coarse_offset] = oj
                    Opgw[m, slot - coarse_offset] = op
                    Ogw[m, slot - coarse_offset] = 3.0 * op + oj


def _solve_kernel_mode_subset(solve_args, mode_indices, **kernel_kwargs):
    """Solve selected independent frequency rows and merge them into outputs.

    Adaptive support refinement can reuse old modes when the background and
    ``DN_eff`` are unchanged. Shared time/background arrays are not copied.

    中文：只传播新增频率行并合并结果；背景和 ``DN_eff`` 不变时复用旧模态。
    """
    indices = np.asarray(mode_indices, dtype=np.int64)
    if indices.ndim != 1:
        raise ValueError("mode_indices must be a one-dimensional index array")
    n_modes = len(solve_args[5])
    if np.any(indices < 0) or np.any(indices >= n_modes):
        raise IndexError("mode index is outside the frequency support")
    if indices.size == 0:
        return
    if indices.size == n_modes and np.array_equal(
        indices, np.arange(n_modes, dtype=np.int64)
    ):
        solve_kernel(*solve_args, **kernel_kwargs)
        return

    args = list(solve_args)
    for position in (5, 6, 7, 10, 22, 27, 28):
        values = args[position]
        if values is not None:
            args[position] = np.asarray(values)[indices].copy()
    output_buffers = {}
    for position in (16, 17, 18):
        full_output = args[position]
        selected_output = np.zeros(
            (indices.size, full_output.shape[1]), dtype=full_output.dtype
        )
        output_buffers[position] = (full_output, selected_output)
        args[position] = selected_output

    selected_handoff = args[22]
    selected_tail_state = args[28]
    kwargs = dict(kernel_kwargs)
    full_log_base = kwargs.get("log_base_signal_out")
    selected_log_base = None
    if kwargs.get("z_tail_by_mode") is not None:
        kwargs["z_tail_by_mode"] = np.asarray(kwargs["z_tail_by_mode"])[indices]
    if kwargs.get("log_power_scale") is not None:
        kwargs["log_power_scale"] = np.asarray(kwargs["log_power_scale"])[indices]
    if kwargs.get("terminal_log_scale") is not None:
        kwargs["terminal_log_scale"] = np.asarray(kwargs["terminal_log_scale"])[indices]
    if kwargs.get("geometric_freqs") is not None:
        kwargs["geometric_freqs"] = np.asarray(kwargs["geometric_freqs"])[indices]
    if full_log_base is not None:
        selected_log_base = np.asarray(full_log_base)[indices].copy()
        kwargs["log_base_signal_out"] = selected_log_base
    solve_kernel(*args, **kwargs)

    for position, (full_output, selected_output) in output_buffers.items():
        full_output[indices] = selected_output
    if selected_handoff is not None:
        solve_args[22][indices] = selected_handoff
    if selected_tail_state is not None:
        solve_args[28][indices] = selected_tail_state
    if selected_log_base is not None:
        full_log_base[indices] = selected_log_base


# ================= Simpson weights / Simpson 预计算权重 =================
@njit(cache=True)
def simpson_row(Xf, h, a, b, W):
    m = b - a + 1
    if m < 2:
        return
    if m == 2:
        W[a] += 0.5 * h[a]
        W[a + 1] += 0.5 * h[a]
        return
    s = a
    while s + 2 <= b:
        h0 = h[s]
        h1 = h[s + 1]
        hsum = h0 + h1
        r = h0 / h1
        t = hsum / 6.0
        W[s] += t * (2.0 - 1.0 / r)
        W[s + 1] += t * hsum * hsum / (h0 * h1)
        W[s + 2] += t * (2.0 - r)
        s += 2
    if (m % 2 == 0) and (m >= 4):
        i3 = b - 2
        i2 = b - 1
        i1 = b
        h0 = h[i3]
        h1 = h[i2]
        alpha = (2 * h1 * h1 + 3 * h0 * h1) / (6.0 * (h0 + h1))
        beta = (h1 * h1 + 3 * h0 * h1) / (6.0 * h0)
        eta = h1 * h1 * h1 / (6.0 * h0 * (h0 + h1))
        W[i1] += alpha
        W[i2] += beta
        W[i3] -= eta


@njit(cache=True)
def build_Wmat(Nf, Xf, h, Wmat):
    for jh in range(Nf):
        a = Nf - 1 - jh
        W = np.zeros(Nf)
        simpson_row(Xf, h, a, Nf - 1, W)
        for p in range(Nf):
            Wmat[jh, p] = W[p]


def integrate_frequency_pchip(freqs, integrand):
    """Reference PCHIP integral on native log-frequency nodes.

    The solver stores frequencies in descending order, while SciPy's
    piecewise-polynomial representation requires ascending coordinates. This
    SciPy implementation is retained as a readable reference and test oracle;
    the formal fast hot path uses the validated vectorized PCHIP kernel.

    中文：求解器的频率节点按降序保存，而 SciPy 分段多项式要求升序。本函数保留为直观的
    SciPy 对照实现和测试参照；正式 fast 热路径使用已验证的向量化 PCHIP 内核。
    """
    x = np.asarray(freqs, dtype=np.float64)
    y = np.asarray(integrand, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.size < 2:
        raise ValueError("freqs and integrand must be equal 1-D arrays with at least 2 points")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("freqs and integrand must be finite")
    order = np.argsort(x)
    xa = x[order]
    ya = y[order]
    if np.any(np.diff(xa) <= 0.0):
        raise ValueError("freqs must contain unique nodes")
    return float(interpolate.PchipInterpolator(xa, ya).integrate(xa[0], xa[-1]))


def pchip_integral_breakdown(freqs, integrand):
    """Return ``(global_integral, per_interval_integrals)`` for one PCHIP fit.

    PCHIP is *not* linear in the node values -- its Fritsch-Carlson slopes mix
    the data nonlinearly -- so a fixed weight vector cannot reproduce it.
    Instead the interpolant is built once and its antiderivative is evaluated
    at the nodes, which yields the full-range integral and every per-interval
    integral of that same fit in one pass.  Sharing that single fit between the
    DN integral and the local quadrature estimator is what removes the
    duplicated SciPy work in the PCHIP path.  Nodes are sorted ascending,
    matching :func:`estimate_frequency_quadrature_local`.

    中文：对一条 PCHIP 拟合同时返回全区间积分和逐区间积分。PCHIP 的斜率依赖全部节点值，不能用固定权重
    精确复现；本函数只拟合一次，再用原函数求出总积分与区间积分，供 DN 计算和局部误差估算共享，
    避免重复调用 SciPy 插值。
    """
    x = np.asarray(freqs, dtype=np.float64)
    y = np.asarray(integrand, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.size < 2:
        raise ValueError("freqs and integrand must be equal 1-D arrays with at least 2 points")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("freqs and integrand must be finite")
    order = np.argsort(x)
    xa = x[order]
    ya = y[order]
    if np.any(np.diff(xa) <= 0.0):
        raise ValueError("freqs must contain unique nodes")
    spline = interpolate.PchipInterpolator(xa, ya)
    antiderivative = spline.antiderivative()
    local = antiderivative(xa[1:]) - antiderivative(xa[:-1])
    return float(spline.integrate(xa[0], xa[-1])), local


def _pchip_slopes(x, y):
    """Vectorized Fritsch-Carlson node slopes (same recurrence as SciPy).

    中文：按与 SciPy 相同的 Fritsch-Carlson 递推，向量化计算保形三次 Hermite 插值的节点斜率。
    """
    n = x.size
    hk = x[1:] - x[:-1]
    mk = (y[1:] - y[:-1]) / hk
    if n == 2:
        return np.full(2, mk[0], dtype=np.float64)
    dk = np.zeros(n, dtype=np.float64)
    smk = np.sign(mk)
    condition = (smk[1:] != smk[:-1]) | (mk[1:] == 0.0) | (mk[:-1] == 0.0)
    w1 = 2.0 * hk[1:] + hk[:-1]
    w2 = hk[1:] + 2.0 * hk[:-1]
    # Compute the weighted harmonic mean after scaling both secants by the
    # smaller magnitude. This is algebraically equivalent to the reciprocal
    # formula but avoids overflowing 1/m for subnormal spectrum slopes.
    # 先按较小割线斜率的幅值归一化，再计算加权调和平均；代数上等价于倒数公式，
    # 但不会因 subnormal 谱斜率的 1/m 运算而溢出。
    valid = ~condition
    if np.any(valid):
        m0 = mk[:-1][valid]
        m1 = mk[1:][valid]
        abs0 = np.abs(m0)
        abs1 = np.abs(m1)
        small = np.minimum(abs0, abs1)
        scaled_denominator = (
            w1[valid] * (small / abs0)
            + w2[valid] * (small / abs1)
        )
        harmonic = np.sign(m0) * small * (
            (w1[valid] + w2[valid]) / scaled_denominator
        )
        dk[1:-1][valid] = harmonic
    dk[0] = _pchip_edge_slope(hk[0], hk[1], mk[0], mk[1])
    dk[-1] = _pchip_edge_slope(hk[-1], hk[-2], mk[-1], mk[-2])
    return dk


def _pchip_edge_slope(h0, h1, m0, m1):
    """One-sided three-point estimate with the SciPy shape-preserving guards.

    中文：使用单侧三点公式估算端点斜率，并应用 SciPy 的保形限制，避免端点过冲。
    """
    d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
    if np.sign(d) != np.sign(m0):
        return 0.0
    if np.sign(m0) != np.sign(m1) and abs(d) > 3.0 * abs(m0):
        return 3.0 * m0
    return d


def _pchip_integrals_vectorized(freqs, integrand):
    """NumPy per-interval PCHIP integrals (hot-path twin of the SciPy fit).

    On each segment the shape-preserving cubic Hermite polynomial integrates to
    ``h/2*(y_i + y_{i+1}) + h^2*(m_i - m_{i+1})/12``.  Building the slopes with
    the SciPy recurrence and this closed form avoids the ``PchipInterpolator``
    object entirely, which is the dominant remaining cost of the PCHIP path.
    ``pchip_integral_breakdown`` stays the SciPy reference; the two agree to
    ``< 1e-13`` relative, which is asserted by the test suite.
    中文：使用 NumPy 逐区间计算 PCHIP 积分；每段闭式公式为
    ``h/2*(y_i+y_{i+1}) + h^2*(m_i-m_{i+1})/12``。节点斜率沿用 SciPy 递推，不再创建
    ``PchipInterpolator`` 对象；测试断言其结果与 SciPy 参考实现的相对差小于 ``1e-13``。
    """
    x = np.asarray(freqs, dtype=np.float64)
    y = np.asarray(integrand, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.size < 2:
        raise ValueError("freqs and integrand must be equal 1-D arrays with at least 2 points")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("freqs and integrand must be finite")
    order = np.argsort(x)
    xa = x[order]
    ya = y[order]
    if np.any(np.diff(xa) <= 0.0):
        raise ValueError("freqs must contain unique nodes")
    hk = xa[1:] - xa[:-1]
    dk = _pchip_slopes(xa, ya)
    return hk * 0.5 * (ya[:-1] + ya[1:]) + hk * hk * (dk[:-1] - dk[1:]) / 12.0


def _rebuild_pchip_terminal_map(Ogw, Oj, integration_indices, integration_freqs):
    """Rebuild the terminal PCHIP map after spectrum edits: 谱更新后重建终端 PCHIP 积分映射。"""
    integrand = Ogw[integration_indices, -1] - Oj[integration_indices, -1]
    if not np.isfinite(integrand).all():
        return float("nan"), None
    local = _pchip_integrals_vectorized(integration_freqs, integrand)
    return float(np.sum(local)), local


def integrate_frequency_quadrature(freqs, integrand, method="simpson"):
    """Integrate a native spectrum using one of the Q1 audit methods.

    ``log_pchip`` interpolates the logarithm of a positive integrand and
    integrates the exponentiated interpolant.  The Gauss and Chebyshev
    variants operate panel-by-panel on the shape-preserving PCHIP.

    中文：此辅助函数集中提供 Simpson、PCHIP、Gauss 与 Chebyshev 积分选项；正式 fast 调用会
    显式传入当前档位选定的方法。`log_pchip` 要求被积函数为正。
    """
    x = np.asarray(freqs, dtype=np.float64)
    y = np.asarray(integrand, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.size < 2:
        raise ValueError("freqs and integrand must be equal 1-D arrays with at least 2 points")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("freqs and integrand must be finite")
    order = np.argsort(x)
    xa = x[order]
    ya = y[order]
    if np.any(np.diff(xa) <= 0.0):
        raise ValueError("freqs must contain unique nodes")
    if method == "simpson":
        return float(integrate.simpson(ya, x=xa))
    if method in ("pchip", "log_pchip"):
        if method == "log_pchip":
            if np.any(ya <= 0.0):
                raise ValueError("log_pchip requires a positive integrand")
            spline = interpolate.PchipInterpolator(xa, np.log(ya))
            nodes, weights = np.polynomial.legendre.leggauss(8)
            total = 0.0
            for left, right in zip(xa[:-1], xa[1:]):
                mid = 0.5 * (left + right)
                half = 0.5 * (right - left)
                total += half * np.dot(weights, np.exp(spline(mid + half * nodes)))
            return float(total)
        return float(interpolate.PchipInterpolator(xa, ya).integrate(xa[0], xa[-1]))
    if method.startswith("gauss"):
        try:
            order_g = int(method[5:])
        except ValueError as exc:
            raise ValueError("unknown frequency quadrature method") from exc
        if order_g not in (2, 3, 5):
            raise ValueError("unknown frequency quadrature method")
        spline = interpolate.PchipInterpolator(xa, ya)
        nodes, weights = np.polynomial.legendre.leggauss(order_g)
        total = 0.0
        for left, right in zip(xa[:-1], xa[1:]):
            mid = 0.5 * (left + right)
            half = 0.5 * (right - left)
            total += half * np.dot(weights, spline(mid + half * nodes))
        return float(total)
    if method == "natural_cubic":
        return float(interpolate.CubicSpline(xa, ya).integrate(xa[0], xa[-1]))
    if method == "chebyshev":
        nodes = np.cos(np.pi * np.arange(8) / 7.0)
        total = 0.0
        spline = interpolate.PchipInterpolator(xa, ya)
        for left, right in zip(xa[:-1], xa[1:]):
            mid = 0.5 * (left + right)
            half = 0.5 * (right - left)
            values = spline(mid + half * nodes)
            coeff = np.polynomial.chebyshev.chebfit(nodes, values, 7)
            anti = np.polynomial.chebyshev.chebint(coeff)
            total += half * (np.polynomial.chebyshev.chebval(1.0, anti) - np.polynomial.chebyshev.chebval(-1.0, anti))
        return float(total)
    raise ValueError("unknown frequency quadrature method")


def _integrate_log_scaled_dn_map(
    freqs, positive_signal, log_power, method, ln10v, map_scale, simpson_weights=None
):
    """Integrate a positive frequency map before restoring its tiny scale.

    English description: Normalize nodal log contributions, apply the selected
    frequency quadrature, then restore the amplitude and map scales once.
    中文说明：先归一化频点对数贡献并完成既定频率求积，最后一次性恢复振幅和映射尺度，避免各频点先舍入为零。
    """
    x = np.asarray(freqs, dtype=np.float64)
    signal = np.asarray(positive_signal, dtype=np.float64)
    log_power = np.asarray(log_power, dtype=np.float64)
    if (
        x.ndim != 1 or signal.ndim != 1 or log_power.ndim != 1
        or x.size != signal.size or x.size != log_power.size or x.size < 2
        or not np.isfinite(x).all() or not np.isfinite(signal).all()
        or not np.isfinite(log_power).all() or np.any(signal <= 0.0)
    ):
        return float("nan")
    log_integrand = np.log(signal) + log_power
    shift = float(np.max(log_integrand))
    normalized = np.exp(log_integrand - shift)
    if method == "pchip":
        integral = float(np.sum(_pchip_integrals_vectorized(x, normalized)))
    elif method == "log_pchip":
        order = np.argsort(x)
        xa = x[order]
        log_spline = interpolate.PchipInterpolator(
            xa, (log_integrand - shift)[order]
        )
        nodes, weights = np.polynomial.legendre.leggauss(8)
        integral = 0.0
        for left, right in zip(xa[:-1], xa[1:]):
            mid = 0.5 * (left + right)
            half = 0.5 * (right - left)
            integral += half * float(np.dot(weights, np.exp(log_spline(mid + half * nodes))))
    elif method == "simpson" and simpson_weights is not None:
        integral = float(np.dot(simpson_weights, normalized[::-1]))
    else:
        integral = integrate_frequency_quadrature(x, normalized, method)
    if not math.isfinite(integral) or integral <= 0.0 or map_scale <= 0.0:
        return float("nan")
    log_map = shift + math.log(ln10v) + math.log(integral) + math.log(map_scale)
    log_max = math.log(np.finfo(np.float64).max)
    if log_map > log_max:
        return float("inf")
    return math.exp(log_map)


def estimate_frequency_quadrature_local(
    freqs, integrand, method="pchip", allocation="weighted", candidate_intervals=None
):
    """Return ``(error, candidate, Simpson)`` contributions per interval.

    The Simpson baseline is assembled from non-overlapping local panels so
    large positive and negative global weights cannot create a false-safe
    local budget.  Candidate contributions are integrated on each native
    interval, so their sum is the selected global candidate integral.
    ``allocation='weighted'`` distributes a panel error by candidate
    contribution.  ``allocation='full_panel'`` charges the full panel error
    to each interval, which is the conservative form intended for interval
    selection in adaptive diagnostics. ``allocation='panel_envelope'`` also
    applies a one-panel neighborhood maximum to cover boundary leakage.

    ``candidate_intervals`` lets a caller hand in per-interval candidate
    integrals it has already computed with the *same* candidate quadrature
    (PCHIP is nonlinear in the node values, so its intervals cannot be
    reproduced from a fixed weight vector).  This avoids rebuilding the
    interpolant a second time in the hot PCHIP path.

    中文：返回每个频率区间的求积误差、候选方法贡献和 Simpson 贡献。Simpson 基线按不重叠局部面板计算，
    避免正负权重在全局相消后掩盖局部误差。候选区间贡献可由调用方传入，避免在 PCHIP 热路径中重复拟合。
    ``allocation`` 可选择按候选贡献分摊、将面板误差完整计入区间，或再施加相邻面板包络。
    """
    if allocation not in ("weighted", "full_panel", "panel_envelope"):
        raise ValueError("unknown local quadrature allocation")
    x = np.asarray(freqs, dtype=np.float64)
    y = np.asarray(integrand, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.size < 2:
        raise ValueError("freqs and integrand must be equal 1-D arrays with at least 2 points")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("freqs and integrand must be finite")
    order = np.argsort(x)
    xa = x[order]
    ya = y[order]
    if np.any(np.diff(xa) <= 0.0):
        raise ValueError("freqs must contain unique nodes")
    candidate = np.empty(xa.size - 1, dtype=np.float64)
    if method == "simpson":
        candidate[:] = 0.0
        candidate[:] = np.diff(xa) * 0.5 * (ya[:-1] + ya[1:])
    elif candidate_intervals is not None:
        supplied = np.asarray(candidate_intervals, dtype=np.float64)
        if supplied.shape != candidate.shape:
            raise ValueError("candidate_intervals must match the interval count")
        if not np.isfinite(supplied).all():
            raise ValueError("candidate_intervals must be finite")
        candidate[:] = supplied
    else:
        spline = None
        log_spline = None
        if method in ("pchip", "log_pchip", "natural_cubic", "chebyshev") or method.startswith("gauss"):
            if method == "log_pchip":
                if np.any(ya <= 0.0):
                    raise ValueError("log_pchip requires a positive integrand")
                log_spline = interpolate.PchipInterpolator(xa, np.log(ya))
            elif method == "natural_cubic":
                spline = interpolate.CubicSpline(xa, ya)
            else:
                spline = interpolate.PchipInterpolator(xa, ya)
        if method.startswith("gauss"):
            try:
                order_g = int(method[5:])
            except ValueError as exc:
                raise ValueError("unknown frequency quadrature method") from exc
            if order_g not in (2, 3, 5):
                raise ValueError("unknown frequency quadrature method")
            nodes, weights = np.polynomial.legendre.leggauss(order_g)
            for i, (left, right) in enumerate(zip(xa[:-1], xa[1:])):
                mid = 0.5 * (left + right)
                half = 0.5 * (right - left)
                candidate[i] = half * np.dot(weights, spline(mid + half * nodes))
        elif method == "log_pchip":
            nodes, weights = np.polynomial.legendre.leggauss(8)
            for i, (left, right) in enumerate(zip(xa[:-1], xa[1:])):
                mid = 0.5 * (left + right)
                half = 0.5 * (right - left)
                candidate[i] = half * np.dot(weights, np.exp(log_spline(mid + half * nodes)))
        elif method == "chebyshev":
            nodes = np.cos(np.pi * np.arange(8) / 7.0)
            for i, (left, right) in enumerate(zip(xa[:-1], xa[1:])):
                mid = 0.5 * (left + right)
                half = 0.5 * (right - left)
                coeff = np.polynomial.chebyshev.chebfit(nodes, spline(mid + half * nodes), 7)
                anti = np.polynomial.chebyshev.chebint(coeff)
                candidate[i] = half * (
                    np.polynomial.chebyshev.chebval(1.0, anti) - np.polynomial.chebyshev.chebval(-1.0, anti)
                )
        elif method in ("pchip", "natural_cubic"):
            for i, (left, right) in enumerate(zip(xa[:-1], xa[1:])):
                candidate[i] = float(spline.integrate(left, right))
        else:
            raise ValueError("unknown frequency quadrature method")
    # 非重叠三点 Simpson 面板。原实现逐面板调用 scipy.integrate.simpson，
    # 在 76 点 native 网格上要 37 次 Python/C 往返（约 0.68 ms/次）；下面把
    # 同一公式整体向量化（与逐面板结果逐位一致），并保留尾部单区间梯形项。
    baseline_interval = np.zeros_like(candidate)
    tail_start = 2 * ((xa.size - 1) // 2)
    panel_starts = np.arange(0, tail_start, 2)
    if panel_starts.size:
        h0 = xa[panel_starts + 1] - xa[panel_starts]
        h1 = xa[panel_starts + 2] - xa[panel_starts + 1]
        hsum = h0 + h1
        ratio = h0 / h1
        panels = (hsum / 6.0) * (
            ya[panel_starts] * (2.0 - 1.0 / ratio)
            + ya[panel_starts + 1] * (hsum * (hsum / (h0 * h1)))
            + ya[panel_starts + 2] * (2.0 - ratio)
        )
        baseline_interval[panel_starts] = 0.5 * panels
        baseline_interval[panel_starts + 1] = 0.5 * panels
    if tail_start < candidate.size:
        baseline_interval[tail_start] = 0.5 * (xa[-1] - xa[-2]) * (ya[-2] + ya[-1])
    if method == "simpson":
        candidate = baseline_interval.copy()
    local_error = np.zeros_like(candidate)
    # 与逐面板 Python 循环逐位等价的向量化分摊；零候选和的面板退化为
    # 半误差均分，与原逻辑一致。
    if panel_starts.size:
        panel_error = np.abs(
            (candidate[panel_starts] + candidate[panel_starts + 1])
            - (baseline_interval[panel_starts] + baseline_interval[panel_starts + 1])
        )
        if allocation in ("full_panel", "panel_envelope"):
            local_error[panel_starts] = panel_error
            local_error[panel_starts + 1] = panel_error
        else:
            share0 = np.abs(candidate[panel_starts])
            share1 = np.abs(candidate[panel_starts + 1])
            share_sum = share0 + share1
            positive = share_sum > 0.0
            safe_sum = np.where(positive, share_sum, 1.0)
            local_error[panel_starts] = np.where(positive, panel_error * share0 / safe_sum, 0.5 * panel_error)
            local_error[panel_starts + 1] = np.where(positive, panel_error * share1 / safe_sum, 0.5 * panel_error)
    if tail_start < candidate.size:
        local_error[tail_start] = abs(candidate[tail_start] - baseline_interval[tail_start])
    if allocation == "panel_envelope":
        panel_error = local_error.copy()
        for i in range(local_error.size):
            left = max(0, i - 2)
            right = min(local_error.size, i + 3)
            local_error[i] = np.max(panel_error[left:right])
    return local_error, candidate, baseline_interval


@njit(parallel=True, cache=True)
def int_SGWB_W(Nf, n_coarse, j_hi, Wmat, Ogw, Oj, Opgw, g2c, w2c, ln10v, coarse_offset=0):
    for c in prange(n_coarse):
        jh = j_hi[c]
        if jh < 0 or c < coarse_offset:
            g2c[c] = 0.0
            w2c[c] = 0.0
            continue
        acc_g = 0.0
        acc_w = 0.0
        for p in range(Nf):
            jj = Nf - 1 - p
            acc_g += Wmat[jh, p] * (Ogw[jj, c - coarse_offset] - Oj[jj, c - coarse_offset])
            acc_w += Wmat[jh, p] * Opgw[jj, c - coarse_offset]
        g2c[c] = acc_g * ln10v
        w2c[c] = acc_w * ln10v


# ================= PCHIP in Numba / Numba 中的 PCHIP =================
@njit(cache=True)
def _edge_case(h0, h1, m0, m1):
    d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)

    def sgn(v):
        if v > 0.0:
            return 1.0
        if v < 0.0:
            return -1.0
        return 0.0

    if sgn(d) != sgn(m0):
        return 0.0
    if (sgn(m0) != sgn(m1)) and (abs(d) > 3.0 * abs(m0)):
        return 3.0 * m0
    return d


@njit(cache=True)
def pchip_fine(idx_out, y, nv, out):
    nc = len(idx_out)
    hk = np.empty(nc - 1)
    mk = np.empty(nc - 1)
    for i in range(nc - 1):
        hk[i] = idx_out[i + 1] - idx_out[i]
        mk[i] = (y[i + 1] - y[i]) / hk[i]
    dk = np.empty(nc)
    for i in range(1, nc - 1):
        s0 = 1.0 if mk[i - 1] > 0.0 else (-1.0 if mk[i - 1] < 0.0 else 0.0)
        s1 = 1.0 if mk[i] > 0.0 else (-1.0 if mk[i] < 0.0 else 0.0)
        if (s1 != s0) or (mk[i] == 0.0) or (mk[i - 1] == 0.0):
            dk[i] = 0.0
        else:
            w1 = 2.0 * hk[i] + hk[i - 1]
            w2 = hk[i] + 2.0 * hk[i - 1]
            whmean = (w1 / mk[i - 1] + w2 / mk[i]) / (w1 + w2)
            dk[i] = 1.0 / whmean
    dk[0] = _edge_case(hk[0], hk[1], mk[0], mk[1])
    dk[nc - 1] = _edge_case(hk[nc - 2], hk[nc - 3], mk[nc - 2], mk[nc - 3])
    c = 0
    for p in range(nv):
        while (c + 1 < nc - 1) and (p >= idx_out[c + 1]):
            c += 1
        x0 = idx_out[c]
        x1 = idx_out[c + 1]
        hh = x1 - x0
        dx = p - x0
        y0 = y[c]
        y1 = y[c + 1]
        d0 = dk[c]
        d1 = dk[c + 1]
        c0 = 2.0 * (y0 - y1) / (hh * hh * hh) + (d0 + d1) / (hh * hh)
        c1 = 3.0 * (y1 - y0) / (hh * hh) - (2.0 * d0 + d1) / hh
        out[p] = ((c0 * dx + c1) * dx + d0) * dx + y0


def _fast_parameter_domain_reason(params):
    """Return a concise rejection reason for physically undefined inputs.

    中文：在进入 Fast 背景/传播核前检查由参数定义直接决定的物理域约束；
    数值表示失败和求解器失败仍交给后续计算分类。
    """
    try:
        values = {
            name: float(params[name])
            for name in (
                "Omega_bh2", "Omega_ch2", "H0", "DN_eff", "A_s", "r",
                "cr", "T_re", "kappa10",
            )
        }
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(value) for value in values.values()):
        return "cosmological parameters must be finite"
    if values["H0"] <= 0.0:
        return "H0 must be positive"
    if values["T_re"] <= 0.0:
        return "T_re must be positive"
    for name in ("Omega_bh2", "Omega_ch2"):
        if values[name] < 0.0:
            return f"{name} is a physical density and cannot be negative"
    if values["A_s"] < 0.0:
        return "A_s must be non-negative"
    if values["kappa10"] < 0.0:
        return "kappa10 is a density ratio and cannot be negative"
    if values["cr"] <= 0.0:
        try:
            dn_re = float(params["DN_re"])
            n_t = float(params["n_t"])
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(n_t):
            return "n_t must be finite when cr <= 0"
        if not math.isfinite(dn_re):
            return "DN_re must be finite when cr <= 0"
        if dn_re < 0.0:
            return "DN_re is a duration and cannot be negative"
    elif values["r"] <= 0.0:
        return "r must be positive when cr > 0"
    if gp.Neff0 + values["DN_eff"] < 0.0:
        return "DN_eff makes the total effective neutrino count negative"
    return None


def _SGWB_iter_fast_impl(
    m,
    tol=1e-4,
    freq_res=1.0,
    sigma_exact=None,
    transition_refine=False,
    kink_split=None,
    freq_grid=None,
    config=None,
    freq_grid_target=3e-4,
    freq_grid_max_points=1500,
    eval_freqs=None,
    frequency_quadrature="pchip",
    physical_guard=False,
):
    """Accelerated (approximate) self-consistent SGWB iteration.

    ``frequency_quadrature`` selects the bolometric frequency integral.  The
    default is shape-preserving ``'pchip'``: the residual decomposition
    (`docs/fast_residual_decomposition_assessment.md`) showed the composite
    Simpson rule was the dominant DN_gw error term, and PCHIP reduces the
    Oracle-C-WKB-anchored error from ``4.31e-4..1.24e-2`` to
    ``1.07e-5..1.66e-4`` (all four named points inside the ``2e-4`` gate) at
    ``< 1.10x`` warm runtime (`docs/fast_quadrature_reuse_assessment.md`).
    ``'simpson'`` and the other audit methods stay available explicitly.

    Solves the same physics as ``LCDM_SG.SGWB_iter()`` with a fixed-step
    approximate solver.  On success fills the fast-path output attributes and
    returns the model; on failure restores ``m.cosmo_param['DN_eff']`` and
    ``m.DN_eff_orig`` and returns ``None``.  Stale per-channel full-evolution
    attributes from a previous original ``SGWB_iter()`` run are removed so they
    cannot be confused with fast-path results.  ``tol`` is the outer Delta
    N_eff self-consistency stopping criterion (default 1e-4) and ``freq_res``
    scales the frequency-grid density (audit-only; 1.0 = default grid).  When
    ``sigma_exact`` is set, ``F``/``Phi``/``S2`` are recomputed from the
    continuous piecewise-exact ``sigma`` (reheating kink as an exact breakpoint)
    instead of the fixed-grid cubic spline, removing the ~1% continuous-sigma-vs-
    grid model bias (see ``stiffgwpy_fast.exact_background``).
    If ``sigma_exact`` is omitted, it defaults to enabled for the opt-in
    transition-refined path and disabled on the regular fast path. Pass
    ``sigma_exact=False`` to explicitly retain the node-based primitive with
    transition refinement.

    ``freq_grid`` selects the frequency sampling: ``'goal'`` (the formal fast
    sparse grid with transition reserve and native ``eval_freqs``),
    ``'construct'`` (the model's
    empirical grid), ``'grid_independent'`` (built from continuous background
    quantities, invariant to the sigma-grid resolution) or ``'adaptive'``
    (seeded from the grid-independent grid and refined where the PCHIP
    curvature ``|y''| h^2 / 8`` of ``log10 Omega_GW`` exceeds
    ``freq_grid_target`` dex, up to ``freq_grid_max_points``; see
    ``freq_adaptive``).  ``None`` uses the module default set by
    :func:`apply_accuracy_mode` / :func:`set_freq_grid`.

    ``eval_freqs`` optionally force-adds log10(f/Hz) values to the solve grid
    as native nodes (so point evaluations at steep spectral features, e.g.
    likelihood bins, do not inherit interpolation error).  Values outside the
    solved frequency range are ignored; the goal grid includes them directly.

    中文：本函数是 fast 求解器的内部核心实现，使用固定步长方法执行 ``Delta N_eff`` 自洽迭代。
    频率积分默认使用 PCHIP，也可显式选择 Simpson；``sigma_exact``、转折细化/分段和 ``freq_grid``
    控制背景与采样策略。``tol`` 是外层自洽停止阈值，``freq_res`` 调整频率密度。成功时写入 fast 输出并返回模型；
    失败时恢复输入的 ``DN_eff`` 状态并返回 ``None``。``eval_freqs`` 只把求解范围内的指定频率加为原生节点。
    """
    if sigma_exact is None:
        sigma_exact = bool(transition_refine)
    # Machine-readable reason used by the engine wrapper to distinguish a
    # deterministic physical rejection from a recoverable numerical failure.
    # 供外层读取的失败原因，用于区分确定性物理拒绝和可恢复的数值失败。
    m.fast_failure_reason = None
    m.fast_failure_detail = None
    m._fast_h2_identity_used = False
    r = m.cosmo_param["r"]
    zero_tensor_limit = _has_exact_zero_tensor_amplitude(m.cosmo_param)
    if r < 0 or (r == 0 and not zero_tensor_limit):
        m.fast_failure_reason = "invalid_r"
        print("Must set a positive r to calculate the inflationary GWs!")
        return None
    domain_reason = _fast_parameter_domain_reason(m.cosmo_param)
    if domain_reason is not None:
        m.fast_failure_reason = "invalid_parameter_domain"
        m.fast_failure_detail = domain_reason
        m.SGWB_converge = False
        return None
    derived = m.derived_param
    if derived["N_inf"] is None:
        m.fast_failure_reason = "invalid_cutoff"
        print("High-end cutoff frequency has not been set properly.")
        return None
    from .freq_adaptive import _log_tensor_amplitude

    log_A_t = _log_tensor_amplitude(m.cosmo_param, derived)
    log_amplitude_mode = (
        (derived["A_t"] == 0.0 or not math.isfinite(derived["A_t"]))
        and not zero_tensor_limit
        and float(m.cosmo_param["cr"]) <= 0.0
        and math.isfinite(log_A_t)
    )
    log_amplitude_candidate = math.isfinite(log_A_t)
    if not math.isfinite(log_A_t) and not zero_tensor_limit:
        m.fast_failure_reason = "tensor_amplitude_underflow"
        return None

    if getattr(m, "SGWB_converge", False):
        return m

    # The fast path does not produce the per-channel full-evolution outputs of
    # the original run_SGWB(); drop any leftovers from an earlier LSODA run so
    # stale data cannot be mixed with a fast-path result.
    # fast 路径不生成 run_SGWB() 的逐频率完整演化数组；清除旧 LSODA 结果，避免与本次输出混用。
    for stale in ("N_hc", "Th", "Oj", "Ogw", "Opgw"):
        if hasattr(m, stale):
            try:
                delattr(m, stale)
            except AttributeError:
                pass

    if config is None:
        config = get_config()
    elif not isinstance(config, FastSolverConfig):
        raise TypeError("config must be a FastSolverConfig")
    if kink_split is None:
        kink_split = bool(config.kink_split)
    # Pin per-call settings; mid-run compatibility setters must not alter layouts.
    # 固定本次调用的配置，避免运行中途的兼容 setter 改变数组布局。
    col_step = config.col_step
    Omega_nu = gp.Omega_nh2 / m.derived_param["h"] ** 2
    # Resolve the frequency-grid builder: per-call argument wins, otherwise the
    # module default set by apply_accuracy_mode()/set_freq_grid().
    # 逐次传入的网格构造方式优先；未指定时使用模块级设置。
    if freq_grid is None:
        freq_grid = config.freq_grid
    if freq_grid not in ("construct", "grid_independent", "adaptive", "goal"):
        raise ValueError("freq_grid must be construct/grid_independent/adaptive/goal, got %r" % freq_grid)
    freq_grid_requested = freq_grid
    freq_grid_effective = freq_grid
    valid_quadratures = ("simpson", "pchip", "log_pchip", "gauss2", "gauss3", "gauss5", "natural_cubic", "chebyshev")
    if frequency_quadrature not in valid_quadratures:
        raise ValueError("unknown frequency quadrature method: %r" % (frequency_quadrature,))
    DN_eff_orig = m.cosmo_param["DN_eff"]
    DN_gw_list = [0.0]
    DN_gw_new = 0.0
    DN_gw_min = 0.0
    DN_gw_max = 10.0
    converged = False
    h = config.h
    z_tail = config.z_tail
    phase_max = config.phase_max
    if not 0.0 < tol < 1.0:
        raise ValueError("outer tol must be in (0, 1), got %r" % tol)
    freqs = None
    Nf = 0
    nv = 0
    Nv = None
    idx_out = None
    n_coarse = 0
    ev_minus = P_t = fp_freq = Wmat = None
    log_P_t = None
    log10_base_signal_today = None
    integration_freqs = integration_indices = W_support_last = None
    pchip_breakdown = None
    Ogw = Oj = Opgw = None
    buffer_offset = 0
    tail_state = None
    adaptive_grid = None
    adaptive_done = freq_grid != "adaptive"
    freq_grid_error = 0.0
    frequency_solution_cache = None
    frequency_refinement_reuse_pending = False
    kink_index = -1
    kink_fraction = 0.0
    phi_re = 0.0
    feedback_last_dn = None
    feedback_last_map = None
    feedback_slope = None
    primitive_dn = None
    exact_primitive = None
    exact_Nv = None
    exact_sigma = None
    exact_f_hor = None
    outer_sigma_prev = None
    outer_f_hor_prev = None
    first = True
    thread_before = get_num_threads()
    parallel_chunksize_before = get_parallel_chunksize()
    if config.threads is not None:
        if config.threads > _MAX_THREADS:
            raise ValueError("thread count must be in [1, %d], got %d" % (_MAX_THREADS, config.threads))
        if config.threads != thread_before:
            set_num_threads(config.threads)
    # Within one fast evaluation, all repeated derived-parameter reads are
    # keyed by the current DN_eff.  The cache is opt-in and is disabled
    # again in the existing solver finally block, preserving the public
    # property semantics outside this path.
    # 单次 fast 求解内的派生参数缓存以当前 DN_eff 为键，并在 finally 中关闭；其它调用仍走原属性逻辑。
    derived_cache_was_enabled = getattr(m, "_fast_derived_cache_enabled", False)
    m._fast_derived_cache_enabled = True
    m._fast_derived_cache_key = None
    m._fast_background_failure = None
    m._fast_background_failure_index = None
    m._fast_background_failure_detail = None
    m._fast_background_failure_log_scale = None
    try:
        if config.parallel_chunksize is not None:
            set_parallel_chunksize(config.parallel_chunksize)
        for _iter in range(MAX_ITER):
            n_inf = m.derived_param["N_inf"]
            if n_inf is None or not math.isfinite(float(n_inf)) or n_inf <= 0.0:
                m.fast_failure_reason = "invalid_iterate_cutoff"
                break
            if transition_refine:
                from .exact_background import build_kink_refined_grid

                build_kink_refined_grid(
                    m,
                    h,
                    refine_radius=config.transition_refine_radius,
                    refine_factor=config.transition_refine_factor,
                )
            elif kink_split:
                gen_fast(m, h)
                if m._fast_background_failure is not None:
                    m.fast_failure_reason = m._fast_background_failure
                    break
                kink_index, kink_fraction = _correct_kink_background(m)
                if m._fast_background_failure is not None:
                    m.fast_failure_reason = m._fast_background_failure
                    break
            else:
                gen_fast(m, h, kink_split=kink_split)
                if m._fast_background_failure is not None:
                    m.fast_failure_reason = m._fast_background_failure
                    break
            if not all(np.isfinite(np.asarray(values, dtype=float)).all() for values in (m.Nv, m.sigma, m.f_hor)):
                m.fast_failure_reason = "nonfinite_background"
                break
            outer_background_stable = False
            outer_full_reuse = bool(
                _OUTER_FULL_REUSE_ENABLED and kink_split and not transition_refine and freq_grid == "goal"
            )
            if outer_full_reuse:
                if (
                    outer_sigma_prev is not None
                    and outer_f_hor_prev is not None
                    and outer_sigma_prev.shape == m.sigma.shape
                    and outer_f_hor_prev.shape == m.f_hor.shape
                ):
                    outer_background_stable = (
                        float(np.max(np.abs(m.sigma - outer_sigma_prev))) <= _OUTER_FULL_REUSE_SIGMA_TOL
                        and float(np.max(np.abs(m.f_hor - outer_f_hor_prev))) <= _OUTER_FULL_REUSE_FHOR_TOL
                    )
                if outer_background_stable and not _feedback_allows_background_reuse(
                    feedback_last_dn, float(m.cosmo_param["DN_eff"]), feedback_slope,
                    DN_gw_list[-1], tol,
                ):
                    outer_background_stable = False
                _, outer_sigma_prev, outer_f_hor_prev = _retain_outer_background_snapshot(m.Nv, m.sigma, m.f_hor)
            support_grid = None
            if freq_grid == "grid_independent":
                from .freq_adaptive import grid_independent_freqs

                m.f = grid_independent_freqs(
                    m, freq_res, allow_log_amplitude=log_amplitude_mode
                )[0]
                support_grid = np.asarray(m.f, dtype=float)
            elif freq_grid == "adaptive":
                from .freq_adaptive import goal_oriented_freqs, grid_independent_freqs

                if adaptive_grid is None:
                    if log_amplitude_mode:
                        adaptive_grid = grid_independent_freqs(
                            m, freq_res, allow_log_amplitude=True
                        )[0]
                    else:
                        # Adaptive refinement starts from a resolution-scaled
                        # seed so freq_res remains effective below the error target.
                        seed_n = max(2, min(freq_grid_max_points, int(math.ceil(64 * freq_res))))
                        seed_limit = max(seed_n, min(freq_grid_max_points, int(math.ceil(120 * freq_res))))
                        adaptive_grid = goal_oriented_freqs(
                            m, freq_res, seed_n=seed_n, max_points=seed_limit,
                            eval_freqs=None,
                        )
                m.f = np.sort(np.asarray(adaptive_grid, dtype=float))[::-1]
                support_grid = np.asarray(m.f, dtype=float)
            elif freq_grid == "goal":
                from .freq_adaptive import (
                    _requires_log_tensor_power,
                    construct_fast_frequency_grid,
                    goal_oriented_freqs,
                )

                support_grid = goal_oriented_freqs(
                    m, freq_res, seed_n=64, max_points=120, eval_freqs=None,
                    allow_log_amplitude=log_amplitude_mode,
                )
                if (
                    log_amplitude_candidate
                    and _requires_log_tensor_power(
                        log_A_t, m.derived_param["nt"], support_grid, gp.f_piv
                    )
                ):
                    support_grid = np.asarray(
                        construct_fast_frequency_grid(
                            m, freq_res, log_amplitude=log_A_t
                        ),
                        dtype=np.float64,
                    )
                    freq_grid_effective = "construct"
                m.f = support_grid
            else:
                if log_amplitude_mode:
                    from .freq_adaptive import construct_fast_frequency_grid

                    construct_fast_frequency_grid(m, freq_res, log_amplitude=log_A_t)
                else:
                    m.construct_f(freq_res)
            if support_grid is None:
                support_grid = np.asarray(m.f, dtype=float)
            if not all(
                np.isfinite(np.asarray(values, dtype=float)).all()
                for values in (m.Nv, m.sigma, m.f_hor, m.f, support_grid)
            ):
                m.fast_failure_reason = "nonfinite_frequency_grid"
                break
            if eval_freqs is not None and freq_grid in ("goal", "grid_independent", "adaptive"):
                ef = np.asarray(eval_freqs, dtype=float)
                fmin_g, fmax_g = float(np.min(m.f)), float(np.max(m.f))
                ef = ef[(ef >= fmin_g) & (ef <= fmax_g)]
                if ef.size:
                    m.f = np.unique(np.concatenate((np.asarray(m.f, dtype=float), ef)))[::-1]
            freqs_new = m.f.astype(np.float64)
            nv_new = len(m.Nv)
            layout_same = (
                not first
                and nv_new == nv
                and len(freqs_new) == Nf
                and np.max(np.abs(freqs_new - freqs)) < 1e-9
            )
            # Even a tiny fraction of one step can appreciably change the
            # phase in the steep present-day closure layer.
            # 末端闭合层会放大绝对坐标位移。索引布局可复用，传播坐标需更新。
            coordinates_same = layout_same and np.array_equal(m.Nv, Nv)
            grid_same = coordinates_same or (
                layout_same and outer_background_stable and _terminal_phase_stable(m, Nv)
            )
            if not layout_same:
                Nf = len(freqs_new)
                nv = nv_new
                freqs = freqs_new
                Nv = m.Nv.astype(np.float64)
                integration_freqs = np.asarray(support_grid, dtype=np.float64)
                integration_indices = np.searchsorted(-freqs, -integration_freqs).astype(np.int64)
                if (
                    integration_indices.size != integration_freqs.size
                    or np.any(integration_indices < 0)
                    or np.any(integration_indices >= freqs.size)
                ):
                    m.fast_failure_reason = "invalid_frequency_grid"
                    break
                if not np.allclose(freqs[integration_indices], integration_freqs, rtol=0.0, atol=1e-12):
                    m.fast_failure_reason = "invalid_frequency_grid"
                    break
                ev_minus = np.exp(-Nv)
                idx_out = np.unique(np.append(np.arange(0, nv, col_step), nv - 1))
                n_coarse = len(idx_out)
                A_t = m.derived_param["A_t"]
                if zero_tensor_limit:
                    P_t = np.zeros(freqs.shape, dtype=np.float64)
                    log_P_t = None
                elif log_amplitude_candidate:
                    from .freq_adaptive import _requires_log_tensor_power

                    with np.errstate(over="ignore", invalid="ignore"):
                        candidate_log_P_t = log_A_t + m.derived_param["nt"] * (
                            math.log(10.0) * freqs - math.log(gp.f_piv)
                        )
                    log_amplitude_mode = (
                        A_t == 0.0
                        or not math.isfinite(A_t)
                        or _requires_log_tensor_power(
                            log_A_t, m.derived_param["nt"], freqs, gp.f_piv
                        )
                    )
                    if log_amplitude_mode:
                        if not np.isfinite(candidate_log_P_t).all():
                            m.fast_failure_reason = "nonrepresentable_output"
                            m.fast_failure_detail = "tensor_power_log_out_of_range"
                            break
                        log_P_t = candidate_log_P_t
                        # The equation is linear in primordial power. Propagate
                        # unit power and restore the physical scale in log space.
                        P_t = np.ones(freqs.shape, dtype=np.float64)
                    else:
                        log_P_t = None
                        P_t = A_t * np.power(
                            (10**freqs) / gp.f_piv, m.derived_param["nt"]
                        )
                else:
                    log_amplitude_mode = False
                    log_P_t = None
                    P_t = A_t * np.power((10**freqs) / gp.f_piv, m.derived_param["nt"])
                fp_freq = np.full(freqs.shape, math.inf, dtype=np.float64)
                representable_frequency = freqs <= math.log10(np.finfo(np.float64).max)
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    fp_freq[representable_frequency] = np.power(
                        10.0, freqs[representable_frequency]
                    )
                Xf = np.flip(freqs)
                hf = np.diff(Xf)
                Wmat = np.zeros((Nf, Nf))
                build_Wmat(Nf, Xf, hf, Wmat)
                Wmat = np.ascontiguousarray(Wmat)
                Ns = integration_freqs.size
                Xs = np.flip(integration_freqs)
                Ws = np.zeros((Ns, Ns))
                build_Wmat(Ns, Xs, np.diff(Xs), Ws)
                W_support_last = Ws[Ns - 1].copy()
                Ogw = Oj = Opgw = None
            elif not coordinates_same:
                Nv = m.Nv.astype(np.float64)
                ev_minus = np.exp(-Nv)
            first = False
            h_final = 0.0
            # WKB forms exp(N_h) and exp(-N); its absolute factors cease
            # to be normal before a translation-invariant product does.
            relative_scale = Nv[-1] >= _LOG_MAX_FLOAT - z_tail
            if transition_refine:
                # The refined grid is nonuniform and already contains N_re as
                # an exact node; its interval widths must reach solve_kernel.
                # 细化网格为非均匀网格且已精确包含 N_re；实际区间步长必须传入传播核。
                Sv, f_hor, Phi_grid, Phi_mid, Psi, S2, S2inv, j0s, z0s, fp_minus = prep_fast(
                    m, Nv, freqs, h, variable_grid=True
                )
                if sigma_exact:
                    from .exact_background import exact_phi_s2_grid

                    Phi_grid, Phi_mid, S2, S2inv, h_arr = exact_phi_s2_grid(
                        m, Nv, m.cosmo_param["DN_eff"], relative_scale=relative_scale
                    )
                else:
                    from .exact_background import fast_phi_s2_split

                    Phi_grid, Phi_mid, S2, S2inv, _, _, _ = fast_phi_s2_split(
                        m, Nv, m.cosmo_param["DN_eff"], sigma_nodes=m.sigma, relative_scale=relative_scale
                    )
                    h_arr = np.diff(Nv)
                h_final = _uniform_step_terminal_width(Nv, h)
                if h_final > 0.0:
                    h_arr = None
            elif kink_split:
                # The interior kink uses a fractional split. Pass the short
                # final step separately to keep the hot loop on scalar h.
                # 内部再加热事件由区间比例拆分，末步单独传宽度。
                Sv, f_hor, j0s, z0s, fp_minus = prep_frequency_only(m, Nv, freqs)
                reuse_exact = (
                    _feedback_allows_background_reuse(
                        primitive_dn, float(m.cosmo_param["DN_eff"]), feedback_slope,
                        DN_gw_list[-1], tol,
                    )
                    and exact_primitive is not None
                    and exact_Nv is not None
                    and exact_sigma is not None
                    and exact_f_hor is not None
                    and exact_Nv.shape == Nv.shape
                    and exact_sigma.shape == m.sigma.shape
                    and exact_f_hor.shape == m.f_hor.shape
                    and np.max(np.abs(m.sigma - exact_sigma)) <= _EXACT_PRIMITIVE_REUSE_TOL
                    and np.max(np.abs(m.f_hor - exact_f_hor)) <= _EXACT_PRIMITIVE_REUSE_TOL
                    and (np.array_equal(Nv, exact_Nv) or _terminal_phase_stable(m, exact_Nv))
                )
                if reuse_exact:
                    Phi_grid, Phi_mid, S2, S2inv, kink_index, kink_fraction, phi_re = exact_primitive
                else:
                    if sigma_exact:
                        from .exact_background import exact_phi_s2_split

                        exact_primitive = exact_phi_s2_split(
                            m, Nv, m.cosmo_param["DN_eff"], sigma_nodes=m.sigma, relative_scale=relative_scale
                        )
                    else:
                        from .exact_background import horizon_phi_s2_split

                        exact_primitive = horizon_phi_s2_split(
                            m, Nv, m.cosmo_param["DN_eff"], sigma_nodes=m.sigma, relative_scale=relative_scale
                        )
                    primitive_dn = float(m.cosmo_param["DN_eff"])
                    exact_Nv, exact_sigma, exact_f_hor = _retain_outer_background_snapshot(Nv, m.sigma, m.f_hor)
                    Phi_grid, Phi_mid, S2, S2inv, kink_index, kink_fraction, phi_re = exact_primitive
                h_arr = None
            elif sigma_exact:
                Sv, f_hor, Phi_grid, Phi_mid, Psi, S2, S2inv, j0s, z0s, fp_minus = prep_fast(
                    m, Nv, freqs, h, variable_grid=False, relative_scale=relative_scale
                )
                from .exact_background import exact_phi_s2

                Phi_grid, Phi_mid, S2, S2inv = exact_phi_s2(m, Nv, m.cosmo_param["DN_eff"], h, relative_scale=relative_scale)
                h_arr = np.diff(Nv)
                kink_index = -1
                kink_fraction = 0.0
                phi_re = 0.0
            else:
                Sv, f_hor, Phi_grid, Phi_mid, Psi, S2, S2inv, j0s, z0s, fp_minus = prep_fast(
                    m, Nv, freqs, h, variable_grid=False, relative_scale=relative_scale
                )
                h_arr = np.diff(Nv)
                kink_index = -1
                kink_fraction = 0.0
                phi_re = 0.0
            # A background primitive may auto-select the relative S2 gauge
            # even when Nv itself is within float64.  Propagation and tail
            # assembly must use that same gauge.
            relative_scale = relative_scale or bool(
                getattr(m, "_fast_relative_background_required", False)
            )
            if getattr(m, "_fast_background_failure", None) is not None:
                m.fast_failure_reason = m._fast_background_failure
                break
            bad_primitive = _first_nonfinite_primitive((
                ("Phi_grid", Phi_grid),
                ("Phi_mid", Phi_mid),
                ("S2", S2),
                ("S2inv", S2inv),
            ))
            if bad_primitive is not None:
                name, index = bad_primitive
                m.fast_failure_reason = "nonfinite_background_primitive"
                m._fast_background_failure = m.fast_failure_reason
                m._fast_background_failure_detail = name
                m._fast_background_failure_index = index
                if name == "S2":
                    m._fast_background_failure_log_scale = float(
                        2.0 * (Phi_grid[index] - Nv[index] - Nv[0])
                    )
                elif name == "S2inv":
                    m._fast_background_failure_log_scale = float(
                        -(Phi_grid[index] - Nv[index] - Nv[0])
                    )
                break
            Phi_quarters = None
            if kink_split or transition_refine:
                panel_curvature_defect = (
                    _has_panel_curvature_defect(
                        Phi_grid, Phi_mid, kink_index, kink_fraction, _PHASE_CURVATURE_TOLERANCE
                    )
                    if sigma_exact
                    else bool(getattr(m, "_fast_panel_curvature_defect", False))
                )
                if panel_curvature_defect:
                    from .exact_background import fast_phi_s2_quarters

                    m._fast_quarter_sampling_masked = True
                    try:
                        Phi_quarters = fast_phi_s2_quarters(
                            m,
                            Nv,
                            m.cosmo_param["DN_eff"],
                            phi_grid=Phi_grid,
                            kink_index=kink_index,
                            kink_fraction=kink_fraction,
                            sigma_nodes=m.sigma,
                        )
                    finally:
                        m._fast_quarter_sampling_masked = False
                    if not np.isfinite(Phi_quarters).all():
                        m.fast_failure_reason = "nonfinite_background_primitive"
                        m._fast_background_failure = m.fast_failure_reason
                        m._fast_background_failure_detail = "Phi_quarters"
                        break
            terminal_log_scale = None
            if kink_split:
                from .exact_background import (
                    interpolate_thermal_closure,
                    thermal_closure_correction,
                )

                closure = thermal_closure_correction(m, m.cosmo_param["DN_eff"])
                if closure is not None:
                    # Match the integrated z at the Fast start to the same
                    # frozen initial condition used by the continuous model.
                    start_n = _thermal_start_coordinates(freqs, f_hor, Nv)
                    start_z = interpolate_thermal_closure(start_n, closure)
                    z0s = z0s + interpolate_thermal_closure(Nv[j0s], closure) - start_z
                    # Direct terminal moments use today's horizon normalization.
                    terminal_log_scale = -2.0 * (closure[1][-1] - start_z)
            z_today_by_mode = z0s + Phi_grid[-1] - Phi_grid[j0s]
            phase_weight = None
            if log_amplitude_mode:
                phase_weight = _phase_resolved_tail_weights(
                    z_today_by_mode, z_tail, enabled=True
                )
                # Allocate capture rows only when float64 amplitude scaling fails.
                # 仅在 float64 振幅缩放失效时分配相位捕获行。
                if np.any(phase_weight > 0.0):
                    if tail_state is None or tail_state.shape[0] != Nf:
                        tail_state = np.zeros((Nf, 4), dtype=np.float64)
                        tail_state[:, 3] = -1.0
            log_power_scale = None
            if (
                log_amplitude_mode
                and relative_scale
                and log_P_t is not None
                and (phase_weight is None or not np.any(phase_weight > 0.0))
            ):
                # Apply primordial power to the normalized mode state before
                # quadratic assembly. Restoring unit-power transfer moments
                # first can overflow even when the physical spectrum is finite.
                log_power_scale = log_P_t
            log_base_signal_out = (
                np.full(Nf, -math.inf, dtype=np.float64)
                if log_power_scale is not None
                else None
            )
            tail_z_by_mode = None
            adaptive_defer_below = getattr(
                m, "_fast_adaptive_handoff_below", _DEFAULT_ADAPTIVE_HANDOFF_BELOW
            )
            if adaptive_defer_below is None:
                adaptive_defer_below = _DEFAULT_ADAPTIVE_HANDOFF_BELOW
            if adaptive_defer_below is not None:
                candidate_tail_z = _adaptive_wkb_tail_thresholds(
                    z_today_by_mode,
                    z_tail,
                    adaptive_defer_below,
                    getattr(m, "_fast_adaptive_handoff_to", z_tail + 3.0),
                    phase_weight=phase_weight,
                )
                m._fast_nonadiabatic_handoff_selected = 0
                m._fast_nonadiabatic_handoff_unresolved = 0
                phase_values = (
                    np.empty(0, dtype=np.float64)
                    if phase_weight is None
                    else np.asarray(phase_weight, dtype=np.float64)
                )
                background_summary = getattr(
                    m, "_fast_wkb_global_summary", None
                )
                if background_summary is None:
                    summary_args = (False, True, 0.0, 0.0)
                else:
                    summary_args = (True, *background_summary)
                (
                    m._fast_nonadiabatic_handoff_selected,
                    m._fast_nonadiabatic_handoff_unresolved,
                ) = _defer_nonadiabatic_wkb_tails_kernel(
                    candidate_tail_z, z0s, j0s, Phi_grid, m.sigma,
                    phase_values, phase_weight is not None,
                    _WKB_ADIABATICITY_LIMIT,
                    *summary_args,
                )
                m._fast_adaptive_handoff_selected = int(np.count_nonzero(candidate_tail_z > z_tail))
                m._fast_adaptive_handoff_fraction = float(
                    np.mean(candidate_tail_z > z_tail)
                )
                if m._fast_adaptive_handoff_selected > 0:
                    tail_z_by_mode = candidate_tail_z
            assemble = 1 if outer_full_reuse else (0 if _iter == 0 else 1)
            mode_indices_to_solve = None
            reuse_cached_modes = bool(
                freq_grid == "adaptive"
                and frequency_refinement_reuse_pending
                and frequency_solution_cache is not None
                and not log_amplitude_mode
                and phase_weight is None
                and assemble == frequency_solution_cache["assemble"]
                and float(m.cosmo_param["DN_eff"])
                == frequency_solution_cache["DN_eff"]
                and n_coarse == frequency_solution_cache["n_coarse"]
                and h == frequency_solution_cache["h"]
                and z_tail == frequency_solution_cache["z_tail"]
                and phase_max == frequency_solution_cache["phase_max"]
                and col_step == frequency_solution_cache["col_step"]
                and relative_scale == frequency_solution_cache["relative_scale"]
                and kink_index == frequency_solution_cache["kink_index"]
                and kink_fraction == frequency_solution_cache["kink_fraction"]
                and phi_re == frequency_solution_cache["phi_re"]
                and np.array_equal(Nv, frequency_solution_cache["Nv"])
                and np.array_equal(f_hor, frequency_solution_cache["f_hor"])
                and np.array_equal(m.sigma, frequency_solution_cache["sigma"])
                and np.array_equal(Phi_grid, frequency_solution_cache["Phi_grid"])
                and np.array_equal(Phi_mid, frequency_solution_cache["Phi_mid"])
                and np.array_equal(S2, frequency_solution_cache["S2"])
                and np.array_equal(S2inv, frequency_solution_cache["S2inv"])
                and (
                    (h_arr is None and frequency_solution_cache["h_arr"] is None)
                    or (
                        h_arr is not None
                        and frequency_solution_cache["h_arr"] is not None
                        and np.array_equal(h_arr, frequency_solution_cache["h_arr"])
                    )
                )
                and (
                    (Phi_quarters is None and frequency_solution_cache["Phi_quarters"] is None)
                    or (
                        Phi_quarters is not None
                        and frequency_solution_cache["Phi_quarters"] is not None
                        and np.array_equal(
                            Phi_quarters, frequency_solution_cache["Phi_quarters"]
                        )
                    )
                )
            )
            desired_offset = int(np.min(j0s)) // col_step
            _fresh_buffers = False
            if (Ogw is None or Ogw.shape[0] != Nf or Ogw.shape[1] != n_coarse - buffer_offset
                    or desired_offset < buffer_offset):
                # Columns before the earliest mode start are identically zero.
                # 最早模态起点之前的列恒为零，其余列仍需清零。
                # Adaptive refinement can move the earliest start. Cached rows
                # retain their own offset and can be copied into the wider buffer.
                # 自适应加点可能前移起点，缓存行按各自偏移复制。
                if reuse_cached_modes:
                    buffer_offset = min(desired_offset, frequency_solution_cache["coarse_offset"])
                else:
                    buffer_offset = desired_offset
                Ogw = np.zeros((Nf, n_coarse - buffer_offset))
                Oj = np.zeros((Nf, n_coarse - buffer_offset))
                Opgw = np.zeros((Nf, n_coarse - buffer_offset))
                handoff_eps = np.full(Nf, -1.0)
                _fresh_buffers = True
            if reuse_cached_modes:
                old_freqs = frequency_solution_cache["freqs"]
                old_indices = np.searchsorted(-freqs, -old_freqs).astype(np.int64)
                old_indices_valid = (
                    old_indices.size <= Nf
                    and np.all(old_indices >= 0)
                    and np.all(old_indices < Nf)
                    and np.array_equal(freqs[old_indices], old_freqs)
                )
                cached_tail_z = frequency_solution_cache["tail_z_by_mode"]
                tail_z_matches = (
                    tail_z_by_mode is None and cached_tail_z is None
                ) or (
                    old_indices_valid
                    and tail_z_by_mode is not None
                    and cached_tail_z is not None
                    and np.array_equal(tail_z_by_mode[old_indices], cached_tail_z)
                )
                if (
                    old_indices_valid
                    and tail_z_matches
                ):
                    cache_column = frequency_solution_cache["coarse_offset"] - buffer_offset
                    if cache_column > 0:
                        Ogw[old_indices, :cache_column] = 0.0
                        Oj[old_indices, :cache_column] = 0.0
                        Opgw[old_indices, :cache_column] = 0.0
                    Ogw[old_indices, cache_column:] = frequency_solution_cache["Ogw"]
                    Oj[old_indices, cache_column:] = frequency_solution_cache["Oj"]
                    Opgw[old_indices, cache_column:] = frequency_solution_cache["Opgw"]
                    if handoff_eps is not None:
                        handoff_eps[old_indices] = frequency_solution_cache["handoff_eps"]
                    if tail_state is not None:
                        tail_state[old_indices] = frequency_solution_cache["tail_state"]
                    mode_indices_to_solve = np.setdiff1d(
                        np.arange(Nf, dtype=np.int64), old_indices, assume_unique=True
                    )
                else:
                    reuse_cached_modes = False
            if not reuse_cached_modes:
                frequency_refinement_reuse_pending = False
                frequency_solution_cache = None
            # phase_max caps the per-(sub-)step phase increment dTheta = e^z dh
            # (horizon-crossing adaptive step control); Sv supplies sigma at the
            # handoff node for the damping-corrected WKB amplitude, handoff_eps
            # receives the per-mode adiabaticity error |1.5*sigma-1|*e^{-z}.
            # phase_max 限制每个积分子步的相位增量 dTheta=e^z dh，用于地平线穿越处的自适应步长。
            # Sv 提供交接点的 sigma 以计算阻尼修正 WKB 振幅；handoff_eps 记录每个模的绝热误差
            # |1.5*sigma-1|*e^{-z}。
            # 首轮完整求解才能启用下面的稳定背景快捷路径；所有兼容路径继续保留
            # 历史上的首轮仅探测行为。
            solve_args = (
                Nv,
                Phi_grid,
                Phi_mid,
                S2,
                S2inv,
                j0s,
                z0s,
                P_t,
                ev_minus,
                fp_minus,
                fp_freq,
                assemble,
                n_coarse,
                col_step,
                h,
                z_tail,
                Ogw,
                Oj,
                Opgw,
                h_arr,
                m.sigma,
                phase_max,
                handoff_eps,
            )
            if kink_split or (transition_refine and h_arr is None):
                if h_arr is None and h_final <= 0.0:
                    h_final = float(Nv[-1] - Nv[-2])
                elif h_arr is not None:
                    h_final = 0.0
            else:
                kink_index, kink_fraction, phi_re, h_final = -1, 0.0, 0.0, 0.0
            solve_args += (
                kink_index,
                kink_fraction,
                phi_re,
                h_final,
                phase_weight,
                _phase_tail_state_for_weights(phase_weight, tail_state),
            )
            # 只有背景与频率/时间网格都稳定时才可复用传播缓冲；网格变化会清空缓冲。
            # Recompute propagation when grid-dependent buffers were rebuilt.
            if (
                log_amplitude_mode or _fresh_buffers
                or not (outer_background_stable and grid_same and _iter > 0)
            ):
                # 刚由 np.zeros 分配的全零缓冲无需再次清零。
                if assemble and not _fresh_buffers:
                    # 外层背景更新后 horizon 起点可能发生微小移动；清空起点之前的列，
                    # 避免上一次探测结果泄漏到新的完整积分中。
                    Ogw.fill(0.0)
                    Oj.fill(0.0)
                    Opgw.fill(0.0)
                if tail_state is not None:
                    tail_state[:, 3] = -1.0
                quarter_kwargs = (
                    {} if Phi_quarters is None
                    else {"Phi_quarters": Phi_quarters}
                )
                kernel_kwargs = dict(quarter_kwargs)
                kernel_kwargs["coarse_offset"] = buffer_offset
                if h_arr is None and kink_index >= 0 and kink_split:
                    layout = _superhorizon_collocation_layout(float(h), int(col_step))
                    if layout is not None:
                        kernel_kwargs["superhorizon_layout"] = layout
                        summary = getattr(m, "_fast_wkb_global_summary", None)
                        max_rate = (
                            summary[2] if summary is not None
                            else float(np.max(np.abs(1.5 * m.sigma - 1.0)))
                        )
                        # The damping rate is 2 in the normalized system.
                        # 中文：背景变化超过阻尼尺度时检查长块插值。
                        kernel_kwargs["protect_collocation"] = max_rate > 2.0 + 1e-12
                if terminal_log_scale is not None:
                    kernel_kwargs["terminal_log_scale"] = terminal_log_scale
                if Phi_quarters is not None:
                    from .exact_background import present_phase_coefficients

                    present_phase = present_phase_coefficients(
                        m, Nv, Phi_grid, Phi_mid, _PHASE_CURVATURE_TOLERANCE
                    )
                    if present_phase is not None:
                        kernel_kwargs["present_phase"] = present_phase
                if log_power_scale is not None:
                    kernel_kwargs["log_power_scale"] = log_power_scale
                    kernel_kwargs["log_base_signal_out"] = log_base_signal_out
                if mode_indices_to_solve is None:
                    if relative_scale:
                        solve_kernel(
                            *solve_args,
                            z_tail_by_mode=tail_z_by_mode,
                            relative_background=(Phi_grid - Nv, f_hor),
                            geometric_freqs=freqs,
                            **kernel_kwargs,
                        )
                    elif tail_z_by_mode is None:
                        solve_kernel(*solve_args, **kernel_kwargs)
                    else:
                        solve_kernel(
                            *solve_args,
                            z_tail_by_mode=tail_z_by_mode,
                            **kernel_kwargs,
                        )
                elif mode_indices_to_solve.size:
                    if relative_scale:
                        kernel_kwargs["relative_background"] = (Phi_grid - Nv, f_hor)
                        kernel_kwargs["geometric_freqs"] = freqs
                    if tail_z_by_mode is not None:
                        kernel_kwargs["z_tail_by_mode"] = tail_z_by_mode
                    _solve_kernel_mode_subset(
                        solve_args, mode_indices_to_solve, **kernel_kwargs
                    )
                if (
                    freq_grid == "adaptive"
                    and not log_amplitude_mode
                    and phase_weight is None
                ):
                    frequency_solution_cache = {
                        "DN_eff": float(m.cosmo_param["DN_eff"]),
                        "assemble": assemble,
                        "n_coarse": n_coarse,
                        "coarse_offset": buffer_offset,
                        "h": h,
                        "z_tail": z_tail,
                        "phase_max": phase_max,
                        "col_step": col_step,
                        "relative_scale": relative_scale,
                        "kink_index": kink_index,
                        "kink_fraction": kink_fraction,
                        "phi_re": phi_re,
                        "Nv": np.asarray(Nv).copy(),
                        "f_hor": np.asarray(f_hor).copy(),
                        "sigma": np.asarray(m.sigma).copy(),
                        "Phi_grid": np.asarray(Phi_grid).copy(),
                        "Phi_mid": np.asarray(Phi_mid).copy(),
                        "S2": np.asarray(S2).copy(),
                        "S2inv": np.asarray(S2inv).copy(),
                        "h_arr": None if h_arr is None else np.asarray(h_arr).copy(),
                        "Phi_quarters": (
                            None
                            if Phi_quarters is None
                            else np.asarray(Phi_quarters).copy()
                        ),
                        "freqs": np.asarray(freqs).copy(),
                        "tail_z_by_mode": (
                            None
                            if tail_z_by_mode is None
                            else np.asarray(tail_z_by_mode).copy()
                        ),
                        "Ogw": Ogw,
                        "Oj": Oj,
                        "Opgw": Opgw,
                        "handoff_eps": handoff_eps,
                        "tail_state": tail_state,
                    }
                    frequency_refinement_reuse_pending = False
                elif reuse_cached_modes:
                    frequency_refinement_reuse_pending = False
            if log_amplitude_mode:
                if not (
                    np.isfinite(Ogw).all()
                    and np.isfinite(Oj).all()
                    and np.isfinite(Opgw).all()
                ):
                    m.fast_failure_reason = "nonfinite"
                    if freq_grid == "goal":
                        m.fast_failure_detail = "goal_log_amplitude_transfer_nonfinite"
                    break
                if log_power_scale is not None:
                    if np.isnan(log_base_signal_out).any() or np.isposinf(log_base_signal_out).any():
                        m.fast_failure_reason = "nonfinite"
                        break
                    if np.any(log_base_signal_out > _LOG_MAX_FLOAT):
                        m.fast_failure_reason = "nonrepresentable_output"
                        m.fast_failure_detail = "final_spectrum_overflow"
                        break
                    if np.any(log_base_signal_out < _LOG_MIN_SUBNORMAL):
                        m.fast_failure_reason = "nonrepresentable_output"
                        m.fast_failure_detail = "final_spectrum_underflow"
                        break
                    log10_base_signal_today = log_base_signal_out / math.log(10.0)
                    base_signal_today = None
                else:
                    base_signal_today = _terminal_base_signal(
                        Ogw[:, -1], Oj[:, -1], Opgw[:, -1], handoff_eps
                    )
                    if not np.isfinite(base_signal_today).all():
                        m.fast_failure_reason = "nonfinite"
                        break
                    if np.any(base_signal_today <= 0.0):
                        # A nonzero transfer must stay positive in log scaling:
                        # 非零张量传递量进入对数缩放前必须保持正值。
                        m.fast_failure_reason = "nonpositive_log_amplitude_transfer"
                        break
                    log10_base_signal_today = np.full(Nf, -np.inf, dtype=np.float64)
                    log10_base_signal_today[:] = np.log10(base_signal_today)
                log10_base_signal_before_phase = log10_base_signal_today.copy()
            if phase_weight is not None and tail_state is not None:
                active_phase_modes = (phase_weight > 0.0) & (tail_state[:, 3] >= 0.0)
                if np.any(active_phase_modes):
                    phase_start = int(np.min(tail_state[active_phase_modes, 3]))
                    phase_suffix = _phase_integral_suffix(
                        Nv[phase_start:], Phi_grid[phase_start:]
                    )
                    # Blend before the fixed-point map: 映射求根前混合尾部相位。
                    _apply_phase_resolved_terminal(
                        Ogw, Oj, Opgw, phase_weight, tail_state, S2, Nv,
                        Phi_grid, z_tail, j0s, z0s, log10_base_signal_today,
                        phase_start, phase_suffix,
                    )
            if log_amplitude_mode:
                phase_changed = log10_base_signal_today != log10_base_signal_before_phase
                if np.any(phase_changed):
                    base_signal_today[phase_changed] = np.power(
                        10.0, log10_base_signal_today[phase_changed]
                    )
                if log_power_scale is None:
                    _scale_frequency_rows_by_log(Ogw, log_P_t)
                    _scale_frequency_rows_by_log(Oj, log_P_t)
                    _scale_frequency_rows_by_log(Opgw, log_P_t)
            if frequency_quadrature == "simpson":
                g2_last = (
                    np.dot(W_support_last, (Ogw[integration_indices, -1] - Oj[integration_indices, -1])[::-1]) * ln10
                )
            elif frequency_quadrature == "pchip":
                # 单次 PCHIP 拟合同时给出全程积分与逐区间积分；收敛判定、
                # 循环后的 g2c[-1] 与局部求积 estimator 复用同一次拟合。
                # 热路径使用向量化封闭式积分核，参考实现仍是 scipy 拟合。
                _pchip_integrand = Ogw[integration_indices, -1] - Oj[integration_indices, -1]
                if phase_weight is not None:
                    pchip_breakdown = _rebuild_pchip_terminal_map(
                        Ogw, Oj, integration_indices, integration_freqs
                    )
                    g2_last = pchip_breakdown[0] * ln10
                elif np.isfinite(_pchip_integrand).all():
                    # Preserve the original common-path shape: 保持普通路径的原始热路径结构。
                    _pchip_local = _pchip_integrals_vectorized(
                        integration_freqs, _pchip_integrand
                    )
                    pchip_breakdown = (float(np.sum(_pchip_local)), _pchip_local)
                    g2_last = pchip_breakdown[0] * ln10
                else:
                    # 非有限输入会让向量化核 fail-loud；这里改为让 NaN 传播到
                    # 下方统一 guard，与 Simpson 路径保持相同失败语义。
                    g2_last = float("nan")
            else:
                g2_last = (
                    integrate_frequency_quadrature(
                        integration_freqs,
                        (Ogw[integration_indices, -1] - Oj[integration_indices, -1]),
                        frequency_quadrature,
                    )
                    * ln10
                )
            if log_power_scale is not None:
                g2_last = _integrate_log_scaled_dn_map(
                    integration_freqs,
                    np.ones(integration_indices.size, dtype=np.float64),
                    log_base_signal_out[integration_indices],
                    frequency_quadrature,
                    ln10,
                    1.0,
                    W_support_last,
                )
            DN_gw_new = gp.Neff0 * g2_last / Omega_nu
            if log_amplitude_mode and log_power_scale is None:
                DN_gw_new = _integrate_log_scaled_dn_map(
                    integration_freqs,
                    base_signal_today[integration_indices],
                    log_P_t[integration_indices],
                    frequency_quadrature,
                    ln10,
                    gp.Neff0 / Omega_nu,
                    W_support_last,
                )
            if not math.isfinite(DN_gw_new):
                m.fast_failure_reason = "nonfinite"
                print("SGWB_iter_fast: non-finite DN_gw_new, aborting.")
                break
            if log_amplitude_mode and DN_gw_new == 0.0:
                m.fast_failure_reason = "tensor_amplitude_underflow"
                m.fast_failure_detail = "dn_gw_integral_underflow"
                break
            if log_amplitude_mode:
                min_subnormal = np.nextafter(0.0, 1.0)
                half_ulp_ratio = 0.5 * (min_subnormal / DN_gw_new)
                if half_ulp_ratio >= 1.0 or half_ulp_ratio / (1.0 - half_ulp_ratio) > tol:
                    m.fast_failure_reason = "tensor_amplitude_underflow"
                    m.fast_failure_detail = "dn_gw_root_quantization"
                    break
            # 仅用新计算的传播映射估计局部反馈，避免复用结果产生零斜率。
            if (not kink_split or primitive_dn == float(m.cosmo_param["DN_eff"])) and not (
                outer_background_stable and grid_same and _iter > 0 and not log_amplitude_mode
            ):
                fresh_dn = float(m.cosmo_param["DN_eff"])
                if (feedback_slope is None and feedback_last_dn is not None
                    and abs(fresh_dn - feedback_last_dn) > _FEEDBACK_SECANT_MIN_SPAN * max(1.0, abs(fresh_dn))):
                    feedback_slope = (DN_gw_new - feedback_last_map) / (fresh_dn - feedback_last_dn)
                feedback_last_dn, feedback_last_map = fresh_dn, DN_gw_new
            if physical_guard and DN_eff_orig + DN_gw_new > 5:
                m.fast_failure_reason = "shared_Neff_guard"
                print("SGWB_iter_fast: total N_eff too large, aborting.")
                break
            if freq_grid == "adaptive" and not adaptive_done:
                # Quadrature-weighted frequency refinement: PCHIP second
                # derivative of log10(Omega_GW) estimates the local interval
                # interpolation error |y''| h^2 / 8; weighting by the local
                # integrand share 0.5(Om_i+Om_{i+1}) h_i / sum(w) makes the
                # criterion sensitive to the Delta N_eff integral, not to
                # weightless low-amplitude tail structure.
                # 频率加密判据按对 Delta N_eff 积分的贡献加权：用 PCHIP 对 log10(Omega_GW)
                # 的二阶导数估计区间插值误差，再乘以该区间的积分权重份额；这样低幅值尾部
                # 不会仅因局部曲率较大而主导加密判定。
                if log_power_scale is None:
                    Om_cur = np.maximum(Ogw[:, -1] - Oj[:, -1], 1e-300)
                    lo_cur = np.log10(Om_cur)
                else:
                    lo_cur = log10_base_signal_today
                    with np.errstate(under="ignore"):
                        Om_cur = np.exp(
                            (log10_base_signal_today - np.max(log10_base_signal_today))
                            * math.log(10.0)
                        )
                srt = np.argsort(freqs)
                x = freqs[srt]
                y = lo_cur[srt]
                Om = Om_cur[srt]
                from scipy.interpolate import PchipInterpolator

                c2 = np.abs(np.asarray(PchipInterpolator(x, y).derivative(2)(x)))
                hh = np.diff(x)
                err_i = c2[:-1] * hh * hh / 8.0
                w_i = 0.5 * (Om[:-1] + Om[1:]) * hh
                wsum = float(np.sum(w_i))
                frac_i = err_i * w_i / wsum if wsum > 0 else np.zeros_like(err_i)
                freq_grid_error = float(np.max(frac_i)) if frac_i.size else 0.0
                if freq_grid_error > freq_grid_target and adaptive_grid.size < freq_grid_max_points:
                    mids = 0.5 * (x[:-1] + x[1:])
                    add = mids[frac_i > freq_grid_target]
                    if add.size:
                        room = freq_grid_max_points - int(adaptive_grid.size)
                        if room <= 0:
                            adaptive_done = True
                        else:
                            add = np.sort(add)
                            if add.size > room:
                                add = add[np.linspace(0, add.size - 1, room).astype(int)]
                            adaptive_grid = np.unique(np.concatenate([adaptive_grid, add]))
                            frequency_refinement_reuse_pending = True
                            continue
                adaptive_done = True
            # Compare the map difference directly. The ratio is undefined at
            # the valid zero-total-radiation, zero-tensor boundary.
            total_previous = gp.Neff0 + DN_eff_orig + DN_gw_list[-1]
            map_difference = abs(DN_gw_new - DN_gw_list[-1])
            if (map_difference < tol * abs(total_previous)
                    or (total_previous == 0.0 and map_difference == 0.0 and tol > 0.0)):
                if assemble == 0:
                    # 首轮探测只填充计算 DN_gw 所需的末列；即使探测已收敛，
                    # 仍需再做一次完整求解，补齐 m.g2/m.w2 所需的中间列。
                    m.cosmo_param["DN_eff"] = DN_eff_orig + DN_gw_new
                    DN_gw_list.append(DN_gw_new)
                    continue
                converged = True
                break
            if DN_gw_new > DN_gw_list[-1] > DN_gw_min and DN_gw_max >= DN_gw_list[-1]:
                DN_gw_min = DN_gw_list[-1]
            elif DN_gw_new < DN_gw_list[-1] < DN_gw_max and DN_gw_min <= DN_gw_list[-1]:
                DN_gw_max = DN_gw_list[-1]
            if 0 < DN_gw_min <= DN_gw_max < 10:
                DN_gw_new = (DN_gw_min + DN_gw_max) / 2
            m.cosmo_param["DN_eff"] = DN_eff_orig + DN_gw_new
            DN_gw_list.append(DN_gw_new)
        else:
            m.fast_failure_reason = "max_iter"
            print("SGWB_iter_fast: did not converge within %d iterations." % MAX_ITER)
    finally:
        if config.parallel_chunksize is not None:
            set_parallel_chunksize(parallel_chunksize_before)
        if derived_cache_was_enabled:
            m._fast_derived_cache_enabled = True
        else:
            try:
                delattr(m, "_fast_derived_cache_enabled")
            except AttributeError:
                pass
            try:
                delattr(m, "_fast_derived_cache_key")
                delattr(m, "_fast_derived_cache")
            except AttributeError:
                pass
        if config.threads is not None and config.threads != thread_before:
            set_num_threads(thread_before)
        if not converged:
            m.cosmo_param["DN_eff"] = DN_eff_orig
            m.DN_eff_orig = None
            m.SGWB_converge = False
    if not converged:
        if m.fast_failure_reason is None:
            m.fast_failure_reason = "failed"
        return None
    m.cosmo_param["DN_eff"] = DN_eff_orig + DN_gw_new
    m.DN_eff_orig = DN_eff_orig
    m.SGWB_converge = True
    m.hubble = math.log10(2 * math.pi) + f_hor + (Nv[-1] - Nv) / gp.ln10
    j_hi = np.searchsorted(j0s, idx_out, side="right") - 1
    g2c = np.zeros(n_coarse)
    w2c = np.zeros(n_coarse)
    int_SGWB_W(Nf, n_coarse, j_hi.astype(np.int64), Wmat, Ogw, Oj, Opgw, g2c, w2c, ln10, buffer_offset)
    if frequency_quadrature == "simpson":
        g2c[-1] = np.dot(W_support_last, (Ogw[integration_indices, -1] - Oj[integration_indices, -1])[::-1]) * ln10
    elif pchip_breakdown is not None:
        g2c[-1] = pchip_breakdown[0] * ln10
    else:
        g2c[-1] = (
            integrate_frequency_quadrature(
                integration_freqs, (Ogw[integration_indices, -1] - Oj[integration_indices, -1]), frequency_quadrature
            )
            * ln10
        )
    g2_fine = np.empty(nv)
    w2_fine = np.empty(nv)
    pchip_fine(idx_out.astype(np.float64), g2c, nv, g2_fine)
    pchip_fine(idx_out.astype(np.float64), w2c, nv, w2_fine)
    m.g2 = g2_fine
    m.w2 = w2_fine
    dn_gw_log_scale = 2 * (f_hor - f_hor[-1]) * gp.ln10 + 2 * (Nv - Nv[-1])
    if not np.isfinite(dn_gw_log_scale).all() or not np.isfinite(g2_fine).all():
        m.fast_failure_reason = "nonfinite"
        m.fast_failure_detail = "dn_gw_history_input"
        return None
    if np.any(dn_gw_log_scale >= _LOG_MAX_FLOAT) or np.any(
        dn_gw_log_scale < _LOG_MIN_SUBNORMAL
    ):
        m.DN_gw = _scale_array_by_log_exponent(
            g2_fine,
            dn_gw_log_scale,
            math.log(gp.Neff0 / Omega_nu),
            gp.Neff0,
            Omega_nu,
        )
    else:
        m.DN_gw = gp.Neff0 * np.multiply(g2_fine, np.exp(dn_gw_log_scale)) / Omega_nu
    if np.isnan(m.DN_gw).any():
        m.fast_failure_reason = "nonfinite"
        m.fast_failure_detail = "dn_gw_history_nan"
        return None
    if np.isinf(m.DN_gw).any():
        m.fast_failure_reason = "nonrepresentable_output"
        m.fast_failure_detail = "dn_gw_history_overflow"
        return None
    if log_amplitude_mode:
        m.DN_gw[-1] = DN_gw_new
    m.Ogw_today = Ogw[:, -1].copy()
    m.Opgw_today = Opgw[:, -1].copy()
    m.Oj_today = Oj[:, -1].copy()
    if zero_tensor_limit:
        m.log10OmegaGW = np.full(m.Ogw_today.shape, -np.inf, dtype=np.float64)
    elif log_amplitude_mode and log_power_scale is not None:
        m.log10OmegaGW = log_base_signal_out / math.log(10.0)
    elif (
        log_amplitude_mode
        and log_power_scale is None
        and log10_base_signal_today is not None
    ):
        m.log10OmegaGW = log10_base_signal_today + log_P_t / math.log(10.0)
    else:
        final_spectrum = m.Ogw_today - m.Oj_today
        if not np.isfinite(final_spectrum).all():
            m.fast_failure_reason = "nonfinite_spectrum"
            m.cosmo_param["DN_eff"] = DN_eff_orig
            m.DN_eff_orig = None
            m.SGWB_converge = False
            return None
        if np.any(final_spectrum < 0.0):
            m.fast_failure_reason = "nonpositive_spectrum"
            m.cosmo_param["DN_eff"] = DN_eff_orig
            m.DN_eff_orig = None
            m.SGWB_converge = False
            return None
        if np.any(final_spectrum == 0.0):
            if np.any((m.Ogw_today == 0.0) & (m.Oj_today == 0.0)):
                m.fast_failure_reason = "nonrepresentable_output"
                m.fast_failure_detail = "final_spectrum_underflow"
            else:
                m.fast_failure_reason = "nonpositive_spectrum"
            m.cosmo_param["DN_eff"] = DN_eff_orig
            m.DN_eff_orig = None
            m.SGWB_converge = False
            return None
        m.log10OmegaGW = np.log10(final_spectrum)
    m.kappa_r = m.cosmo_param["DN_eff"] * 7 / 8 * (4 / 11) ** (4 / 3) * gp.z_ratio**4
    # Local a-posteriori quadrature error: Richardson estimate from the
    # Simpson-vs-trapezoid difference on the final frequency grid,
    # |I_simp - I_trap|/15 (standard result for a smooth integrand).
    # 在最终频率网格上比较 Simpson 与梯形积分，并以差值除以 15 估算局部求积误差。
    _Om = m.Ogw_today - m.Oj_today
    _support_Om = _Om[integration_indices]
    _support_rev = _support_Om[::-1]
    _I_simp = float(np.dot(W_support_last, _support_rev)) * ln10
    _hf = np.diff(np.flip(integration_freqs))
    _wt = np.empty(integration_freqs.size)
    if integration_freqs.size == 2:
        _wt[0] = 0.5 * _hf[0]
        _wt[1] = 0.5 * _hf[0]
    else:
        _wt[0] = 0.5 * _hf[0]
        _wt[-1] = 0.5 * _hf[-1]
        _wt[1:-1] = 0.5 * (_hf[:-1] + _hf[1:])
    _I_trap = float(np.dot(_wt, _support_rev)) * ln10
    if frequency_quadrature != "simpson":
        # The interval sum is deliberately conservative: cancellation between
        # local candidate and Simpson differences is not allowed to hide a
        # potentially large local quadrature contribution.
        # 区间误差按绝对贡献保守累加，避免局部候选项与 Simpson 差值相互抵消，
        # 掩盖可能较大的局部求积误差。
        _local_err, _local_candidate, _local_baseline = estimate_frequency_quadrature_local(
            integration_freqs,
            _support_Om,
            frequency_quadrature,
            candidate_intervals=(None if pchip_breakdown is None else pchip_breakdown[1]),
        )
        m.quadrature_error_local_by_interval = _local_err * ln10
        m.quadrature_error_estimator_method = frequency_quadrature
        _I_estimate = float(np.sum(_local_err)) * ln10
        m.quadrature_error_estimator_max_rel = float(np.max(_local_err)) * ln10 / max(abs(_I_simp), 1e-300)
    else:
        m.quadrature_error_local_by_interval = np.zeros(integration_freqs.size - 1, dtype=np.float64)
        m.quadrature_error_estimator_method = "simpson_trapezoid"
        m.quadrature_error_estimator_max_rel = 0.0
        # Richardson's Simpson/trapezoid embedded pair is the cheap default
        # estimator; it remains unchanged for the formal fast path.
        # 正式 fast 路径继续使用轻量的 Simpson/梯形嵌入式估计器，误差取两者积分绝对差的 1/15。
        _I_estimate = abs(_I_simp - _I_trap) / 15.0
    m.estimated_DN_quadrature_error = gp.Neff0 * _I_estimate / Omega_nu
    m.estimated_DN_quadrature_error_rel = _I_estimate / max(abs(_I_simp), 1e-300)
    if frequency_quadrature != "simpson":
        m.quadrature_error_local = m.estimated_DN_quadrature_error_rel
    else:
        m.quadrature_error_local = abs(_I_simp - _I_trap) / 15.0 / max(abs(_I_simp), 1e-300)
    # Local floating-point/cancellation: Ogw = Oj + remainder near the peak;
    # eps64 * max|Oj|/|Ogw-Oj| bounds the relative subtraction error.
    # 峰值附近 Ogw = Oj + remainder 会发生相减消去；该比值估计舍入误差相对于余项的放大。
    _num = float(np.max(np.abs(m.Oj_today) / np.maximum(np.abs(_Om), 1e-300)))
    m.cancellation_ratio = _num
    m.floating_point_error = 2.2e-16 * _num + 2.2e-16 * math.sqrt(Nf)
    # Physics telemetry for the Cobaya adapter / error budget:
    # handoff_eps = per-mode adiabaticity error at the WKB handoff node,
    # z_tail_used/phase_max_used = the frozen-tail threshold and the max
    # phase increment that were actually used, freq_grid_* = the adaptive
    # frequency-grid status (used builder, final quadrature-weighted error
    # estimate, point count).
    # 以下物理遥测供 Cobaya 适配器和误差预算读取：handoff_eps 是交接点的逐模绝热误差；
    # z_tail_used 和 phase_max_used 记录实际使用的尾部阈值与相位步长上限；freq_grid_* 记录
    # 网格构造器、最终加权误差估计和频点数。
    m.handoff_eps = np.asarray(handoff_eps)
    m.z_tail_used = z_tail
    m.phase_max_used = phase_max
    m.freq_grid_requested = freq_grid_requested
    m.freq_grid_used = freq_grid_effective
    m.freq_grid_error = float(freq_grid_error)
    m.freq_grid_n = int(Nf)
    m.freq_res_used = float(freq_res)
    m.sigma_exact_used = bool(sigma_exact)
    m.frequency_quadrature_used = frequency_quadrature
    m.transition_refine_used = bool(transition_refine)
    m.kink_split_used = bool(kink_split)
    m.kink_split_index = int(kink_index)
    m.kink_split_fraction = float(kink_fraction)
    m.outer_full_reuse_used = bool(outer_full_reuse and outer_background_stable)
    m.dn_converged_delta = abs(DN_gw_new - DN_gw_list[-1])
    return m


def SGWB_iter_fast(
    m,
    tol=1e-4,
    freq_res=1.0,
    sigma_exact=None,
    transition_refine=False,
    kink_split=None,
    freq_grid=None,
    config=None,
    freq_grid_target=3e-4,
    freq_grid_max_points=1500,
    eval_freqs=None,
    frequency_quadrature="pchip",
    physical_guard=False,
):
    """Run the fast solver with an isolated configuration snapshot.

    ``frequency_quadrature`` defaults to ``'pchip'`` (shape-preserving
    frequency integral, see `_SGWB_iter_fast_impl`); pass ``'simpson'`` to
    reproduce the pre-switch numbers.

    Numba's thread mask is local to the calling Python thread. The ``workqueue``
    backend itself is not thread-safe, so calls are serialized until a
    thread-safe backend (TBB or OpenMP) is initialized. Legacy calls without
    an explicit config also remain serialized with one another.

    ``transition_refine=True`` selects the validation-only variable-grid path.
    It inserts the reheating boundary as an exact node and uses ``h`` divided by
    ``transition_refine_factor`` within the configured radius, measured in e-folds.
    The formal ``fast`` profile instead uses the exact uniform-grid kink split.
    If ``sigma_exact`` is omitted, transition refinement recomputes primitives
    from the continuous background; pass ``sigma_exact=False`` to opt out.
    ``kink_split`` accepts ``True`` or ``False``; ``None`` uses the resolved configuration value.

    中文：低层 fast 求解器接收隔离的配置快照；频率积分默认用 PCHIP，也可显式选 Simpson。
    Numba 的线程掩码属于调用线程；workqueue 后端不支持并发并行调用，因此该后端下整个求解期间持锁。
    线程层尚未初始化时也保守加锁；TBB/OpenMP 初始化后，显式配置调用可并行执行。
    ``transition_refine=True`` 选择仅用于验证的可变步长路径：将再加热边界插入为精确节点，
    并在配置的半径（单位为 e-fold）内使用 ``h / transition_refine_factor`` 步长。正式 ``fast`` 档位仍使用精确均匀网格 kink 拆分。
    未传入 ``sigma_exact`` 时，转折细化路径默认按连续背景重算原函数；显式传 ``False`` 可保留节点快速原函数。
    ``kink_split`` 只能为 ``True`` 或 ``False``；传入 ``None`` 时使用解析后的配置值。
    """
    if config is not None and not isinstance(config, FastSolverConfig):
        raise TypeError("config must be a FastSolverConfig")
    if kink_split is not None and not isinstance(kink_split, bool):
        raise TypeError("kink_split must be a bool or None, got %r" % kink_split)
    if not isinstance(physical_guard, bool):
        raise TypeError("physical_guard must be a bool, got %r" % physical_guard)
    lock = _NUMBA_CONFIG_LOCK if config is None or not _numba_layer_is_threadsafe() else nullcontext()
    with lock:
        requested_grid = freq_grid
        if requested_grid is None:
            requested_grid = config.freq_grid if config is not None else get_config().freq_grid
        result = _SGWB_iter_fast_impl(
            m,
            tol=tol,
            freq_res=freq_res,
            sigma_exact=sigma_exact,
            transition_refine=transition_refine,
            kink_split=kink_split,
            freq_grid=freq_grid,
            config=config,
            freq_grid_target=freq_grid_target,
            freq_grid_max_points=freq_grid_max_points,
            eval_freqs=eval_freqs,
            frequency_quadrature=frequency_quadrature,
            physical_guard=physical_guard,
        )
        if (
            result is not None
            or requested_grid != "goal"
            or m.fast_failure_reason != "nonfinite"
            or m.fast_failure_detail != "goal_log_amplitude_transfer_nonfinite"
        ):
            return result

        result = _SGWB_iter_fast_impl(
            m,
            tol=tol,
            freq_res=freq_res,
            sigma_exact=sigma_exact,
            transition_refine=transition_refine,
            kink_split=kink_split,
            freq_grid="adaptive",
            config=config,
            freq_grid_target=min(float(freq_grid_target), 1.0e-6),
            freq_grid_max_points=freq_grid_max_points,
            eval_freqs=eval_freqs,
            frequency_quadrature=frequency_quadrature,
            physical_guard=physical_guard,
        )
        if result is m:
            m.freq_grid_requested = requested_grid
            m.freq_grid_used = "adaptive"
        return result


def _phase_tail_state_for_weights(phase_weight, tail_state):
    """Pass tail capture storage only when its phase weights are available."""
    return tail_state if phase_weight is not None else None
