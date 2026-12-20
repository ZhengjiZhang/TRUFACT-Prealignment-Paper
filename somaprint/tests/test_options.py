# -*- coding: utf-8 -*-
"""
Standalone tests for somaprint.options.

Run directly (no pytest needed):
    python -m somaprint.tests.test_options

Or with pytest:
    pytest somaprint/tests/test_options.py -v
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

# Make the parent (TEASER2D_lite) importable when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from somaprint import SomaprintOptions, default_options, SomaprintScaledOptions


# ---------------------------------------------------------------------------
# tiny test harness — no framework required
# ---------------------------------------------------------------------------

_PASSED = 0
_FAILED = 0

def check(name: str, cond: bool, detail: str = "") -> None:
    global _PASSED, _FAILED
    if cond:
        _PASSED += 1
        print(f"  ✓ {name}")
    else:
        _FAILED += 1
        print(f"  ✗ {name}   {detail}")
        raise AssertionError(f"{name}: {detail}")


def check_raises(name: str, fn, exc_type=Exception) -> None:
    global _PASSED, _FAILED
    try:
        fn()
    except exc_type:
        _PASSED += 1
        print(f"  ✓ {name}   (raised {exc_type.__name__})")
    except Exception as e:  # noqa: BLE001
        _FAILED += 1
        print(f"  ✗ {name}   wrong exception: {type(e).__name__}: {e}")
        raise AssertionError(
            f"{name}: expected {exc_type.__name__}, got {type(e).__name__}: {e}"
        ) from e
    else:
        _FAILED += 1
        print(f"  ✗ {name}   no exception raised")
        raise AssertionError(f"{name}: expected {exc_type.__name__}, no exception raised")


# ---------------------------------------------------------------------------
# T1: defaults match MATLAB
# ---------------------------------------------------------------------------
def test_defaults_match_matlab():
    print("\n[T1] Default values match MATLAB GetDefaultOption.m")
    opts = default_options()
    check("nitermax = 10",     opts.nitermax == 10)
    check("nitermin = 3",      opts.nitermin == 3)
    check("n_vec1 = 15",       opts.n_vec1 == 15)
    check("n_vec2 = 10",       opts.n_vec2 == 10)
    check("n_vec3 = 10",       opts.n_vec3 == 10)
    check("p_sum1 = 0.66",     math.isclose(opts.p_sum1, 0.66))
    check("p_sum2 = 1.0",      math.isclose(opts.p_sum2, 1.0))
    check("sigma_um = 100",    math.isclose(opts.sigma_um, 100.0))
    check("sigma2_um = 100",   math.isclose(opts.sigma2_um, 100.0))
    check("anchorsigma_um=250",math.isclose(opts.anchorsigma_um, 250.0))
    check("pixellength=1.31",  math.isclose(opts.pixellength_um, 1.31))
    check("lr_first = 0.05",   math.isclose(opts.lr_first, 0.05))
    check("lr_rest = 0.05",    math.isclose(opts.lr_rest, 0.05))
    check("method = 1",        opts.method == 1)
    check("backend = 'cpu'",   opts.backend == "cpu")


# ---------------------------------------------------------------------------
# T2: μm → px scaling
# ---------------------------------------------------------------------------
def test_scaled_conversion():
    print("\n[T2] scaled() converts μm → px correctly")
    opts = SomaprintOptions(pixellength_um=1.31)
    s = opts.scaled()
    check("returns SomaprintScaledOptions", isinstance(s, SomaprintScaledOptions))
    check("sigma_px       ≈ 100/1.31 = 76.336",
          math.isclose(s.sigma_px, 100.0/1.31, rel_tol=1e-9),
          f"got {s.sigma_px}")
    check("sigma2_px      ≈ 100/1.31",
          math.isclose(s.sigma2_px, 100.0/1.31, rel_tol=1e-9),
          f"got {s.sigma2_px}")
    check("anchorsigma_px ≈ 250/1.31 = 190.840",
          math.isclose(s.anchorsigma_px, 250.0/1.31, rel_tol=1e-9),
          f"got {s.anchorsigma_px}")

    # different pixel size
    opts2 = SomaprintOptions(pixellength_um=0.5)
    s2 = opts2.scaled()
    check("pixellength=0.5 → sigma_px=200",
          math.isclose(s2.sigma_px, 200.0),
          f"got {s2.sigma_px}")

    check("scaled result is frozen (immutable)",
          getattr(SomaprintScaledOptions, "__dataclass_params__").frozen)


# ---------------------------------------------------------------------------
# T3: to_dict / from_dict round trip
# ---------------------------------------------------------------------------
def test_dict_roundtrip():
    print("\n[T3] to_dict / from_dict round-trip")
    opts = SomaprintOptions(
        pixellength_um=0.66, n_vec1=20, sigma_um=150.0, backend="cpu"
    )
    d = opts.to_dict()
    check("to_dict returns dict", isinstance(d, dict))
    check("contains pixellength_um", "pixellength_um" in d)
    check("contains sigma_um",      "sigma_um" in d)

    reborn = SomaprintOptions.from_dict(d)
    check("round-trip equality", reborn == opts)

    # forward compatibility: unknown key is ignored
    d_extra = {**d, "future_field_v2": "hello"}
    reborn2 = SomaprintOptions.from_dict(d_extra)
    check("unknown keys ignored", reborn2 == opts)


# ---------------------------------------------------------------------------
# T4: presets
# ---------------------------------------------------------------------------
def test_presets():
    print("\n[T4] Preset factories")
    p2p  = SomaprintOptions.preset_2p_standard()
    grin = SomaprintOptions.preset_grin()
    lfov = SomaprintOptions.preset_lfov()

    check("preset_2p_standard == default", p2p == default_options())
    check("preset_grin: pixellength=0.66", math.isclose(grin.pixellength_um, 0.66))
    check("preset_grin: sigma2=150",       math.isclose(grin.sigma2_um, 150.0))
    check("preset_grin: anchorsigma=75",   math.isclose(grin.anchorsigma_um, 75.0))
    check("preset_lfov: nitermin=5",       lfov.nitermin == 5)
    check("preset_lfov: n_vec2=5",         lfov.n_vec2 == 5)
    check("preset_lfov: lr_first=0.2",     math.isclose(lfov.lr_first, 0.2))


# ---------------------------------------------------------------------------
# T5: input validation
# ---------------------------------------------------------------------------
def test_validation():
    print("\n[T5] Input validation catches bad values")
    check_raises("nitermax = 0 → ValueError",
                 lambda: SomaprintOptions(nitermax=0), ValueError)
    check_raises("nitermin > nitermax → ValueError",
                 lambda: SomaprintOptions(nitermin=15, nitermax=10), ValueError)
    check_raises("n_vec1 = 1 → ValueError",
                 lambda: SomaprintOptions(n_vec1=1), ValueError)
    check_raises("p_sum1 = 0 → ValueError",
                 lambda: SomaprintOptions(p_sum1=0.0), ValueError)
    check_raises("p_sum1 = 1.5 → ValueError",
                 lambda: SomaprintOptions(p_sum1=1.5), ValueError)
    check_raises("sigma_um = -1 → ValueError",
                 lambda: SomaprintOptions(sigma_um=-1.0), ValueError)
    check_raises("lr_first = 0 → ValueError",
                 lambda: SomaprintOptions(lr_first=0.0), ValueError)
    check_raises("lr_first = 1 → ValueError",
                 lambda: SomaprintOptions(lr_first=1.0), ValueError)
    check_raises("method = 3 → ValueError",
                 lambda: SomaprintOptions(method=3), ValueError)
    check_raises("pixellength_um = 0 → ValueError",
                 lambda: SomaprintOptions(pixellength_um=0.0), ValueError)
    check_raises("backend = 'tpu' → ValueError",
                 lambda: SomaprintOptions(backend="tpu"), ValueError)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    print("=" * 60)
    print(" somaprint.options — self-tests")
    print("=" * 60)
    test_defaults_match_matlab()
    test_scaled_conversion()
    test_dict_roundtrip()
    test_presets()
    test_validation()
    print("\n" + "=" * 60)
    print(f" Summary:  {_PASSED} passed, {_FAILED} failed")
    print("=" * 60)
    return 0 if _FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
