#!/usr/bin/env python3
"""Verify that a netcdf file follows the ATOMIX χ standard.

Usage:
    python audit.py <file.nc>

Exit codes:
    0  all mandatory variables and required root attributes are present
    1  at least one mandatory variable or required root attribute is missing
    2  the netCDF file could not be opened at all


Tested with (cftime is required for decoding the CF TIME units):
    python   3.14.6
    xarray   2026.4.0
    cftime   1.6.5
    netCDF4  1.7.4
    numpy    2.4.6
"""

import logging
import sys

import xarray as xr

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s | %(message)s")
log = logging.getLogger("audit")

MISSING = []  # mandatory variables/attributes not found

TIMEUNITS = "seconds since 1970-01-01 00:00:00"


def check_variable(
    ds: xr.DataTree,
    name: str,
    units: str | None,
    dims: tuple[str, ...] | None,
    mandatory: bool = True,
) -> None:
    """Check one expected variable inside a level group.

    ds        : the group node (e.g. ``root.level1``); ``ds.name`` labels messages
    name      : expected variable name
    units     : expected ``units`` attribute, or None to skip the unit check
    dims      : expected dimension names in order, or None to skip the dim check
    mandatory : if True a missing variable is fatal (logged critical and recorded
                in MISSING); if False it is merely reported (recommended/optional)
    """
    group = ds.name

    if name not in ds.variables:
        if mandatory:
            log.critical("[%s] mandatory variable %r missing", group, name)
            MISSING.append("%s/%s" % (group, name))
        else:
            log.info("[%s] variable %r is not present", group, name)
        return

    var = ds[name]
    log.info("[%s] variable %r found; attributes: %s", group, name, dict(var.attrs))

    # --- dimensions (existence + order) ----------------------------------
    if dims is not None:
        actual = tuple(var.dims)
        if actual != tuple(dims):
            log.warning(
                "[%s] %r dimensions mismatch: expected %s, found %s",
                group,
                name,
                tuple(dims),
                actual,
            )

    # When xarray decodes a CF time variable it relocates 'units' from .attrs
    # into .encoding, so fall back to encoding to recover the original units.
    actual_units = var.attrs.get("units", var.encoding.get("units"))
    if units is not None and actual_units != units:
        log.warning(
            "[%s] %r units mismatch: expected %r, found %r",
            group,
            name,
            units,
            actual_units,
        )


def check_attr(ds: xr.DataTree, name: str, mandatory: bool = True) -> None:
    """Check that a global attribute is present on the root group.

    ds        : the root datatree node
    name      : expected attribute name
    mandatory : if True a missing attribute is fatal (logged critical and recorded
                in MISSING); if False it is merely reported as a warning
    """
    if name in ds.attrs:
        log.info("[root] attribute %r found: %r", name, ds.attrs[name])
    elif mandatory:
        log.critical("[root] mandatory attribute %r missing", name)
        MISSING.append(name)
    else:
        log.warning("[root] recommended attribute %r missing", name)


def main() -> None:
    if len(sys.argv) != 2:
        log.error("usage: python audit.py <file.nc>")
        sys.exit(2)
    path = sys.argv[1]
    log.info("Auditing %s against ATOMIX χ", path)

    # Open the whole file as a datatree; root holds the global attributes.
    try:
        root = xr.open_datatree(path)
    except OSError as exc:
        log.critical("could not open %s: %s", path, exc)
        sys.exit(2)

    # ROOT METADATA
    # mandatory
    # I take it these two global attrs will contain how model/methods are encoded in L4
    check_attr(root, "method")
    check_attr(root, "model")
    # optional
    check_attr(root, "title", False)
    check_attr(root, "authors", False)
    check_attr(root, "summary", False)
    check_attr(root, "comment", False)
    check_attr(root, "platform", False)
    check_attr(root, "date_created", False)
    check_attr(root, "date_modified", False)
    check_attr(root, "time_coverage_start", False)
    check_attr(root, "time_coverage_end", False)
    check_attr(root, "geospatial_lat_min", False)
    check_attr(root, "geospatial_lat_max", False)
    check_attr(root, "geospatial_lon_min", False)
    check_attr(root, "geospatial_lon_max", False)
    check_attr(root, "profiling direction", False)
    check_attr(root, "sampling_rate_fast", False)
    check_attr(root, "sampling_rate_slow", False)
    check_attr(root, "time_response_correction", False)
    check_attr(root, "anti_alias_frequency", False)

    # LEVEL 1
    l1 = root.level1
    # mandatory
    check_variable(l1, "DTDX", "degC m-1", ("time_fast", "n_sens"))
    check_variable(l1, "PSPD_REL", "m s-1", ("time_fast",))
    check_variable(l1, "TEMP", "degC", ("time_fast", "n_sens"))
    check_variable(l1, "TIME", TIMEUNITS, ("time_fast",))
    check_variable(l1, "PRES", "dbar", None)
    # recommended:
    check_variable(l1, "PITCH", None, None)
    check_variable(l1, "ROLL", None, None)

    # LEVEL 2
    l2 = root.level2
    check_variable(l2, "DTDX", "degC m-1", ("time_fast", "n_sens"))
    check_variable(l2, "INDS_MODIFIED", None, ("time_fast", "n_sens"))
    # optional
    check_variable(l2, "TEMP", "degC", ("time_fast", "n_sens"))

    # LEVEL 3  (spectra)
    l3 = root.level3
    # mandatory
    check_variable(l3, "SPEC_F_DTDX", "degC2 m-2 Hz-1", ("n_freq", "time_diss", "n_sens"))
    check_variable(l3, "F", "Hz", ("n_freq",))
    check_variable(l3, "PSD_REL", "m s-1", ("time_diss",))
    check_variable(l3, "N_FFT", None, None)
    check_variable(l3, "N_SEG", None, None)
    # check_variable(l3, "OVERLAP_FRACTION", None, None) # potentially ambiguous, would change to following:
    check_variable(l3, "N_OVERLAP", None, None)  # number of samples of overlap
    check_variable(l3, "PRES", "dbar", ("time_diss",))
    check_variable(l3, "TIME", TIMEUNITS, ("time_diss",))
    check_variable(l3, "DOF", None, ("time_diss",))
    # recommended
    check_variable(l3, "SPEC_F_DTDX_NOISE", "degC2 m-2 Hz-1", ("n_freq", "time_diss"), False)
    check_variable(l3, "SPEC_F_H", None, ("n_freq", "n_sens"), False)
    check_variable(l3, "EPS_SH", "W KG-1", ("time_diss",), False)
    check_variable(l3, "SPEC_F_DTDX_CORR", "degC2 m-2 Hz-1", ("n_freq", "time_diss", "n_sens"), False)
    check_variable(l3, "STD_SPEC_DTDX", None, ("time_diss", "n_sens"), False)

    # LEVEL 4
    l4 = root.level4
    # mandatory
    check_variable(l4, "CHI_T", "degC s-1", ("time_diss", "n_sens"))
    check_variable(l4, "EPS_T", "W kg-1", ("time_diss", "n_sens"))
    check_variable(l4, "K_INT_LO", "cpm", ("time_diss", "n_sens"))  # lower wavenumber integ. limit
    check_variable(l4, "K_INT_UP", "cpm", ("time_diss", "n_sens"))  # upper wavenumber integ. limit
    check_variable(l4, "DTDX_MEAN", "degC/m", ("time_diss",))
    check_variable(l4, "N_S", None, ("time_diss", "n_sens"))  # number of spectral points used for chi/epsilon
    check_variable(l4, "METHOD", None, ("time_diss", "n_sens"))
    check_variable(l4, "DESPIKE_FRACTION_T", None, ("time_diss", "n_sens"))
    check_variable(l4, "PRES", "dbar", ("time_diss",))
    check_variable(l4, "TIME", TIMEUNITS, ("time_diss",))
    check_variable(l4, "KVISC", "m2 s-1", ("time_diss",))
    check_variable(l4, "KT", "m2 s-1", ("time_diss",))  # molecular diffusivity
    check_variable(l4, "MODEL", None, ("time_diss",))
    # recommended
    check_variable(l4, "MAD", None, ("time_diss", "n_sens"), False)
    check_variable(l4, "LHR", None, ("time_diss", "n_sens"), False)
    check_variable(l4, "SNR", None, ("time_diss", "n_sens"), False)
    check_variable(l4, "FLAG", None, ("time_diss", "n_sens"), False)
    check_variable(l4, "STD_CHI_T", None, ("time_diss", "n_sens"), False)
    check_variable(l4, "STD_EPS_T", None, ("time_diss", "n_sens"), False)
    check_variable(l4, "SPEC_F_DTDX_REFERENCE", "degC2 m-2 Hz-1", ("n_freq", "time_diss", "n_sens"), False)

    # SUMMARY + EXIT CODE
    log.info("=" * 60)
    if MISSING:
        log.critical("missing mandatory variables/attributes (%d): %s", len(MISSING), ", ".join(MISSING))
        log.critical("AUDIT FAILED: file does not meet the ATOMIX χ standard")
        sys.exit(1)

    log.info("AUDIT PASSED: all mandatory variables and required attributes present")
    sys.exit(0)


if __name__ == "__main__":
    main()
