# DEF_DIFF for MIMIC-IV native suspicion clocks

The implementation baseline is `b4695dc4290d2862c7aee5fe6b86943cce0c5f13`. Explicit native `susp_inf` requests (`interval=None, aggregate=False`) use the antibiotic and culture clocks delivered by the native MIMIC-IV resolver. Supplied intervals still use the registered dependency reducers on the supplied grid. The change applies to MIMIC-IV and MIMIC-IV Demo. The registered definitions and versions are unchanged.

## Self-check (S3003)

- A synthetic public API fixture covers antibiotic-first and culture-first pairs, the default hourly grid and a supplied two-hour grid.
