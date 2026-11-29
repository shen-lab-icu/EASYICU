"""Data quality validation and reporting utilities.

This module provides comprehensive data quality checks for ICU data,
including missing value analysis, range validation, and consistency checks.
"""

from typing import Optional, Dict, Any, List, Union, Sequence
from pathlib import Path
import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

class DataQualityValidator:
    """Validate data quality for ICU datasets."""
    
    # Expected ranges for common clinical variables
    CLINICAL_RANGES = {
        # Vital signs
        'hr': (0, 300),           # Heart rate (bpm)
        'sbp': (0, 300),          # Systolic BP (mmHg)
        'dbp': (0, 200),          # Diastolic BP (mmHg)
        'mbp': (0, 250),          # Mean BP (mmHg)
        'resp': (0, 100),         # Respiratory rate (/min)
        'temp': (25, 45),         # Temperature (°C)
        'spo2': (0, 100),         # SpO2 (%)
        'o2sat': (0, 100),        # O2 saturation (%)
        
        # Laboratory values
        'glucose': (0, 1000),     # Glucose (mg/dL)
        'lactate': (0, 50),       # Lactate (mmol/L)
        'creatinine': (0, 30),    # Creatinine (mg/dL)
        'bilirubin': (0, 100),    # Bilirubin (mg/dL)
        'wbc': (0, 200),          # WBC count (x10^9/L)
        'platelets': (0, 2000),   # Platelet count (x10^9/L)
        'hemoglobin': (0, 25),    # Hemoglobin (g/dL)
        'hematocrit': (0, 100),   # Hematocrit (%)
        'sodium': (80, 200),      # Sodium (mEq/L)
        'potassium': (0, 15),     # Potassium (mEq/L)
        'chloride': (50, 150),    # Chloride (mEq/L)
        'bicarbonate': (0, 100),  # Bicarbonate (mEq/L)
        'bun': (0, 300),          # BUN (mg/dL)
        'calcium': (0, 20),       # Calcium (mg/dL)
        'magnesium': (0, 10),     # Magnesium (mg/dL)
        'phosphate': (0, 20),     # Phosphate (mg/dL)
        'albumin': (0, 10),       # Albumin (g/dL)
        
        # Blood gas
        'ph': (6.5, 8.0),         # pH
        'pco2': (10, 150),        # PaCO2 (mmHg)
        'po2': (10, 700),         # PaO2 (mmHg)
        'fio2': (0, 100),         # FiO2 (fraction 0-1 or percentage 21-100)
        
        # Scores
        'gcs': (3, 15),           # Glasgow Coma Scale
        'sofa': (0, 24),          # SOFA score
        'sirs': (0, 4),           # SIRS score
        'qsofa': (0, 3),          # qSOFA score
        'apache': (0, 299),       # APACHE score
        'saps': (0, 163),         # SAPS score
        
        # Other
        'weight': (0, 500),       # Weight (kg)
        'height': (0, 300),       # Height (cm)
        'bmi': (5, 100),          # BMI
        'age': (0, 120),          # Age (years)
    }
    
    @classmethod
    def validate_ranges(
        cls,
        data: pd.DataFrame,
        variable: str,
        custom_range: Optional[tuple] = None,
    ) -> Dict[str, Any]:
        """Validate if values are within expected ranges.
        
        Args:
            data: DataFrame with variable data
            variable: Variable name to check
            custom_range: Custom (min, max) range, overrides defaults
            
        Returns:
            Dict with validation results
        """
        if variable not in data.columns:
            return {'error': f'Variable {variable} not found'}
        
        values = data[variable].dropna()
        
        if len(values) == 0:
            return {'error': 'No non-NA values'}
        
        # Get expected range
        if custom_range:
            min_val, max_val = custom_range
        elif variable.lower() in cls.CLINICAL_RANGES:
            min_val, max_val = cls.CLINICAL_RANGES[variable.lower()]
        else:
            # No range defined
            return {
                'variable': variable,
                'n_values': len(values),
                'min': values.min(),
                'max': values.max(),
                'range_defined': False,
            }
        
        # Check for out-of-range values
        out_of_range = (values < min_val) | (values > max_val)
        n_out_of_range = out_of_range.sum()
        
        return {
            'variable': variable,
            'n_values': len(values),
            'expected_min': min_val,
            'expected_max': max_val,
            'actual_min': values.min(),
            'actual_max': values.max(),
            'n_out_of_range': n_out_of_range,
            'pct_out_of_range': (n_out_of_range / len(values)) * 100,
            'out_of_range_values': values[out_of_range].tolist() if n_out_of_range > 0 and n_out_of_range < 20 else [],
        }
    
    @classmethod
    def check_missing_data(
        cls,
        data: pd.DataFrame,
        id_cols: Optional[List[str]] = None,
        index_col: Optional[str] = None,
    ) -> pd.DataFrame:
        """Analyze missing data patterns.
        
        Args:
            data: DataFrame to analyze
            id_cols: ID columns (excluded from analysis)
            index_col: Time index column (excluded from analysis)
            
        Returns:
            DataFrame with missing data statistics per variable
        """
        id_cols = id_cols or []
        meta_cols = id_cols + ([index_col] if index_col else [])
        data_cols = [c for c in data.columns if c not in meta_cols]
        
        missing_stats = []
        
        for col in data_cols:
            n_missing = data[col].isna().sum()
            n_total = len(data)
            pct_missing = (n_missing / n_total) * 100
            
            missing_stats.append({
                'variable': col,
                'n_total': n_total,
                'n_missing': n_missing,
                'n_present': n_total - n_missing,
                'pct_missing': pct_missing,
                'pct_present': 100 - pct_missing,
            })
        
        return pd.DataFrame(missing_stats).sort_values('pct_missing', ascending=False)
    
    @classmethod
    def check_duplicates(
        cls,
        data: pd.DataFrame,
        subset: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Check for duplicate rows.
        
        Args:
            data: DataFrame to check
            subset: Columns to check for duplicates (None = all columns)
            
        Returns:
            Dict with duplicate statistics
        """
        if subset:
            duplicates = data.duplicated(subset=subset, keep=False)
        else:
            duplicates = data.duplicated(keep=False)
        
        n_duplicates = duplicates.sum()
        
        return {
            'n_total_rows': len(data),
            'n_duplicate_rows': n_duplicates,
            'n_unique_rows': len(data) - n_duplicates,
            'pct_duplicates': (n_duplicates / len(data)) * 100,
            'duplicate_rows': data[duplicates].head(10) if n_duplicates > 0 else pd.DataFrame(),
        }
    
    @classmethod
    def check_time_consistency(
        cls,
        data: pd.DataFrame,
        id_cols: List[str],
        index_col: str,
    ) -> Dict[str, Any]:
        """Check time consistency within patient stays.
        
        Args:
            data: DataFrame with time-indexed data
            id_cols: ID columns
            index_col: Time index column
            
        Returns:
            Dict with time consistency results
        """
        if not pd.api.types.is_datetime64_any_dtype(data[index_col]):
            return {'error': f'{index_col} is not datetime type'}
        
        issues = []
        
        for id_vals, group in data.groupby(id_cols):
            times = group[index_col].sort_values()
            
            # Check for negative time differences
            diffs = times.diff()
            negative_diffs = diffs[diffs < pd.Timedelta(0)]
            
            if len(negative_diffs) > 0:
                issues.append({
                    'id': id_vals if isinstance(id_vals, tuple) else (id_vals,),
                    'issue': 'negative_time_diff',
                    'n_occurrences': len(negative_diffs),
                })
            
            # Check for very large gaps (>30 days)
            large_gaps = diffs[diffs > pd.Timedelta(days=30)]
            
            if len(large_gaps) > 0:
                issues.append({
                    'id': id_vals if isinstance(id_vals, tuple) else (id_vals,),
                    'issue': 'large_time_gap',
                    'n_occurrences': len(large_gaps),
                    'max_gap': large_gaps.max(),
                })
        
        return {
            'n_patients': data[id_cols[0]].nunique(),
            'n_time_issues': len(issues),
            'issues': issues[:10],  # Return first 10
        }
    
    @classmethod
    def comprehensive_report(
        cls,
        data: pd.DataFrame,
        id_cols: Optional[List[str]] = None,
        index_col: Optional[str] = None,
        output_file: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Generate comprehensive data quality report.
        
        Args:
            data: DataFrame to analyze
            id_cols: ID columns
            index_col: Time index column
            output_file: Optional file path to save report
            
        Returns:
            Dict with complete quality report
        """
        id_cols = id_cols or []
        
        report = {
            'basic_info': {
                'n_rows': len(data),
                'n_columns': len(data.columns),
                'n_patients': data[id_cols[0]].nunique() if id_cols else None,
                'memory_usage_mb': data.memory_usage(deep=True).sum() / 1024**2,
            },
            'missing_data': cls.check_missing_data(data, id_cols, index_col).to_dict('records'),
            'duplicates': cls.check_duplicates(data, subset=id_cols + [index_col] if id_cols and index_col else None),
        }
        
        # Range validation for known variables
        meta_cols = id_cols + ([index_col] if index_col else [])
        data_cols = [c for c in data.columns if c not in meta_cols]
        
        range_validations = []
        for col in data_cols:
            if col.lower() in cls.CLINICAL_RANGES:
                validation = cls.validate_ranges(data, col)
                range_validations.append(validation)
        
        report['range_validation'] = range_validations
        
        # Time consistency
        if id_cols and index_col and index_col in data.columns:
            report['time_consistency'] = cls.check_time_consistency(data, id_cols, index_col)
        
        # Variable types
        report['variable_types'] = {
            'numeric': data.select_dtypes(include=[np.number]).columns.tolist(),
            'datetime': data.select_dtypes(include=['datetime64']).columns.tolist(),
            'categorical': data.select_dtypes(include=['object', 'category']).columns.tolist(),
        }
        
        # Save report if requested
        if output_file:
            output_file = Path(output_file)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            
            # Save as JSON
            import json
            with open(output_file, 'w', encoding="utf-8") as f:
                json.dump(report, f, indent=2, default=str)

            logger.info("Quality report saved to %s", output_file)
        
        return report

def validate_data_quality(
    data: pd.DataFrame,
    concept_name: str,
    *,
    check_missing: bool = True,
    check_ranges: bool = True,
    check_duplicates: bool = True,
    id_cols: Optional[List[str]] = None,
    index_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate data quality report for a specific concept.
    
    Args:
        data: DataFrame to validate
        concept_name: Name of the clinical concept
        check_missing: Whether to check missing values
        check_ranges: Whether to check value ranges
        check_duplicates: Whether to check duplicates
        id_cols: ID columns
        index_col: Time index column
        
    Returns:
        Dict with quality metrics
    """
    report = {
        'concept': concept_name,
        'total_rows': len(data),
    }
    
    if check_missing:
        missing_df = DataQualityValidator.check_missing_data(data, id_cols, index_col)
        report['missing_values'] = missing_df.to_dict('records')
    
    if check_ranges:
        # Check ranges for value column
        value_col = [c for c in data.columns if 'value' in c.lower() or c == concept_name]
        if value_col:
            validation = DataQualityValidator.validate_ranges(data, value_col[0])
            report['range_validation'] = validation
    
    if check_duplicates:
        if id_cols and index_col:
            dup_check = DataQualityValidator.check_duplicates(
                data, subset=id_cols + [index_col]
            )
            report['duplicates'] = dup_check
    
    return report

def print_quality_summary(report: Dict[str, Any]) -> None:
    """Log a human-readable summary of quality report.

    Args:
        report: Quality report from comprehensive_report()
    """
    logger.info("=" * 60)
    logger.info("DATA QUALITY REPORT")
    logger.info("=" * 60)

    # Basic info
    if 'basic_info' in report:
        info = report['basic_info']
        logger.info("\nBasic Information:")
        logger.info("  Rows: %s", f"{info['n_rows']:,}")
        logger.info("  Columns: %s", info['n_columns'])
        if info['n_patients']:
            logger.info("  Patients: %s", f"{info['n_patients']:,}")
        logger.info("  Memory: %.2f MB", info['memory_usage_mb'])

    # Missing data
    if 'missing_data' in report and report['missing_data']:
        logger.info("\nMissing Data (Top 5):")
        for item in report['missing_data'][:5]:
            logger.info("  %s: %.1f%% missing", item['variable'], item['pct_missing'])

    # Duplicates
    if 'duplicates' in report:
        dup = report['duplicates']
        logger.info("\nDuplicates:")
        logger.info("  %s duplicate rows (%.1f%%)", dup['n_duplicate_rows'], dup['pct_duplicates'])

    # Range validation
    if 'range_validation' in report and report['range_validation']:
        out_of_range = [v for v in report['range_validation']
                       if v.get('n_out_of_range', 0) > 0]
        if out_of_range:
            logger.info("\nOut-of-Range Values:")
            for item in out_of_range[:5]:
                logger.info("  %s: %s values (%.1f%%)",
                            item['variable'], item['n_out_of_range'],
                            item['pct_out_of_range'])
    
    # Time consistency
    if 'time_consistency' in report:
        tc = report['time_consistency']
        if tc.get('n_time_issues', 0) > 0:
            logger.info("\nTime Consistency Issues:")
            logger.info("  %s patients with time issues", tc['n_time_issues'])

    logger.info("=" * 60)


def composite_score_completeness(
    data: pd.DataFrame,
    score_col: str,
    component_cols: Optional[Sequence[str]] = None,
    *,
    n_components_col: Optional[str] = None,
    min_components: Optional[int] = None,
) -> Dict[str, Any]:
    """Outcome-blind, pre-analysis completeness QC for a composite score.

    A composite/ordinal severity score that coalesces missing components to a
    neutral value (e.g. SOFA / SOFA-2 / APACHE-style scores collapse a missing
    component to 0) cannot, on its own, tell a genuinely low-severity patient
    apart from one whose components were simply never measured. That ambiguity is
    *sampling-dependent* (it is far larger in sparsely-sampled databases), so the
    component completeness belongs in pre-analysis QC — measured BEFORE any
    outcome model is fit and WITHOUT looking at the outcome.

    This function is deliberately generic: it takes the score column and its
    component columns (or a precomputed component-count column) as arguments and
    hard-codes no particular score, variable, or database.

    Args:
        data: cohort DataFrame (one analytic unit per row, e.g. one ICU stay).
        score_col: name of the composite score column to audit.
        component_cols: component columns whose non-null count defines
            completeness. Either this or ``n_components_col`` must be supplied.
        n_components_col: name of a precomputed per-row available-component
            count (e.g. ``sofa2_n_components``); used when ``component_cols`` is
            not given.
        min_components: rows with fewer available components than this are
            flagged as low-completeness. Defaults to ``len(component_cols)``
            (require all components) when components are given, else 1.

    Returns:
        Dict of completeness metrics. Contains no outcome/label by design.
    """
    if score_col not in data.columns:
        raise KeyError(f"score_col {score_col!r} not in data")

    if component_cols is not None:
        present = [c for c in component_cols if c in data.columns]
        missing_cols = [c for c in component_cols if c not in data.columns]
        n_available = data[present].notna().sum(axis=1) if present else pd.Series(
            0, index=data.index
        )
        n_total_components = len(component_cols)
        if min_components is None:
            min_components = len(component_cols)
    elif n_components_col is not None:
        if n_components_col not in data.columns:
            raise KeyError(f"n_components_col {n_components_col!r} not in data")
        n_available = pd.to_numeric(data[n_components_col], errors="coerce").fillna(0)
        missing_cols = []
        n_total_components = int(n_available.max()) if len(n_available) else 0
        if min_components is None:
            min_components = max(1, n_total_components)
    else:
        raise ValueError(
            "Provide either component_cols or n_components_col to define completeness"
        )

    n_rows = int(len(data))
    low_mask = n_available < min_components
    n_low = int(low_mask.sum())
    n_complete = int((~low_mask).sum())

    dist = (
        n_available.value_counts().sort_index().astype(int).to_dict()
        if n_rows
        else {}
    )

    return {
        "score_col": score_col,
        "n_rows": n_rows,
        "n_total_components": n_total_components,
        "min_components": int(min_components),
        "components_not_in_data": missing_cols,
        "n_components_distribution": {int(k): int(v) for k, v in dist.items()},
        "median_components_available": (
            float(n_available.median()) if n_rows else None
        ),
        "n_low_completeness": n_low,
        "frac_low_completeness": (n_low / n_rows) if n_rows else None,
        "n_complete_components": n_complete,
        "frac_complete_components": (n_complete / n_rows) if n_rows else None,
    }


#: Release-QC warning on a source whose declared concept bounds rejected every
#: value of many stays: at least this many such stays (counts below 10 are
#: never reported) ...
SOURCE_BOUNDS_WARN_MIN_STAYS = 10
#: ... making up at least this share of the stays the source had values for.
#: On full eICU and MIMIC-IV (2026-11-06 counts) this flags e.g. eICU
#: etco2/vitalperiodic (3.9 % of stays: monitor zeros), plateau pressure (2.3 %)
#: and cvp_raw/vitalperiodic (0.9 %), and leaves lab sources such as
#: hgb (<0.1 %) alone.
SOURCE_BOUNDS_WARN_MIN_FRACTION = 0.005


def source_bounds_warnings(
    drops_by_module: Dict[str, Dict[str, Dict[str, Dict[str, int]]]],
) -> List[Dict[str, Any]]:
    """Release-QC table of sources whose bounds rejected every value of many stays.

    ``drops_by_module`` is ``{module: {concept: {source_table: counts}}}`` as
    the release receipt records it (``easyicu.source_bounds``). A row is a
    warning only: the values were dropped as ricu drops them, and extraction
    is never blocked. A concept read by several modules is reported once per
    source table, from the module that read the most stays. Rows are sorted
    by concept and table. Finalized native-rate bounds have their own stage
    receipt and are excluded from source QC.
    """
    from ..source_bounds import NATIVE_RATE_OUTPUT_STAGE

    best: Dict[tuple, tuple] = {}
    for module in sorted(drops_by_module or {}):
        for concept, tables in (drops_by_module[module] or {}).items():
            for table, counts in (tables or {}).items():
                if table == NATIVE_RATE_OUTPUT_STAGE:
                    continue
                key = (concept, table)
                if key not in best or int(counts.get("stays_read", 0)) > int(best[key][1].get("stays_read", 0)):
                    best[key] = (module, counts)
    rows: List[Dict[str, Any]] = []
    for (concept, table) in sorted(best):
        module, counts = best[(concept, table)]
        stays_out = int(counts.get("stays_all_out_of_bounds", 0))
        stays_read = int(counts.get("stays_read", 0))
        if stays_out < SOURCE_BOUNDS_WARN_MIN_STAYS or stays_read <= 0:
            continue
        fraction = stays_out / stays_read
        if fraction < SOURCE_BOUNDS_WARN_MIN_FRACTION:
            continue
        rows.append({
            "concept": concept,
            "source_table": table,
            "module": module,
            "stays_all_out_of_bounds": stays_out,
            "stays_read": stays_read,
            "fraction_of_stays": round(fraction, 4),
            "dropped_values": int(counts.get("dropped_values", 0)),
            "reason": "declared_bounds_reject_all_values_of_many_stays",
        })
    return rows


def source_value_coercion_warnings(
    drops_by_module: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
) -> List[Dict[str, Any]]:
    """Release-QC table of sources whose values of a declared numeric concept were not numbers.

    Same thresholds as :func:`source_bounds_warnings`: a row needs at least
    ``SOURCE_BOUNDS_WARN_MIN_STAYS`` stays with such a value, making up at
    least ``SOURCE_BOUNDS_WARN_MIN_FRACTION`` of the stays the conversion
    point had values for. A source read by several modules is one row of the
    union of their reads keyed by stay (``easyicu.source_bounds.coercion_union``):
    disjoint readers add up and a clean reader cannot mask an anomalous one.
    Without per-stay ledgers (republished counts) a multi-reader row is a
    lower bound marked ``union: audit_unknown``. Counts 1-9 read ``"<10"``.
    """
    from ..source_bounds import (
        BOUNDARY_FIELD,
        INSTRUMENT_FIELD,
        INTENTIONAL_FIELD,
        coercion_union,
        small_count,
    )

    rows: List[Dict[str, Any]] = []
    for concept, tables in coercion_union(drops_by_module).items():
        for table, counts in tables.items():
            stays_bad = int(counts["stays_with_non_numeric"])
            stays_read = int(counts["stays_with_values"])
            if stays_bad < SOURCE_BOUNDS_WARN_MIN_STAYS or stays_read <= 0:
                continue
            fraction = stays_bad / stays_read
            if fraction < SOURCE_BOUNDS_WARN_MIN_FRACTION:
                continue
            rows.append({
                "concept": concept,
                "source_table": table,
                "modules": list(counts["modules"]),
                "union": counts["union"],
                "stays_with_non_numeric": small_count(stays_bad),
                "stays_with_values": small_count(stays_read),
                "fraction_of_stays": round(fraction, 4),
                "non_numeric_values": small_count(counts["non_numeric_values"]),
                **{
                    field: small_count(counts[field])
                    for field in (INSTRUMENT_FIELD, INTENTIONAL_FIELD, BOUNDARY_FIELD)
                    if counts.get(field)
                },
                "reason": "declared_numeric_values_not_numeric",
            })
    return rows
