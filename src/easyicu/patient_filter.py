"""
患者筛选模块 - 支持根据人口统计学和临床特征筛选ICU患者队列

支持的筛选条件:
- 年龄范围
- 是否首次入ICU
- ICU住院时长
- 性别

用法示例:
    >>> from easyicu.patient_filter import PatientFilter, filter_patients
    >>> 
    >>> # 快速筛选
    >>> patient_ids = filter_patients(
    ...     database='miiv',
    ...     data_path='/path/to/data',
    ...     age_min=18, age_max=80,
    ...     first_icu_stay=True,
    ...     los_min=24  # 至少24小时
    ... )
    >>> 
    >>> # 使用筛选器对象（可复用）
    >>> pf = PatientFilter(database='miiv', data_path='/path/to/data')
    >>> patients = pf.filter(age_min=18, first_icu_stay=True)
    >>> print(pf.get_filter_summary())
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any
from dataclasses import dataclass

import pandas as pd

from .databases.profiles import get_database_profile
from .io.identity import read_identity_csv_header, resolve_identity_columns
from .storage_layout import StorageIntegrityError, parquet_columns
from .hospital_mortality import hospital_mortality_status_from_flag

logger = logging.getLogger(__name__)

_MIMIC_DEMOGRAPHIC_FIELDS = {
    "icustays": ("icustay_id", "subject_id", "hadm_id", "intime", "outtime", "los"),
    "patients": ("subject_id", "dob", "gender"),
    "admissions": ("subject_id", "hadm_id", "hospital_expire_flag"),
}


class PatientFilterCriterionError(RuntimeError):
    """A requested cohort criterion could not be applied faithfully."""

    def __init__(self, code: str, criterion: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.criterion = criterion


class SourceTableNotInstalled(FileNotFoundError):
    """The installation does not contain the table at all.

    Distinct from a table the conversion manifest lists whose files are gone,
    which the storage owner raises as :class:`StorageIntegrityError`.
    """

    reason = "source_table_not_installed"

    def __init__(self, table: str, base) -> None:
        super().__init__(f"table {table!r} is not installed under {base}")
        self.table = table


def _kept(mask: pd.Series) -> pd.Series:
    """A selection mask as plain booleans; a missing verdict keeps no row."""

    return mask.astype("boolean").fillna(False).astype(bool)


def _selection_step(
    criterion: str,
    before: pd.Series,
    after: pd.Series,
    missing: pd.Series,
    **parameters: Any,
) -> Dict[str, Any]:
    """One criterion's count of the stays it excluded, as a flow diagram states it.

    ``before`` and ``after`` are the selection masks around the criterion, so a
    stay another criterion already excluded is not counted again.
    ``n_excluded_missing`` counts the excluded stays with no value for the
    criterion, which it excluded for want of one.
    """

    kept_before = _kept(before)
    kept_after = _kept(after)
    excluded = kept_before & ~kept_after
    return {
        "criterion": criterion,
        "parameters": {
            name: value for name, value in parameters.items() if value is not None
        },
        "n_before": int(kept_before.sum()),
        "n_excluded": int(excluded.sum()),
        "n_remaining": int(kept_after.sum()),
        "n_excluded_missing": int((excluded & missing.astype(bool)).sum()),
    }


def _hospital_survival_from_expire_flag(values: pd.Series) -> pd.Series:
    """Map the standard MIMIC hospital-discharge flag without guessing."""

    return ~hospital_mortality_status_from_flag(values)


def _calendar_age_years(
    intime: pd.Series,
    date_of_birth: pd.Series,
) -> pd.Series:
    """Calculate completed years without nanosecond timedelta overflow.

    MIMIC-III shifts dates for de-identification and can therefore expose
    date-of-birth values several centuries before ICU admission.  Subtracting
    those timestamps as pandas nanosecond timedeltas can overflow even though
    each timestamp is individually representable.  Calendar components retain
    the age information required by the cohort contract without materialising
    that unsafe timedelta.
    """

    admission = pd.to_datetime(intime, errors="coerce")
    birth = pd.to_datetime(date_of_birth, errors="coerce")
    valid = admission.notna() & birth.notna()
    age = pd.Series(pd.NA, index=admission.index, dtype="Float64")
    before_birthday = (
        admission.dt.month.lt(birth.dt.month)
        | (
            admission.dt.month.eq(birth.dt.month)
            & admission.dt.day.lt(birth.dt.day)
        )
    )
    age.loc[valid] = (
        admission.loc[valid].dt.year
        - birth.loc[valid].dt.year
        - before_birthday.loc[valid].astype(int)
    ).astype(float)
    return age


def _publish_age_interval(
    frame: pd.DataFrame,
    *,
    age: pd.Series,
    lower: pd.Series,
    upper: pd.Series,
    grouped: Union[bool, pd.Series],
    censored: Union[bool, pd.Series],
) -> None:
    """Publish one cross-database age interval contract."""

    frame['age'] = pd.to_numeric(age, errors='coerce')
    frame['age_lower'] = pd.to_numeric(lower, errors='coerce').astype('Float64')
    frame['age_upper'] = pd.to_numeric(upper, errors='coerce').astype('Float64')
    known = frame['age_lower'].notna()

    for column, values in (
        ('age_is_grouped', grouped),
        ('age_is_censored', censored),
    ):
        source = (
            values.reindex(frame.index).astype('boolean')
            if isinstance(values, pd.Series)
            else pd.Series(values, index=frame.index, dtype='boolean')
        )
        flag = pd.Series(pd.NA, index=frame.index, dtype='boolean')
        resolved = known & source.notna()
        flag.loc[resolved] = source.loc[resolved]
        frame[column] = flag


@dataclass
class FilterCriteria:
    """筛选条件数据类"""
    # 年龄筛选
    age_min: Optional[float] = None
    age_max: Optional[float] = None
    
    # 首次入ICU
    first_icu_stay: Optional[bool] = None
    
    # ICU住院时长（小时）
    los_min: Optional[float] = None
    los_max: Optional[float] = None
    
    # 性别 ('M', 'F', None=不限)
    gender: Optional[str] = None
    
    # 是否存活至出院（统一为 hospital-discharge endpoint）
    survived: Optional[bool] = None
    
    # Sepsis筛选
    has_sepsis: Optional[bool] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {k: v for k, v in self.__dict__.items() if v is not None}
    
    def __str__(self) -> str:
        conditions = []
        if self.age_min is not None or self.age_max is not None:
            age_str = f"{self.age_min or 0}-{self.age_max or '∞'}岁"
            conditions.append(f"年龄: {age_str}")
        if self.first_icu_stay is not None:
            conditions.append(f"首次入ICU: {'是' if self.first_icu_stay else '否'}")
        if self.los_min is not None or self.los_max is not None:
            los_str = f"{self.los_min or 0}-{self.los_max or '∞'}小时"
            conditions.append(f"住院时长: {los_str}")
        if self.gender is not None:
            conditions.append(f"性别: {self.gender}")
        if self.survived is not None:
            conditions.append(f"存活: {'是' if self.survived else '否'}")
        if self.has_sepsis is not None:
            conditions.append(f"Sepsis: {'是' if self.has_sepsis else '否'}")
        return ", ".join(conditions) if conditions else "无筛选条件"


class PatientFilter:
    """
    患者筛选器 - 支持多种筛选条件
    
    Attributes:
        database: 数据库类型 ('miiv', 'eicu', 'aumc', 'hirid')
        data_path: 数据路径
        demographics: 人口统计学数据（缓存）
    """
    
    def __init__(
        self,
        database: str = 'miiv',
        data_path: Optional[Union[str, Path]] = None,
        verbose: bool = False
    ):
        try:
            profile = get_database_profile(database)
        except KeyError:
            profile = None
        if profile is None:
            raise ValueError(
                f"unsupported_database:{database} (不支持的数据库: {database})"
            )
        self.database = profile.key
        self._database_family = profile.parent_key or profile.key
        self.data_path = Path(data_path) if data_path else None
        self.verbose = verbose
        
        # 缓存
        self._demographics: Optional[pd.DataFrame] = None
        self._icustays: Optional[pd.DataFrame] = None
        self._last_criteria: Optional[FilterCriteria] = None
        self._last_result: Optional[pd.DataFrame] = None
        self._last_original_count: Optional[int] = None
        self._last_selection_steps: Tuple[Dict[str, Any], ...] = ()
        
    def _load_demographics(self) -> pd.DataFrame:
        """加载人口统计学数据"""
        if self._demographics is not None:
            return self._demographics
        
        if self.data_path is None:
            raise ValueError("data_path未设置")
        
        if self._database_family == 'miiv':
            # MIMIC-IV: 需要合并 patients + icustays + admissions
            self._demographics = self._load_miiv_demographics()
        elif self._database_family == 'mimic':
            # MIMIC-III: 使用 icustay_id 而非 stay_id
            self._demographics = self._load_mimic3_demographics()
        elif self._database_family == 'eicu':
            self._demographics = self._load_eicu_demographics()
        elif self._database_family == 'aumc':
            self._demographics = self._load_aumc_demographics()
        elif self._database_family == 'hirid':
            self._demographics = self._load_hirid_demographics()
        elif self._database_family == 'sic':
            self._demographics = self._load_sic_demographics()
        else:
            raise ValueError(
                f"unsupported_database:{self.database} (不支持的数据库: {self.database})"
            )
        
        return self._demographics
    
    def _load_miiv_demographics(self) -> pd.DataFrame:
        """加载MIMIC-IV人口统计学数据"""
        # 加载基础表
        icustays = self._read_table('icustays')
        patients = self._read_table('patients')
        admissions = self._read_table('admissions')
        
        # 合并
        from .io.identity import require_unique_keys

        require_unique_keys(icustays, ['stay_id'], table='icustays')
        require_unique_keys(patients, ['subject_id'], table='patients')
        require_unique_keys(admissions, ['subject_id', 'hadm_id'], table='admissions')
        df = icustays.merge(patients, on='subject_id', how='left', validate='many_to_one')
        df = df.merge(admissions, on=['subject_id', 'hadm_id'], how='left', validate='many_to_one')
        
        # 计算年龄（入ICU时的年龄）
        if 'anchor_age' in df.columns:
            # MIMIC-IV 2.0+: 使用anchor_age + (intime.year - anchor_year)
            anchor_age = pd.to_numeric(df['anchor_age'], errors='coerce')
            if 'anchor_year' in df.columns:
                df['intime'] = pd.to_datetime(df['intime'])
                year_delta = (
                    df['intime'].dt.year
                    - pd.to_numeric(df['anchor_year'], errors='coerce')
                )
            else:
                year_delta = pd.Series(0, index=df.index)
            age = anchor_age + year_delta
            censored = anchor_age.eq(91)
            _publish_age_interval(
                df,
                age=age,
                lower=age.mask(censored, 90 + year_delta),
                upper=age.mask(censored),
                grouped=censored,
                censored=censored,
            )
        elif 'dob' in df.columns:
            # 老版本: 使用dob计算
            df['dob'] = pd.to_datetime(df['dob'])
            df['intime'] = pd.to_datetime(df['intime'])
            raw_age = _calendar_age_years(df['intime'], df['dob'])
            censored = raw_age.gt(100)
            age = raw_age.mask(censored, 90)
            _publish_age_interval(
                df,
                age=age,
                lower=age,
                upper=age.mask(censored),
                grouped=censored,
                censored=censored,
            )
        
        # 计算ICU住院时长（小时）
        if 'los' in df.columns:
            df['los_hours'] = df['los'] * 24  # los是天数
        elif 'intime' in df.columns and 'outtime' in df.columns:
            df['intime'] = pd.to_datetime(df['intime'])
            df['outtime'] = pd.to_datetime(df['outtime'])
            df['los_hours'] = (df['outtime'] - df['intime']).dt.total_seconds() / 3600
        
        # Generic first_icu_stay is patient-global. MIMIC exposes no absolute
        # patient ICU ordinal, and this extract has no history-completeness receipt.
        
        # 性别标准化
        if 'gender' in df.columns:
            df['gender'] = df['gender'].str.upper().str[0]  # 'M' or 'F'
        
        # 存活状态
        if 'hospital_expire_flag' in df.columns:
            df['survived'] = _hospital_survival_from_expire_flag(
                df['hospital_expire_flag']
            )
        
        # ID列标准化
        df['patient_id'] = df['stay_id']
        
        return df
    
    def _load_eicu_demographics(self) -> pd.DataFrame:
        """加载eICU人口统计学数据"""
        patient = self._read_table('patient')
        
        # eICU直接有age列，但可能是字符串
        if 'age' in patient.columns:
            age_text = (
                patient['age'].astype('string').str.replace(r'\s+', '', regex=True)
            )
            censored = age_text.eq('>89').fillna(False)
            age = pd.to_numeric(age_text.mask(censored), errors='coerce').mask(
                censored, 90
            )
            _publish_age_interval(
                patient,
                age=age,
                lower=age,
                upper=age.mask(censored),
                grouped=censored,
                censored=censored,
            )
        
        # 住院时长
        if 'unitdischargeoffset' in patient.columns:
            patient['los_hours'] = patient['unitdischargeoffset'] / 60  # 分钟转小时
        
        # unitVisitNumber only orders unit stays within one hospitalization;
        # eICU cannot reliably order separate hospitalizations for one patient.
        if 'unitvisitnumber' in patient.columns:
            visit_number = pd.to_numeric(patient['unitvisitnumber'], errors='coerce')
            first_unit_stay = pd.Series(pd.NA, index=patient.index, dtype='boolean')
            first_unit_stay.loc[visit_number.notna()] = visit_number.eq(1)
            patient['first_unit_stay_within_hospitalization'] = first_unit_stay
        
        # 性别
        if 'gender' in patient.columns:
            patient['gender'] = patient['gender'].str.upper().str[0]
        
        # Generic survived is strictly hospital-discharge survival. Unit-level
        # status remains available under an endpoint-specific name and must not
        # substitute when hospitalDischargeStatus is absent.
        if 'hospitaldischargestatus' in patient.columns:
            status = patient['hospitaldischargestatus'].astype('string').str.strip().str.lower()
            survived = pd.Series(pd.NA, index=patient.index, dtype='boolean')
            survived.loc[status.eq('alive')] = True
            survived.loc[status.eq('expired')] = False
            patient['survived'] = survived
        if 'unitdischargestatus' in patient.columns:
            status = patient['unitdischargestatus'].astype('string').str.strip().str.lower()
            survived = pd.Series(pd.NA, index=patient.index, dtype='boolean')
            survived.loc[status.eq('alive')] = True
            survived.loc[status.eq('expired')] = False
            patient['unit_survived'] = survived
        
        # ID列标准化
        patient['patient_id'] = patient['patientunitstayid']
        
        return patient
    
    def _load_aumc_demographics(self) -> pd.DataFrame:
        """加载AUMC人口统计学数据"""
        admissions = self._read_table('admissions')
        
        # 年龄
        if 'agegroup' in admissions.columns:
            # Preserve the published interval. The midpoint remains available
            # for summaries, but exact inclusion thresholds use the bounds.
            age_bounds = {
                '18-39': (18.0, 39.0),
                '40-49': (40.0, 49.0),
                '50-59': (50.0, 59.0),
                '60-69': (60.0, 69.0),
                '70-79': (70.0, 79.0),
                '80+': (80.0, None),
            }
            bounds = admissions['agegroup'].map(age_bounds)
            age_lower = bounds.map(
                lambda value: value[0] if isinstance(value, tuple) else pd.NA
            )
            age_upper = bounds.map(
                lambda value: value[1] if isinstance(value, tuple) else pd.NA
            )
            age = bounds.map(
                lambda value: (
                    (value[0] + value[1]) / 2
                    if isinstance(value, tuple) and value[1] is not None
                    else (85.0 if isinstance(value, tuple) else pd.NA)
                )
            )
            known = bounds.map(lambda value: isinstance(value, tuple))
            _publish_age_interval(
                admissions,
                age=age,
                lower=age_lower,
                upper=age_upper,
                grouped=known,
                censored=admissions['agegroup'].eq('80+'),
            )
        
        # 住院时长
        if 'admittedat' in admissions.columns and 'dischargedat' in admissions.columns:
            # AUMC时间是毫秒
            admissions['los_hours'] = (
                admissions['dischargedat'] - admissions['admittedat']
            ) / (1000 * 3600)
        
        # admissioncount is the absolute per-patient ICU/MCU admission number;
        # sorting only the current extract would promote a later stay to first.
        if 'admissioncount' in admissions.columns:
            admission_count = pd.to_numeric(
                admissions['admissioncount'], errors='coerce'
            )
            first_stay = pd.Series(pd.NA, index=admissions.index, dtype='boolean')
            first_stay.loc[admission_count.eq(1)] = True
            first_stay.loc[admission_count.gt(1)] = False
            admissions['first_icu_stay'] = first_stay
        
        # 性别
        if 'gender' in admissions.columns:
            gender_map = {'Man': 'M', 'Vrouw': 'F', 'Male': 'M', 'Female': 'F'}
            admissions['gender'] = admissions['gender'].map(gender_map).fillna(
                admissions['gender'].str.upper().str[0]
            )
        
        # destination is survival at ICU/MCU discharge, not hospital discharge.
        # Preserve that endpoint explicitly; generic survived therefore remains
        # unavailable for AmsterdamUMCdb and fails closed when requested.
        if 'destination' in admissions.columns:
            destination = admissions['destination'].astype('string').str.strip().str.lower()
            known = destination.notna() & destination.ne('')
            survived = pd.Series(pd.NA, index=admissions.index, dtype='boolean')
            survived.loc[known] = ~destination.loc[known].str.contains(
                'died|death|deceased|overleden', regex=True
            )
            admissions['icu_survived'] = survived
        
        # ID列标准化
        admissions['patient_id'] = admissions['admissionid']
        
        return admissions
    
    def _load_hirid_demographics(self) -> pd.DataFrame:
        """加载HiRID人口统计学数据"""
        general = self._read_table('general_table')
        
        # HiRID已有age列
        if 'age' in general.columns:
            age = pd.to_numeric(general['age'], errors='coerce')
            top_coded = age.eq(90)
            # HiRID documents five-year bins but not whether the published
            # label is a lower edge, upper edge, or centre.  A +/- 5-year
            # envelope covers those encodings without inventing precision;
            # the published 90 bin also contains every older patient.
            _publish_age_interval(
                general,
                age=age,
                lower=(age - 5).clip(lower=0),
                upper=(age + 5).mask(top_coded),
                grouped=True,
                censored=top_coded,
            )
        elif 'admissiontime' in general.columns:
            # 如果没有age，尝试从其他来源获取
            pass
        
        # 住院时长
        if 'admissiontime' in general.columns and 'dischargetime' in general.columns:
            general['admissiontime'] = pd.to_datetime(general['admissiontime'])
            general['dischargetime'] = pd.to_datetime(general['dischargetime'])
            general['los_hours'] = (
                general['dischargetime'] - general['admissiontime']
            ).dt.total_seconds() / 3600
        
        # HiRID assigns a new patient ID to every ICU (re-)admission and does
        # not expose cross-admission patient linkage, so first stay is unknown.
        
        # 性别
        if 'sex' in general.columns:
            general['gender'] = general['sex'].map({'M': 'M', 'F': 'F', 'Male': 'M', 'Female': 'F'})
        
        # ID列标准化
        general['patient_id'] = general['patientid']
        
        return general
    
    def _load_mimic3_demographics(self) -> pd.DataFrame:
        """加载MIMIC-III人口统计学数据"""
        # 加载基础表
        icustays = self._read_table('icustays')
        patients = self._read_table('patients')
        admissions = self._read_table('admissions')
        
        # 合并 - MIMIC-III 使用 icustay_id
        from .io.identity import require_unique_keys

        require_unique_keys(icustays, ['icustay_id'], table='icustays')
        require_unique_keys(patients, ['subject_id'], table='patients')
        require_unique_keys(admissions, ['subject_id', 'hadm_id'], table='admissions')
        df = icustays.merge(patients, on='subject_id', how='left', validate='many_to_one')
        df = df.merge(admissions, on=['subject_id', 'hadm_id'], how='left', validate='many_to_one')
        
        # 计算年龄（入ICU时的年龄）
        if 'dob' in df.columns and 'intime' in df.columns:
            df['dob'] = pd.to_datetime(df['dob'])
            df['intime'] = pd.to_datetime(df['intime'])
            raw_age = _calendar_age_years(df['intime'], df['dob'])
            # Official tutorials identify the shifted DOB sentinel above 100.
            censored = raw_age.gt(100).fillna(False)
            age = raw_age.mask(censored, 90)
            _publish_age_interval(
                df,
                age=age,
                lower=age,
                upper=age.mask(censored),
                grouped=censored,
                censored=censored,
            )
        
        # 计算ICU住院时长（小时）
        if 'los' in df.columns:
            df['los_hours'] = df['los'] * 24  # los是天数
        elif 'intime' in df.columns and 'outtime' in df.columns:
            df['intime'] = pd.to_datetime(df['intime'])
            df['outtime'] = pd.to_datetime(df['outtime'])
            df['los_hours'] = (df['outtime'] - df['intime']).dt.total_seconds() / 3600
        
        # Generic first_icu_stay is patient-global. MIMIC exposes no absolute
        # patient ICU ordinal, and this extract has no history-completeness receipt.
        
        # 性别标准化
        if 'gender' in df.columns:
            df['gender'] = df['gender'].str.upper().str[0]  # 'M' or 'F'
        
        # 存活状态
        if 'hospital_expire_flag' in df.columns:
            df['survived'] = _hospital_survival_from_expire_flag(
                df['hospital_expire_flag']
            )
        
        # ID列标准化 - MIMIC-III 使用 icustay_id
        df['patient_id'] = df['icustay_id']
        
        return df
    
    def _load_sic_demographics(self) -> pd.DataFrame:
        """加载SICdb人口统计学数据"""
        # SICdb 使用 cases 表
        cases = self._read_table('cases')
        
        columns = {str(column).lower(): column for column in cases.columns}

        # SICdb publishes rounded age in AgeOnAdmission.
        age_column = columns.get('ageonadmission') or columns.get('age')
        if age_column is not None:
            age = pd.to_numeric(cases[age_column], errors='coerce')
            censored = age.ge(90)
            _publish_age_interval(
                cases,
                age=age,
                lower=(age - 5).clip(lower=0),
                upper=(age + 5).mask(censored),
                grouped=True,
                censored=censored,
            )

        # Both offsets are seconds from primary MetaVision admission. ICU LOS
        # starts at ICUOffset, so preceding surgery must be removed.
        time_of_stay = columns.get('timeofstay')
        icu_offset = columns.get('icuoffset')
        if time_of_stay is not None and icu_offset is not None:
            los_seconds = (
                pd.to_numeric(cases[time_of_stay], errors='coerce')
                - pd.to_numeric(cases[icu_offset], errors='coerce')
            )
            cases['los_hours'] = los_seconds.where(los_seconds >= 0) / 3600.0
        
        # OffsetAfterFirstAdmission has absolute semantics: zero identifies the
        # first admission, positive values identify readmissions even when the
        # first case is absent from the current extract. Negative/missing values
        # remain unknown. Duplicate zeroes for one patient are ambiguous.
        patient_id = columns.get('patientid')
        first_admission_offset = columns.get('offsetafterfirstadmission')
        if patient_id is not None and first_admission_offset is not None:
            patient = cases[patient_id]
            offset = pd.to_numeric(cases[first_admission_offset], errors='coerce')
            first_stay = pd.Series(pd.NA, index=cases.index, dtype='boolean')
            first_stay.loc[offset.gt(0)] = False
            zero_with_patient = offset.eq(0) & patient.notna()
            if zero_with_patient.any():
                zero_count = zero_with_patient.groupby(patient).transform('sum')
                first_stay.loc[zero_with_patient & zero_count.eq(1)] = True
            cases['first_icu_stay'] = first_stay
        
        # 性别
        if 'Sex' in cases.columns:
            cases['gender'] = cases['Sex'].map({0: 'F', 1: 'M', 'Female': 'F', 'Male': 'M', 'F': 'F', 'M': 'M'})
        elif 'sex' in cases.columns:
            cases['gender'] = cases['sex'].map({0: 'F', 1: 'M', 'Female': 'F', 'Male': 'M', 'F': 'F', 'M': 'M'})
        
        # HospitalDischargeType is the hospital-discharge endpoint. OffsetOfDeath
        # is one-year follow-up and must not be substituted for discharge survival.
        discharge_column = columns.get('hospitaldischargetype')
        if discharge_column is not None:
            discharge = cases[discharge_column]
            numeric = pd.to_numeric(discharge, errors='coerce')
            survived = pd.Series(pd.NA, index=cases.index, dtype='boolean')
            # Discharge types are release-specific codes, read by label from
            # d_references. Without that table the status stays unknown.
            from .source_death_times import SicReferenceUnavailable, sic_discharge_codes
            try:
                codes = sic_discharge_codes(self._read_table('d_references'))
            except (SourceTableNotInstalled, SicReferenceUnavailable) as exc:
                # Only a d_references the installation does not contain, or
                # one without the discharge labels, leaves survival unknown;
                # a listed table whose files are gone propagates
                # (StorageIntegrityError) instead of becoming "unknown".
                logger.warning("SICdb survival unavailable: %s", exc)
            else:
                survived.loc[numeric.isin(codes.survived)] = True
                survived.loc[numeric.isin(codes.deceased)] = False
            text = discharge.astype(str).str.strip().str.lower()
            survived.loc[text.eq('survived')] = True
            survived.loc[text.isin(['deceased', 'sterbefall'])] = False
            cases['survived'] = survived
        
        # ID列标准化 - SICdb 使用 CaseID
        case_id = columns.get('caseid')
        if case_id is not None:
            cases['patient_id'] = cases[case_id]
        
        return cases
    
    def _validated(self, table_name: str, loader: Path):
        """The storage policy's validated file set for the location chosen here."""
        if getattr(self, "_storage", None) is None:
            from .datasource import storage_source

            self._storage = storage_source(self.database, self.data_path)
        return self._storage.resolve_target_files(table_name, loader=loader)

    def _read_csv(self, table_name: str, path: Path) -> pd.DataFrame:
        from .datasource import storage_source
        from .storage_layout import csv_table_scan

        csv_table_scan(storage_source(self.database, self.data_path), table_name, path)
        fields = _MIMIC_DEMOGRAPHIC_FIELDS.get(table_name) if self._database_family == "mimic" else None
        if not fields:
            return pd.read_csv(path)
        physical = resolve_identity_columns(read_identity_csv_header(path), fields, table=table_name)
        return pd.read_csv(path).rename(columns={name: logical for logical, name in physical.items()})

    def _read_table(self, table_name: str) -> pd.DataFrame:
        """Read ``table_name`` through the storage owner.

        The storage policy (:func:`storage_layout.resolve_table_files`)
        decides which installation is read, bucket or flat, before this
        reader decides that a table is missing. A table the conversion
        manifest lists whose files are gone raises
        :class:`StorageIntegrityError` there; only a table the installation
        does not contain at all is :class:`SourceTableNotInstalled`
        (a ``FileNotFoundError``), which optional readers may treat as absent.
        """
        if self.data_path is None:
            raise ValueError("data_path未设置")
        if getattr(self, "_storage", None) is None:
            from .datasource import storage_source

            self._storage = storage_source(self.database, self.data_path)

        fields = _MIMIC_DEMOGRAPHIC_FIELDS.get(table_name) if self._database_family == "mimic" else None

        def read_parquet(path: Path) -> pd.DataFrame:
            if not fields:
                return pd.read_parquet(path)
            physical = resolve_identity_columns(parquet_columns(path), fields, table=table_name)
            return pd.read_parquet(path).rename(
                columns={name: logical for logical, name in physical.items()},
            )

        files = self._storage.resolve_target_files(table_name)
        if files:
            # Path order, as the former directory and bucket listings.
            frames = [read_parquet(f) for f in sorted(files)]
            return frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)

        # No Parquet installation of the table: a CSV export, admitted by the
        # same policy, or a Parquet file at a non-standard depth, which the
        # policy then validates as this table's scan.
        search_dirs = [self.data_path]
        for sub in ['icu', 'hosp']:
            sub_path = self.data_path / sub
            if sub_path.is_dir():
                search_dirs.append(sub_path)
        names = (table_name,)
        if self._database_family == "mimic" and self.database != self._database_family:
            names += (table_name.upper(),)
        for search_dir in search_dirs:
            for name in names:
                for ext in [".csv.gz", ".csv"]:
                    path = search_dir / f"{name}{ext}"
                    if path.exists():
                        return self._read_csv(table_name, path)
        for ext in [".parquet", ".csv.gz", ".csv"]:
            for name in (table_name,) if ext == ".parquet" else names:
                found = sorted(self.data_path.rglob(f"{name}{ext}"))
                if found:
                    path = found[0]
                    if ext == ".parquet":
                        (path,) = self._validated(table_name, path)
                        return read_parquet(path)
                    return self._read_csv(table_name, path)

        raise SourceTableNotInstalled(table_name, self.data_path)

    def filter(
        self,
        age_min: Optional[float] = None,
        age_max: Optional[float] = None,
        first_icu_stay: Optional[bool] = None,
        los_min: Optional[float] = None,
        los_max: Optional[float] = None,
        gender: Optional[str] = None,
        survived: Optional[bool] = None,
        has_sepsis: Optional[bool] = None,
        return_dataframe: bool = False,
    ) -> Union[List[int], pd.DataFrame]:
        """
        根据条件筛选患者
        
        Args:
            age_min: 最小年龄
            age_max: 最大年龄
            first_icu_stay: 是否首次入ICU
            los_min: 最短住院时长（小时）
            los_max: 最长住院时长（小时）
            gender: 性别 ('M' 或 'F')
            survived: 是否存活至医院出院（hospital-discharge endpoint）
            has_sepsis: 是否有Sepsis（需要额外加载诊断数据）
            return_dataframe: 是否返回完整DataFrame而非仅ID列表
        
        Returns:
            患者ID列表或DataFrame
        """
        criteria = FilterCriteria(
            age_min=age_min, age_max=age_max,
            first_icu_stay=first_icu_stay,
            los_min=los_min, los_max=los_max,
            gender=gender, survived=survived,
            has_sepsis=has_sepsis
        )
        
        # 加载数据
        df = self._load_demographics()
        original_count = len(df)
        self._last_original_count = original_count
        self._last_selection_steps = ()
        steps: List[Dict[str, Any]] = []
        
        if self.verbose:
            logger.info(f"开始筛选: 原始患者数 {original_count}")
        
        # 应用筛选条件
        mask = pd.Series([True] * len(df), index=df.index)

        requested_columns = {
            'age': ('age', age_min is not None or age_max is not None),
            'first_icu_stay': ('first_icu_stay', first_icu_stay is not None),
            'los': ('los_hours', los_min is not None or los_max is not None),
            'gender': ('gender', gender is not None),
            'survived': ('survived', survived is not None),
        }
        for criterion, (column, requested) in requested_columns.items():
            if requested and (column not in df.columns or df[column].notna().sum() == 0):
                raise PatientFilterCriterionError(
                    'patient_filter_criterion_unavailable',
                    criterion,
                    f"Requested criterion {criterion!r} is unavailable for {self.database!r}.",
                )
        
        # 年龄筛选
        before = mask.copy()
        age_missing = pd.Series(False, index=df.index)
        if (
            (age_min is not None or age_max is not None)
            and {'age_lower', 'age_upper'}.issubset(df.columns)
        ):
            lower = pd.to_numeric(df['age_lower'], errors='coerce')
            upper = pd.to_numeric(df['age_upper'], errors='coerce')
            # An interval without either bound is an age the source lacks; an
            # open interval (90 and over) is an age it states.
            age_missing = lower.isna() & upper.isna()
            if age_min is not None:
                split = lower.lt(age_min) & (upper.isna() | upper.ge(age_min))
                if split.any():
                    raise PatientFilterCriterionError(
                        'patient_filter_grouped_age_indeterminate',
                        'age',
                        f"age_min={age_min} splits a published age interval "
                        f"for {self.database!r}.",
                    )
                mask &= lower.ge(age_min).fillna(False)
            if age_max is not None:
                split = lower.le(age_max) & (upper.isna() | upper.gt(age_max))
                if split.any():
                    raise PatientFilterCriterionError(
                        'patient_filter_grouped_age_indeterminate',
                        'age',
                        f"age_max={age_max} splits a published age interval "
                        f"for {self.database!r}.",
                    )
                mask &= upper.le(age_max).fillna(False)
        else:
            if age_min is not None or age_max is not None:
                age_missing = df['age'].isna()
            if age_min is not None:
                mask &= df['age'] >= age_min
            if age_max is not None:
                mask &= df['age'] <= age_max
        if age_min is not None or age_max is not None:
            steps.append(
                _selection_step(
                    'age', before, mask, age_missing, age_min=age_min, age_max=age_max
                )
            )
        
        # 首次入ICU
        if first_icu_stay is not None:
            before = mask.copy()
            mask &= df['first_icu_stay'] == first_icu_stay
            steps.append(
                _selection_step(
                    'first_icu_stay',
                    before,
                    mask,
                    df['first_icu_stay'].isna(),
                    first_icu_stay=first_icu_stay,
                )
            )
        
        # 住院时长
        if los_min is not None or los_max is not None:
            before = mask.copy()
            if los_min is not None:
                mask &= df['los_hours'] >= los_min
            if los_max is not None:
                mask &= df['los_hours'] <= los_max
            steps.append(
                _selection_step(
                    'los',
                    before,
                    mask,
                    df['los_hours'].isna(),
                    los_min=los_min,
                    los_max=los_max,
                )
            )
        
        # 性别
        if gender is not None:
            before = mask.copy()
            mask &= df['gender'].str.upper() == gender.upper()
            steps.append(
                _selection_step(
                    'gender', before, mask, df['gender'].isna(), gender=gender
                )
            )
        
        # 存活状态
        if survived is not None:
            before = mask.copy()
            mask &= df['survived'] == survived
            steps.append(
                _selection_step(
                    'survived', before, mask, df['survived'].isna(), survived=survived
                )
            )
        
        # Sepsis筛选（需要额外处理）
        if has_sepsis is not None:
            before = mask.copy()
            positive_ids, negative_ids = self._get_sepsis_status_ids()
            mask &= df['patient_id'].isin(positive_ids if has_sepsis else negative_ids)
            # A stay neither set holds has no Sepsis-3 status.
            steps.append(
                _selection_step(
                    'has_sepsis',
                    before,
                    mask,
                    ~df['patient_id'].isin(positive_ids | negative_ids),
                    has_sepsis=has_sepsis,
                )
            )
        
        # 应用筛选
        result = df[mask].copy()
        
        # 保存结果
        self._last_criteria = criteria
        self._last_result = result
        self._last_selection_steps = tuple(steps)
        
        if self.verbose:
            logger.info(f"筛选完成: {len(result)}/{original_count} ({len(result)/original_count*100:.1f}%)")
        
        if return_dataframe:
            return result
        else:
            return result['patient_id'].tolist()
    
    def last_selection_steps(self) -> Tuple[Dict[str, Any], ...]:
        """The last filter's criteria in the order it applied them, with their counts.

        One entry per requested criterion (``age``, ``first_icu_stay``,
        ``los``, ``gender``, ``survived``, ``has_sepsis``): the stays before
        it, the stays it excluded (``n_excluded_missing`` of them for want of
        a value) and the stays left.  A stay is counted under the first
        criterion that excludes it, so the steps add up to the stays the
        filter dropped.  Empty before a filter has run.
        """

        return tuple(
            {**step, "parameters": dict(step["parameters"])}
            for step in self._last_selection_steps
        )

    def _get_sepsis_patients(self) -> set:
        """Compatibility projection: observed Sepsis-3 positives only."""
        return self._get_sepsis_status_ids()[0]

    def _get_sepsis_status_ids(self) -> tuple[set, set]:
        """获取 Sepsis 患者 ID 集合。

        使用 EasyICU 的 Sepsis-3 定义（疑似感染 susp_inf + SOFA），而非 ICD
        诊断编码。Sepsis-3 是推导出来的概念，没有便宜的查表捷径：本函数会触发
        一次完整的 load_sepsis3 推导，这是保证队列定义正确的必要代价。ICD 编码
        的脓毒症（A40/A41 等）只覆盖真实 Sepsis-3 队列的一个子集，不能作为代理。
        """
        try:
            from easyicu.api import load_sepsis3
            sep3 = load_sepsis3(database=self.database, data_path=self.data_path)
        except StorageIntegrityError:
            raise
        except Exception as e:
            raise PatientFilterCriterionError(
                'patient_filter_sepsis_unascertainable',
                'has_sepsis',
                'Sepsis-3 derivation failed; the cohort cannot encode unknown as negative.',
            ) from e

        if not isinstance(sep3, pd.DataFrame) or sep3.empty:
            return set(), set()

        id_candidates = ['stay_id', 'icustay_id', 'patientunitstayid',
                         'admissionid', 'patientid', 'CaseID']
        id_col = next((c for c in id_candidates if c in sep3.columns), None)
        if id_col is None:
            raise PatientFilterCriterionError(
                'patient_filter_sepsis_identifier_unavailable',
                'has_sepsis',
                'The Sepsis-3 result has no supported ICU-stay identifier.',
            )

        value_candidates = ['sep3', 'sep3_sofa2', 'sep3_sofa1']
        value_col = next((c for c in value_candidates if c in sep3.columns), None)
        if value_col is None:
            raise PatientFilterCriterionError(
                'patient_filter_sepsis_label_unavailable', 'has_sepsis',
                'Sepsis-3 requires explicit labels; row presence is not a diagnosis.',
            )

        text = sep3[value_col].astype('string').str.strip().str.lower()
        vals = pd.to_numeric(sep3[value_col], errors='coerce')
        positive = vals.eq(1) | text.isin({'true', 't', 'yes', 'y'})
        negative = vals.eq(0) | text.isin({'false', 'f', 'no', 'n'})
        # Any observed positive establishes positivity. A negative stay needs
        # only explicit negatives throughout the returned derivation; absent,
        # unparseable, or mixed negative/unknown rows never establish absence.
        positive_ids = set(sep3.loc[positive.fillna(False), id_col].dropna())
        all_negative = negative.fillna(False).groupby(sep3[id_col]).all()
        negative_ids = set(all_negative.index[all_negative]) - positive_ids
        return positive_ids, negative_ids
    
    def get_filter_summary(self) -> Dict[str, Any]:
        """获取筛选结果摘要"""
        if self._last_result is None:
            return {"error": "未执行筛选"}
        
        df = self._last_result
        summary = {
            "筛选条件": str(self._last_criteria),
            "筛选后患者数": len(df),
        }
        
        # 统计信息
        if 'age' in df.columns:
            summary["年龄分布"] = {
                "均值": round(df['age'].mean(), 1),
                "中位数": round(df['age'].median(), 1),
                "范围": f"{df['age'].min():.0f}-{df['age'].max():.0f}"
            }
        
        if 'los_hours' in df.columns:
            summary["住院时长(小时)"] = {
                "均值": round(df['los_hours'].mean(), 1),
                "中位数": round(df['los_hours'].median(), 1),
            }
        
        if 'gender' in df.columns:
            gender_dist = df['gender'].value_counts(normalize=True)
            summary["性别分布"] = {
                k: f"{v*100:.1f}%" for k, v in gender_dist.items()
            }
        
        if 'survived' in df.columns:
            survival_rate = df['survived'].mean() * 100
            summary["存活率"] = f"{survival_rate:.1f}%"
        
        return summary
    
    def get_cohort_comparison(
        self,
        group_by: str = 'survived',
        custom_groups: Optional[Dict[str, List]] = None
    ) -> pd.DataFrame:
        """
        获取队列对比统计
        
        Args:
            group_by: 分组依据列名 ('survived', 'gender', 'first_icu_stay' 等)
            custom_groups: 自定义分组 {组名: [患者ID列表]}
        
        Returns:
            对比统计DataFrame
        """
        if self._last_result is None:
            raise ValueError("请先执行filter()筛选")
        
        df = self._last_result
        
        if custom_groups is not None:
            # 使用自定义分组
            df = df.copy()
            df['group'] = 'Other'
            for group_name, patient_ids in custom_groups.items():
                df.loc[df['patient_id'].isin(patient_ids), 'group'] = group_name
            group_col = 'group'
        else:
            group_col = group_by
        
        if group_col not in df.columns:
            raise ValueError(f"列 {group_col} 不存在")
        
        # 统计各组
        stats = []
        for group_name, group_df in df.groupby(group_col):
            stat = {
                '组别': group_name,
                '患者数': len(group_df),
                '占比': f"{len(group_df)/len(df)*100:.1f}%",
            }
            
            if 'age' in group_df.columns:
                stat['年龄(均值±SD)'] = f"{group_df['age'].mean():.1f}±{group_df['age'].std():.1f}"
            
            if 'los_hours' in group_df.columns:
                stat['住院时长(中位数)'] = f"{group_df['los_hours'].median():.1f}h"
            
            if 'gender' in group_df.columns:
                male_pct = (group_df['gender'] == 'M').mean() * 100
                stat['男性占比'] = f"{male_pct:.1f}%"
            
            if 'survived' in group_df.columns:
                stat['存活率'] = f"{group_df['survived'].mean()*100:.1f}%"
            
            stats.append(stat)
        
        return pd.DataFrame(stats)


def filter_patients(
    database: str = 'miiv',
    data_path: Optional[Union[str, Path]] = None,
    age_min: Optional[float] = None,
    age_max: Optional[float] = None,
    first_icu_stay: Optional[bool] = None,
    los_min: Optional[float] = None,
    los_max: Optional[float] = None,
    gender: Optional[str] = None,
    survived: Optional[bool] = None,
    has_sepsis: Optional[bool] = None,
    verbose: bool = False,
    return_dataframe: bool = False,
) -> Union[List[int], pd.DataFrame]:
    """
    便捷函数：根据条件筛选患者
    
    Args:
        database: 数据库类型
        data_path: 数据路径
        age_min: 最小年龄
        age_max: 最大年龄
        first_icu_stay: 是否首次入ICU
        los_min: 最短住院时长（小时）
        los_max: 最长住院时长（小时）
        gender: 性别 ('M' 或 'F')
        survived: 是否存活出院
        has_sepsis: 是否有Sepsis
        verbose: 显示详细信息
        return_dataframe: 返回DataFrame而非ID列表
    
    Returns:
        患者ID列表或DataFrame
    
    Examples:
        >>> # 筛选18-80岁首次入ICU的患者
        >>> ids = filter_patients(
        ...     database='miiv',
        ...     data_path='/path/to/data',
        ...     age_min=18, age_max=80,
        ...     first_icu_stay=True
        ... )
        >>> print(f"筛选到 {len(ids)} 名患者")
        >>>
        >>> # 筛选Sepsis患者
        >>> sepsis_ids = filter_patients(
        ...     database='miiv',
        ...     data_path='/path/to/data',
        ...     has_sepsis=True
        ... )
    """
    pf = PatientFilter(database=database, data_path=data_path, verbose=verbose)
    return pf.filter(
        age_min=age_min, age_max=age_max,
        first_icu_stay=first_icu_stay,
        los_min=los_min, los_max=los_max,
        gender=gender, survived=survived,
        has_sepsis=has_sepsis,
        return_dataframe=return_dataframe
    )


def get_cohort_stats(
    patient_ids: List[int],
    database: str = 'miiv',
    data_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    获取患者队列统计信息
    
    Args:
        patient_ids: 患者ID列表
        database: 数据库类型
        data_path: 数据路径
    
    Returns:
        统计信息字典
    """
    pf = PatientFilter(database=database, data_path=data_path)
    df = pf._load_demographics()
    df = df[df['patient_id'].isin(patient_ids)]
    
    stats = {
        "患者数": len(df),
    }
    
    if 'age' in df.columns:
        stats["年龄"] = {
            "均值": round(df['age'].mean(), 1),
            "标准差": round(df['age'].std(), 1),
            "中位数": round(df['age'].median(), 1),
            "Q1": round(df['age'].quantile(0.25), 1),
            "Q3": round(df['age'].quantile(0.75), 1),
        }
    
    if 'gender' in df.columns:
        gender_counts = df['gender'].value_counts()
        stats["性别"] = gender_counts.to_dict()
    
    if 'los_hours' in df.columns:
        stats["住院时长(小时)"] = {
            "均值": round(df['los_hours'].mean(), 1),
            "中位数": round(df['los_hours'].median(), 1),
        }
    
    if 'survived' in df.columns:
        stats["存活率"] = f"{df['survived'].mean()*100:.1f}%"
    
    if 'first_icu_stay' in df.columns:
        stats["首次入ICU占比"] = f"{df['first_icu_stay'].mean()*100:.1f}%"
    
    return stats
