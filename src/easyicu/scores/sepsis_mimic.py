"""Native MIMIC-IV suspicion clocks for the composite Sepsis-3 pin."""

from ..datasource import _get_duckdb_connection
from ..storage_layout import parquet_relation

# Drug substrings from mimic-code v3.0.1 medication/antibiotic.sql.
_DRUGS = (
    "adoxa|ala-tet|alodox|amikacin|amikin|amoxicill|amphotericin|anidulafungin|ancef|"
    "clavulanate|ampicillin|augmentin|avelox|avidoxy|azactam|azithromycin|aztreonam|"
    "axetil|bactocill|bactrim|bactroban|bethkis|biaxin|bicillin l-a|cayston|cefazolin|"
    "cedax|cefoxitin|ceftazidime|cefaclor|cefadroxil|cefdinir|cefditoren|cefepime|"
    "cefotan|cefotetan|cefotaxime|ceftaroline|cefpodoxime|cefpirome|cefprozil|"
    "ceftibuten|ceftin|ceftriaxone|cefuroxime|cephalexin|cephalothin|cephapririn|"
    "chloramphenicol|cipro|claforan|clarithromycin|cleocin|clindamycin|cubicin|"
    "dicloxacillin|dirithromycin|doryx|doxycy|duricef|dynacin|ery-tab|eryped|eryc|"
    "erythrocin|erythromycin|factive|flagyl|fortaz|furadantin|garamycin|gentamicin|"
    "kanamycin|keflex|kefzol|ketek|levaquin|levofloxacin|lincocin|linezolid|macrobid|"
    "macrodantin|maxipime|mefoxin|metronidazole|meropenem|methicillin|minocin|"
    "minocycline|monodox|monurol|morgidox|moxatag|moxifloxacin|mupirocin|myrac|"
    "nafcillin|neomycin|nicazel doxy 30|nitrofurantoin|norfloxacin|noroxin|ocudox|"
    "ofloxacin|omnicef|oracea|oraxyl|oxacillin|pc pen vk|pce dispertab|panixine|"
    "pediazole|penicillin|periostat|pfizerpen|piperacillin|tazobactam|primsol|proquin|"
    "raniclor|rifadin|rifampin|rocephin|smz-tmp|septra|solodyn|spectracef|"
    "streptomycin|sulfadiazine|sulfamethoxazole|trimethoprim|sulfatrim|sulfisoxazole|"
    "suprax|synercid|tazicef|tetracycline|timentin|tobramycin|unasyn|vancocin|"
    "vancomycin|vantin|vibativ|vibra-tabs|vibramycin|zinacef|zithromax|zosyn|zyvox"
)


def mimic_suspicion(source, ids, *, abx=None, samp=None):
    stays = source.load_table(
        "icustays", columns=["stay_id", "hadm_id", "subject_id", "intime", "outtime"]
    ).data
    if ids is not None:
        stays = stays.loc[stays.stay_id.isin(ids)]
    prescriptions, cultures = (
        parquet_relation(files, ordered=False)
        if (files := source.resolve_target_files(table))
        else None
        for table in ("prescriptions", "microbiologyevents")
    )
    if prescriptions is None or cultures is None:
        return None
    antibiotic_input = "antibiotics" if abx is None else "abx"
    specimen_input = "specimens" if samp is None else "samp"
    with _get_duckdb_connection().cursor() as db:
        return db.sql(f"""
            WITH orders AS (
                SELECT p.subject_id, p.drug, p.route, p.starttime::TIMESTAMP AS starttime,
                    s.stay_id, s.intime
                FROM {prescriptions} p JOIN stays s ON p.hadm_id = s.hadm_id
                    AND p.starttime::TIMESTAMP >= s.intime AND p.starttime::TIMESTAMP < s.outtime
            ), antibiotics AS (
                SELECT DISTINCT subject_id, stay_id, intime, starttime
                FROM orders SEMI JOIN (
                    SELECT DISTINCT drug, route FROM {prescriptions}
                    WHERE regexp_matches(lower(drug), '{_DRUGS}')
                      AND NOT regexp_matches(lower(drug), 'cream|desensitization|ophth oint|gel')
                      AND drug_type <> 'BASE' AND route NOT IN ('OU','OS','OD','AU','AS','AD','TP')
                      AND NOT regexp_matches(lower(route), 'ear|eye')
                ) USING (drug, route)
            ), specimens AS (
                SELECT max(subject_id) AS subject_id, max(chartdate)::DATE AS day,
                    max(charttime::TIMESTAMP) AS clock, max(spec_type_desc) AS specimen
                FROM {cultures} SEMI JOIN stays USING (subject_id) GROUP BY micro_specimen_id
            ), pairs AS (
                SELECT a.*, day, clock, specimen, preceding
                FROM {antibiotic_input} a JOIN {specimen_input} USING (subject_id)
                CROSS JOIN (VALUES (true), (false)) branches(preceding)
                WHERE CASE WHEN preceding THEN coalesce(
                    clock < starttime AND clock >= starttime - INTERVAL 72 HOUR,
                    day BETWEEN starttime::DATE - 3 AND starttime::DATE
                ) ELSE coalesce(
                    clock > starttime AND clock <= starttime + INTERVAL 24 HOUR,
                    day BETWEEN starttime::DATE AND starttime::DATE + 1
                ) END
                QUALIFY row_number() OVER (
                    PARTITION BY stay_id, starttime, preceding ORDER BY day NULLS FIRST, clock NULLS LAST
                ) = 1
            )
            SELECT stay_id, epoch(coalesce(
                max(coalesce(clock, day::TIMESTAMP)) FILTER (WHERE preceding), starttime
            ) - intime)/3600 AS charttime, true AS susp_inf
            FROM pairs GROUP BY stay_id, starttime, intime HAVING count(specimen) > 0
            ORDER BY stay_id, charttime
        """).df()
