-- Synthetic stock tables used by the live reference and witness queries.
ALTER TABLE mimiciv_icu.icustays ADD COLUMN los DOUBLE;
UPDATE mimiciv_icu.icustays SET los = epoch(outtime-intime)/86400;
ALTER TABLE mimiciv_icu.chartevents ADD COLUMN storetime TIMESTAMP;
UPDATE mimiciv_icu.chartevents SET storetime=charttime;

CREATE VIEW replay_lab_clock AS
SELECT l.*, r.key FROM mimiciv_hosp.labevents l JOIN replay_lab_items r USING(itemid);
CREATE VIEW replay_chart_clock AS
SELECT c.*, r.key FROM mimiciv_icu.chartevents c JOIN replay_chart_items r USING(itemid);
CREATE TABLE mimiciv_derived.enzyme AS
SELECT subject_id,hadm_id,charttime,bili_dir bilirubin_direct,ggt,ldh ld_ldh,amylase,
       bili bilirubin_total,ck ck_cpk,ckmb ck_mb,alt,ast,alp
FROM (PIVOT replay_lab_clock ON key USING first(valuenum) GROUP BY subject_id,hadm_id,charttime);
CREATE TABLE mimiciv_derived.chemistry AS
SELECT subject_id,hadm_id,charttime,crea creatinine,glu glucose,na sodium,k potassium,
       bun,cl chloride,bicar bicarbonate,ca calcium,alb albumin,18.::DOUBLE aniongap
FROM (PIVOT replay_lab_clock ON key USING first(valuenum) GROUP BY subject_id,hadm_id,charttime);
CREATE TABLE mimiciv_derived.bg AS
SELECT subject_id,hadm_id,charttime,'ART.' specimen,lact lactate,ph,po2,pco2,
       fio2_lab fio2,fio2_lab fio2_chartevents,po2 / fio2_lab * 100 pao2fio2ratio
FROM (PIVOT replay_lab_clock ON key USING first(valuenum) GROUP BY subject_id,hadm_id,charttime);
CREATE TABLE mimiciv_derived.complete_blood_count AS
SELECT subject_id,hadm_id,charttime,rbc,mch,mchc,mcv,rdw,wbc,plt platelet,hgb hemoglobin,hct hematocrit
FROM (PIVOT replay_lab_clock ON key USING first(valuenum) GROUP BY subject_id,hadm_id,charttime);
CREATE TABLE mimiciv_derived.blood_differential AS
SELECT subject_id,hadm_id,charttime,lymph lymphocytes,neut neutrophils,eos eosinophils,
       basos basophils,monos monocytes,lymph_abs lymphocytes_abs,neut_abs neutrophils_abs,bnd bands
FROM (PIVOT replay_lab_clock ON key USING first(valuenum) GROUP BY subject_id,hadm_id,charttime);
CREATE TABLE mimiciv_derived.coagulation AS
SELECT subject_id,hadm_id,charttime,d_dimer,fgn fibrinogen,inr_pt inr,pt,ptt
FROM (PIVOT replay_lab_clock ON key USING first(valuenum) GROUP BY subject_id,hadm_id,charttime);
CREATE TABLE mimiciv_derived.cardiac_marker AS
SELECT subject_id,hadm_id,charttime,ntprobnp,tnt troponin_t
FROM (PIVOT replay_lab_clock ON key USING first(valuenum) GROUP BY subject_id,hadm_id,charttime);
CREATE TABLE mimiciv_derived.inflammation AS SELECT subject_id,charttime,valuenum crp FROM replay_lab_clock WHERE key='crp';
CREATE TABLE mimiciv_derived.vitalsign AS
SELECT stay_id,charttime,hr heart_rate,map mbp,sbp,dbp,resp resp_rate,temp temperature,spo2
FROM (PIVOT replay_chart_clock ON key USING first(valuenum) GROUP BY stay_id,charttime);
CREATE TABLE mimiciv_derived.ventilator_setting AS
SELECT stay_id,charttime,peep,tidal_vol tidal_volume_observed,fio2_chart fio2
FROM (PIVOT replay_chart_clock ON key USING first(valuenum) GROUP BY stay_id,charttime);
CREATE TABLE mimiciv_derived.icp AS SELECT stay_id,charttime,valuenum icp FROM replay_chart_clock WHERE key='icp';
CREATE TABLE mimiciv_derived.oxygen_delivery AS SELECT stay_id,charttime,valuenum o2_flow FROM replay_chart_clock WHERE key='o2_flow';

CREATE TABLE mimiciv_derived.first_day_lab AS
SELECT 1 stay_id,1.1875 bilirubin_direct_max,41.5625 ggt_max,237.5 ld_ldh_max,53.4375 amylase_max,
       1.1875 creatinine_max,.875 creatinine_min,2.375 lactate_max,2.375 bilirubin_total_max,
       87.5 platelets_min,11.875 wbc_max,130.625 glucose_max,166.25 sodium_max,122.5 sodium_min,
       4.75 potassium_max,3.5 potassium_min,1.75 abs_lymphocytes_min,5.9375 abs_neutrophils_max,
       593.75 d_dimer_max,218.75 fibrinogen_min,15.75 bun_min,21.375 bun_max,9.625 hemoglobin_min,
       13.0625 hemoglobin_max,29.75 hematocrit_min,40.375 hematocrit_max,1.05 inr_min,1.425 inr_max,
       11.375 pt_min,15.4375 pt_max,29.75 ptt_min,40.375 ptt_max,88.375 chloride_min,
       119.9375 chloride_max,20.125 bicarbonate_min,27.3125 bicarbonate_max,7.7 calcium_min,
       10.45 calcium_max,3.0625 albumin_min,4.15625 albumin_max,18. aniongap_min,18. aniongap_max,
       78.75 ck_cpk_min,106.875 ck_cpk_max,3.5 ck_mb_min,4.75 ck_mb_max,21.875 alt_min,
       29.6875 alt_max,22.75 ast_min,30.875 ast_max,29.75 alp_min,40.375 alp_max;
CREATE TABLE mimiciv_derived.first_day_bg AS SELECT 1 stay_id,2.375 lactate_max;
CREATE TABLE mimiciv_derived.first_day_bg_art AS
SELECT 1 stay_id,7.3 ph_min,7.7 ph_max,64.75 po2_min,87.875 po2_max,26.25 pco2_min,
       35.625 pco2_max,148. pao2fio2ratio_min,148. pao2fio2ratio_max;
CREATE TABLE mimiciv_derived.first_day_vitalsign AS
SELECT 1 stay_id,118.75 heart_rate_max,87.5 heart_rate_min,54.25 mbp_min,105. sbp_min,
       28.5 resp_rate_max,37. temperature_max,77. spo2_min,56. dbp_min,76. dbp_max;
CREATE TABLE mimiciv_derived.gcs AS
SELECT 1 stay_id,TIMESTAMP '2000-01-02' + h*INTERVAL '1 hour' charttime,
       eyes gcs_eyes,motor gcs_motor,verbal gcs_verbal,eyes+motor+verbal gcs
FROM (VALUES (0,4,6,5),(4,2,4,4),(24,1,2,1)) t(h,eyes,motor,verbal);
CREATE TABLE mimiciv_derived.first_day_gcs AS SELECT 1 stay_id,4 gcs_min,1 gcs_eyes,2 gcs_motor,1 gcs_verbal;
CREATE TABLE mimiciv_derived.icustay_detail AS
SELECT s.stay_id,p.gender,p.anchor_age AS admission_age,s.los AS los_icu,
       s.intime icu_intime,s.outtime icu_outtime,epoch(a.dischtime-a.admittime)/86400 los_hospital
FROM mimiciv_icu.icustays s JOIN mimiciv_hosp.patients p USING(subject_id)
JOIN mimiciv_hosp.admissions a USING(hadm_id);
CREATE TABLE mimiciv_derived.age AS SELECT DISTINCT hadm_id,admission_age age FROM mimiciv_icu.icustays JOIN mimiciv_derived.icustay_detail USING(stay_id);
CREATE TABLE mimiciv_derived.charlson AS SELECT 1 hadm_id,6 charlson_comorbidity_index,
    1 myocardial_infarct,1 renal_disease,1 diabetes_without_cc,0 diabetes_with_cc,0 malignant_cancer,0 metastatic_solid_tumor;
CREATE TABLE mimiciv_derived.rrt AS
SELECT * FROM (VALUES (1,TIMESTAMP '2000-01-02 02:00',0),(2,TIMESTAMP '2000-01-01 18:00',0),
                      (2,TIMESTAMP '2000-01-02 02:00',1),
                      (4,TIMESTAMP '2000-01-02 02:00',0))
t(stay_id,charttime,dialysis_active);
CREATE TABLE mimiciv_derived.first_day_rrt AS
SELECT stay_id,max(dialysis_active) dialysis_active FROM mimiciv_derived.rrt GROUP BY stay_id;
CREATE TABLE mimiciv_derived.crrt AS SELECT 1 stay_id,TIMESTAMP '2000-01-02 02:00' charttime,'CVVHDF' crrt_mode;
CREATE TABLE mimiciv_derived.ventilation AS
SELECT 1 stay_id,TIMESTAMP '2000-01-02 02:00' starttime,TIMESTAMP '2000-01-02 10:00' endtime,'InvasiveVent' ventilation_status
UNION ALL SELECT 4,TIMESTAMP '2000-01-02 02:00',TIMESTAMP '2000-01-02 10:00','None';
CREATE TABLE mimiciv_derived.height AS SELECT 1 stay_id,172.72 height,TIMESTAMP '2000-01-02 01:00' charttime;
CREATE TABLE mimiciv_derived.first_day_height AS SELECT * FROM mimiciv_derived.height;
CREATE TABLE mimiciv_derived.weight_durations AS
SELECT 1 stay_id,TIMESTAMP '2000-01-02' starttime,TIMESTAMP '2000-01-04' endtime,78.::DOUBLE weight,'admit' weight_type;
CREATE TABLE mimiciv_derived.first_day_weight AS SELECT stay_id,weight weight_admit FROM mimiciv_derived.weight_durations;
CREATE TABLE mimiciv_derived.sirs AS SELECT 1 stay_id,3 sirs;
CREATE TABLE mimiciv_derived.kdigo_creatinine AS
SELECT 1 stay_id,TIMESTAMP '2000-01-02 04:00' charttime,0.875::DOUBLE creat_low_past_48hr,0.875::DOUBLE creat_low_past_7day;
CREATE TABLE mimiciv_derived.kdigo_uo AS
SELECT 1 stay_id,TIMESTAMP '2000-01-02 23:00' charttime,80.::DOUBLE weight,
       .5::DOUBLE uo_rt_6hr,.5::DOUBLE uo_rt_12hr,.5::DOUBLE uo_rt_24hr,
       6.::DOUBLE uo_tm_6hr,12.::DOUBLE uo_tm_12hr,24.::DOUBLE uo_tm_24hr,
       240.::DOUBLE urineoutput_6hr,480.::DOUBLE urineoutput_12hr,960.::DOUBLE urineoutput_24hr;
CREATE TABLE mimiciv_derived.kdigo_stages AS
SELECT 1 stay_id,TIMESTAMP '2000-01-02 04:00' charttime,3 aki_stage,
       2 aki_stage_creat,1 aki_stage_uo,3 aki_stage_crrt,
       .875 creat_low_past_48hr,.875 creat_low_past_7day,.25 uo_rt_6hr;
CREATE TABLE mimiciv_derived.urine_output AS SELECT stay_id,charttime,value urineoutput FROM mimiciv_icu.outputevents;
CREATE TABLE mimiciv_derived.sepsis3 AS SELECT 1 stay_id,TIMESTAMP '2000-01-02 04:00' sofa_time,TRUE sepsis3;
CREATE TABLE mimiciv_derived.suspicion_of_infection AS SELECT 1 stay_id,TIMESTAMP '2000-01-02 03:00' suspected_infection_time,1 suspected_infection;
CREATE TABLE mimiciv_derived.sofa AS
SELECT 1 stay_id,TIMESTAMP '2000-01-02 04:00' endtime,7 sofa_24hours,
       2 respiration,2 respiration_24hours,1 coagulation,1 coagulation_24hours,
       1 liver,1 liver_24hours,1 cardiovascular,1 cardiovascular_24hours,
       2 cns,2 cns_24hours,0 renal,0 renal_24hours;
CREATE TABLE mimiciv_derived.first_day_sofa AS SELECT *, sofa_24hours sofa FROM mimiciv_derived.sofa;
CREATE TABLE mimiciv_derived.antibiotic AS SELECT 1 stay_id,subject_id,hadm_id,starttime,stoptime FROM mimiciv_hosp.prescriptions;
CREATE TABLE mimiciv_derived.nsaid AS SELECT hadm_id,starttime,endtime stoptime FROM mimiciv_icu.inputevents WHERE itemid=229072;
CREATE TABLE mimiciv_derived.neuroblock AS SELECT stay_id,orderid,starttime,endtime,rate drug_rate,amount drug_amount FROM mimiciv_icu.inputevents WHERE itemid IN (221555,222062);
CREATE VIEW replay_vaso AS SELECT stay_id,starttime,endtime,linkorderid,itemid,rate vaso_rate,rate drug_rate,amount vaso_amount,orderid FROM mimiciv_icu.inputevents;
CREATE TABLE mimiciv_derived.dobutamine AS SELECT * FROM replay_vaso WHERE itemid=221653;
CREATE TABLE mimiciv_derived.dopamine AS SELECT * FROM replay_vaso WHERE itemid=221662;
CREATE TABLE mimiciv_derived.epinephrine AS SELECT * FROM replay_vaso WHERE itemid=221289;
CREATE TABLE mimiciv_derived.norepinephrine AS SELECT * FROM replay_vaso WHERE itemid=221906;
CREATE TABLE mimiciv_derived.phenylephrine AS SELECT * FROM replay_vaso WHERE itemid=221749;
CREATE TABLE mimiciv_derived.vasopressin AS SELECT * FROM replay_vaso WHERE itemid=222315;
CREATE TABLE mimiciv_derived.milrinone AS SELECT * FROM replay_vaso WHERE itemid=221986;
CREATE TABLE mimiciv_derived.norepinephrine_equivalent_dose AS SELECT stay_id,starttime,endtime,vaso_rate norepinephrine_equivalent_dose FROM mimiciv_derived.norepinephrine;
CREATE TABLE mimiciv_derived.vasoactive_agent AS
SELECT stay_id,starttime,endtime,vaso_rate norepinephrine,0.::DOUBLE epinephrine,0.::DOUBLE dopamine,
       0.::DOUBLE phenylephrine,0.::DOUBLE vasopressin,0.::DOUBLE dobutamine FROM mimiciv_derived.norepinephrine;
