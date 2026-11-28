CREATE SCHEMA mimiciv_icu;
CREATE SCHEMA mimiciv_hosp;
CREATE SCHEMA mimiciv_derived;

CREATE TABLE mimiciv_icu.icustays AS
SELECT stay_id::INT stay_id, subject_id::INT subject_id, subject_id::INT hadm_id,
       intime::TIMESTAMP intime, outtime::TIMESTAMP outtime
FROM (VALUES (1,1,'2000-01-02','2000-01-04'), (2,2,'2000-01-02','2000-01-02 06:00'),
             (3,2,'2000-01-02 08:00','2000-01-03'), (4,4,'2000-01-02','2000-01-03'))
     t(stay_id,subject_id,intime,outtime);
CREATE TABLE mimiciv_hosp.admissions AS
SELECT subject_id, hadm_id, min(intime) admittime, max(outtime) dischtime
FROM mimiciv_icu.icustays GROUP BY subject_id, hadm_id;
CREATE TABLE mimiciv_hosp.patients AS
SELECT * FROM (VALUES (1,68,2000,'F'), (2,91,2000,'M'), (4,47,1999,'F'))
t(subject_id,anchor_age,anchor_year,gender);
CREATE TABLE mimiciv_hosp.diagnoses_icd AS
SELECT * FROM (VALUES (1,1,'I219',10), (1,1,'N185',10), (1,1,'E119',10), (2,2,'I10',10))
t(subject_id,hadm_id,icd_code,icd_version);

-- Each lab has a separate specimen per clock. Endpoints and out-of-window
-- observations differ from the two in-window draws.
CREATE TABLE replay_lab_items AS
SELECT * FROM (VALUES
 ('bili_dir',50883,1.,'mg/dL'), ('ggt',50927,35.,'IU/L'), ('ldh',50954,200.,'IU/L'),
 ('amylase',50867,45.,'IU/L'), ('ntprobnp',50963,500.,'pg/mL'), ('tnt',51003,.05,'ng/mL'),
 ('rbc',51279,4.,'m/uL'), ('mch',51248,28.,'pg'), ('mchc',51249,33.,'g/dL'),
 ('mcv',51250,85.,'fL'), ('rdw',51277,13.,'%'), ('lymph',51244,20.,'%'),
 ('neut',51256,60.,'%'), ('eos',51200,2.,'%'), ('basos',51146,1.,'%'), ('monos',51254,5.,'%'),
 ('lymph_abs',51133,2.,'K/uL'), ('neut_abs',52075,5.,'K/uL'), ('d_dimer',50915,500.,'ng/mL'),
 ('fgn',51214,250.,'mg/dL'), ('crea',50912,1.,'mg/dL'), ('lact',50813,2.,'mmol/L'),
 ('bili',50885,2.,'mg/dL'), ('plt',51265,100.,'K/uL'), ('wbc',51301,10.,'K/uL'),
 ('glu',50931,110.,'mg/dL'), ('na',50983,140.,'mEq/L'), ('k',50971,4.,'mEq/L'),
 ('bun',51006,18.,'mg/dL'), ('hgb',51222,11.,'g/dL'), ('hct',51221,34.,'%'),
 ('inr_pt',51237,1.2,''), ('pt',51274,13.,'sec'), ('ptt',51275,34.,'sec'),
 ('cl',50902,101.,'mEq/L'), ('bicar',50882,23.,'mEq/L'), ('ca',50893,8.8,'mg/dL'),
 ('alb',50862,3.5,'g/dL'), ('ck',50910,90.,'IU/L'), ('ckmb',50911,4.,'ng/mL'),
 ('alt',50861,25.,'IU/L'), ('ast',50878,26.,'IU/L'), ('alp',50863,34.,'IU/L'),
 ('ph',50820,7.3,'units'), ('po2',50821,74.,'mm Hg'), ('pco2',50818,30.,'mm Hg'),
 ('fio2_lab',50816,50.,'%'), ('crp',50889,16.,'mg/L'), ('bnd',51144,7.,'%')
) t(key,itemid,baseline,unit);
CREATE TABLE mimiciv_hosp.labevents AS
SELECT 1::INT subject_id, 1::INT hadm_id, (100+h)::INT specimen_id, itemid,
       TIMESTAMP '2000-01-02' + h * INTERVAL '1 hour' AS charttime,
       (CASE
          WHEN itemid=50820 THEN baseline + (factor-1)
          WHEN itemid=50912 AND h=4 THEN 2.1
          WHEN itemid=51265 AND h<=0 THEN 180
          WHEN itemid=50885 AND h<=0 THEN 0.8
          WHEN itemid=50821 AND h<=0 THEN 160
          ELSE baseline * factor
        END)::DOUBLE AS valuenum, NULL::VARCHAR AS value, unit AS valueuom
FROM replay_lab_items CROSS JOIN (VALUES (-7,1.25),(-6,.875),(-2,1.125),(0,1.),(4,1.0625),(24,1.1875),(25,1.25)) t(h,factor);
INSERT INTO mimiciv_hosp.labevents VALUES
 (1,1,1,50868,'2000-01-03 00:01',7,NULL,'mEq/L'),
 (1,1,2,50868,'2000-01-03 00:02',8,NULL,'mEq/L'),
 (2,2,3,50868,'2000-01-02 05:00',20,NULL,'mEq/L'),
 (2,2,3,50868,'2000-01-02 09:00',8,NULL,'mEq/L'),
 (4,4,4,50868,'2000-01-02 03:00',0,NULL,'mEq/L');
INSERT INTO mimiciv_hosp.labevents
SELECT 1,1,100+h,52033,TIMESTAMP '2000-01-02' + h*INTERVAL '1 hour',NULL,'ART.',NULL
FROM (VALUES (-7),(-6),(-2),(0),(4),(24),(25)) t(h);

CREATE TABLE replay_chart_items AS
SELECT * FROM (VALUES
 ('hr',220045,100.,'bpm'), ('map',220052,62.,'mmHg'), ('sbp',220050,120.,'mmHg'),
 ('resp',220210,24.,'insp/min'), ('temp',223762,37.,'C'), ('spo2',220277,88.,'%'),
 ('dbp',220051,64.,'mmHg'), ('peep',220339,8.,'cmH2O'), ('tidal_vol',224685,480.,'mL'),
 ('fio2_chart',223835,50.,'%'), ('icp',220765,16.,'mmHg'), ('o2_flow',223834,6.,'L/min')
) t(key,itemid,baseline,unit);
CREATE TABLE mimiciv_icu.chartevents AS
SELECT 1::INT stay_id, 1::INT subject_id, 1::INT hadm_id, itemid,
       TIMESTAMP '2000-01-02' + h * INTERVAL '1 hour' AS charttime,
       (CASE
         WHEN itemid=223762 THEN 37 + 12*(factor-1)
         WHEN itemid=220052 AND h<=0 THEN 82
         ELSE baseline * factor
       END)::DOUBLE AS valuenum,
       CAST(valuenum AS VARCHAR) AS value, unit AS valueuom
FROM replay_chart_items CROSS JOIN (VALUES (-7,1.25),(-6,.875),(-2,1.125),(0,1.),(4,1.0625),(24,1.1875),(25,1.25)) t(h,factor)
WHERE itemid <> 220277 OR factor < 1.125;
INSERT INTO mimiciv_icu.chartevents
SELECT stay_id, s.subject_id, s.hadm_id, itemid, s.intime+h*INTERVAL '1 hour', num, txt, unit
FROM (VALUES
 (1,220739,0,4.,'4',NULL),(1,220739,4,2.,'2',NULL),(1,220739,24,1.,'1',NULL),
 (1,223901,0,6.,'6',NULL),(1,223901,4,4.,'4',NULL),(1,223901,24,2.,'2',NULL),
 (1,223900,0,5.,'5',NULL),(1,223900,4,4.,'4',NULL),(1,223900,24,1.,'1',NULL),
 (1,226707,1,68.,'68','inches'),(1,226512,2,80.,'80','kg'),(1,224639,3,110.,'110','kg'),
 (2,226512,0,70.,'70','kg'),(2,223834,0,0.,'0','L/min'),
 (1,227290,2,NULL,'CVVHDF',NULL),(1,224144,2,100.,'100','mL/min'),
 (2,224144,-6,100.,'100','mL/min'),(3,224144,24,100.,'100','mL/min')
) t(stay_id,itemid,h,num,txt,unit) JOIN mimiciv_icu.icustays s USING(stay_id);

CREATE TABLE mimiciv_icu.inputevents AS
SELECT 1::INT stay_id,1::INT subject_id,1::INT hadm_id,itemid,
       TIMESTAMP '2000-01-02' + h*INTERVAL '1 hour' AS starttime,
       starttime + INTERVAL '2 hours' AS endtime, starttime AS storetime,
       (row_number() over ())::INT orderid, orderid AS linkorderid,
       10.::DOUBLE amount, 'mg' amountuom, (rate * factor)::DOUBLE rate, unit AS rateuom,
       80.::DOUBLE patientweight, 'FinishedRunning' statusdescription,
       amount AS originalamount, rate AS originalrate, 'Continuous Med' ordercategorydescription
FROM (VALUES (221653,5.,'mcg/kg/min'),(221662,7.,'mcg/kg/min'),(221289,.12,'mcg/kg/min'),
             (221906,.15,'mcg/kg/min'),(221749,.5,'mcg/kg/min'),(222315,.04,'units/min'),
             (221986,.4,'mcg/kg/min'),(221555,2.,'mcg/kg/min'),(222062,2.,'mcg/kg/min'),
             (229072,1.,'mg/hr'))
     t(itemid,rate,unit) CROSS JOIN (VALUES (-4,1.5),(2,1.),(7,1.125),(24,2.)) e(h,factor) WHERE h>=0;
INSERT INTO mimiciv_icu.inputevents
SELECT 2,2,2,itemid,starttime-INTERVAL '6 hours',endtime-INTERVAL '6 hours',
       storetime-INTERVAL '6 hours',orderid+1000,linkorderid+1000,amount,amountuom,
       rate*1.5,rateuom,70,statusdescription,originalamount,originalrate,ordercategorydescription
FROM mimiciv_icu.inputevents WHERE itemid IN (221653,221662,221289) AND starttime=TIMESTAMP '2000-01-02 02:00';
CREATE TABLE mimiciv_icu.d_items AS
SELECT DISTINCT itemid, CASE WHEN itemid=221986 THEN 'Milrinone' ELSE 'synthetic infusion' END AS label FROM mimiciv_icu.inputevents;
CREATE TABLE mimiciv_icu.procedureevents AS
SELECT sid::INT stay_id,sid::INT subject_id,sid::INT hadm_id,itemid,
       TIMESTAMP '2000-01-02' + h*INTERVAL '1 hour' AS starttime,
       starttime + duration*INTERVAL '1 hour' AS endtime, starttime AS storetime,
       duration::DOUBLE AS value,'hour' valueuom,'FinishedRunning' statusdescription,
       row_number() over ()::INT orderid, orderid AS linkorderid
FROM (VALUES (1,225792,2,8),(1,225468,8,1),(1,225802,3,2),
             (2,225792,2,8),(2,225468,8,1)) t(sid,itemid,h,duration);
CREATE TABLE mimiciv_icu.outputevents AS
SELECT 1::INT stay_id,1::INT subject_id,1::INT hadm_id,226559::INT itemid,
       TIMESTAMP '2000-01-02' + h * INTERVAL '1 hour' charttime, charttime storetime,
       20.::DOUBLE AS value, 'mL' valueuom FROM range(30) AS t(h);
CREATE TABLE mimiciv_hosp.prescriptions AS
SELECT 1::INT subject_id,1::INT hadm_id,TIMESTAMP '2000-01-02 03:00' starttime,
       starttime + INTERVAL '12 hours' stoptime,'Vancomycin' drug,
       'IV' route,'1000' dose_val_rx,'mg' dose_unit_rx,1::INT pharmacy_id;
CREATE TABLE mimiciv_hosp.emar AS
SELECT 1 subject_id,1 hadm_id,'event-one' emar_id,1 emar_seq,1 pharmacy_id,
       'ibuprofen' medication,'Administered' event_txt,TIMESTAMP '2000-01-02 01:00' charttime;
CREATE TABLE mimiciv_hosp.emar_detail AS
SELECT subject_id,emar_id,emar_seq,1 parent_field_ordinal,'1' dose_given,
       'N' complete_dose_not_given,'PO' route FROM mimiciv_hosp.emar;
CREATE TABLE mimiciv_hosp.microbiologyevents AS
SELECT 1::INT subject_id,1::INT hadm_id,1::INT microevent_id,1::INT micro_specimen_id,
       TIMESTAMP '2000-01-02 03:00' charttime, charttime::DATE chartdate,
       70012::INT spec_itemid,'BLOOD CULTURE' spec_type_desc, NULL::VARCHAR org_name;
