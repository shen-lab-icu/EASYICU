# NSAID selector audit

S3025 applies to the EasyICU `nsaid@v2` registration, which specifies “non-aspirin COX inhibitors.” The pinned mimic-code prescription SQL includes aspirin in its CASE list. The EasyICU registration governs this correction. [Registration](src/easyicu/data/concept-dict.json#L41826) · [mimic-code nsaid.sql drug list, lines 6–46](https://github.com/MIT-LCP/mimic-code/blob/c7e07560dc847e32cbb0b2890213e8e7cbd8bc7e/mimic-iv/concepts_duckdb/medication/nsaid.sql#L6-L46)

| Database | Aspirin in base NSAID selector | Action |
| --- | :---: | --- |
| MIMIC-IV | Y | Removed only the `aspirin` alternative from the eMAR medication regex. |
| eICU | N | No registered NSAID selector. |
| HiRID | N | Verified the selected `pharmaid` codes against the medication labels. |
| AUMCdb | N | Verified the selected `itemid` codes against the medication labels. |
| SICdb | N | Verified the selected `DrugID` codes against the medication reference labels. |
| MIMIC-III, including CareVue and MetaVision | N | No registered NSAID selector. |
| Northwestern ICU | N | No registered NSAID selector. |
| Zhejiang eICU | N | No registered NSAID selector. |
| Jinhua | N | No registered NSAID selector. |
| Zigong | N | No registered NSAID selector. |
| eICU Demo | N | No registered NSAID selector. |
| MIMIC-III Demo | N | No registered NSAID selector. |

The item-code audit resolved every selected code and checked aspirin names, aspirin formulations, and overlap with the separately registered aspirin selectors. The MIMIC-IV ICU item also resolved to a non-aspirin medication. There was one selector edit across one database. [Effective source maps](src/easyicu/data/concept-dict.json#L41830) · [eMAR selector](src/easyicu/data/concept-dict.json#L41853)
