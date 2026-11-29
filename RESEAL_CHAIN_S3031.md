# S3031 definition reseal chain

The S732 train at `4ddf66c66` supplies the trusted definition-digest baseline. The bound review at `19571eaf6` contributes the eight S3020/S3029 metadata digest changes. S3017 ② contributes the eICU same-start vaso fix ported at `f8b1e2c60`. See the [vaso and infusion output review](DEF_DIFF_LDVASOMERGE2.md).

| Definition | Train LOCK | Resealed LOCK | Ruling |
| --- | --- | --- | --- |
| `vaso_ind@v2` | `780a8f18ffb2` | `98665f44630e` | S3017 ② |
| `driving_pres@v1` | `8ceb3c9406d8` | `1b9f29bebbed` | S3020 |
| `driving_pres_controlled@v2` | `7ee70813506b` | `91feaf5a60f0` | S3020 |
| `fluid_balance_cumulative@v2` | `daa47093da55` | `2eb0f07f94b6` | S3029 |
| `uo_12h@v1` | `7c8d0bd8e5b8` | `d4f7370b7acc` | S3020 |
| `uo_24h@v1` | `2c23f770c309` | `11d57aec4999` | S3020 |
| `uo_6h@v1` | `a23d28c53cc7` | `ab203e2064d1` | S3020 |
| `urine24@v1` | `0c32bd34bdf9` | `f267975901f2` | S3020 |
| `urine24_est@v1` | `5c45bf1e6d8f` | `af5a17c878f9` | S3020 |

S3031 authorizes these nine transitions across two groups, the vaso implementation fix and the eight metadata corrections. The repository's `--digests-only` reseal changed only `vaso_ind` relative to the integration base. The live renderer agrees with the LOCK. No definition keys were added or removed, no definition IDs changed, and there were zero unexpected digest changes.

S3025's aspirin selector correction landed earlier in `4f24ed719` and changed `nsaid@v2` from `567c6763987f` to `553e34d11487`. That corrected digest is present at the train tip, the integration base, and this resealed revision.
