# X46 synthetic vectors

The inputs and width threshold come from the supervisor's synthetic vectors.
`constraints.relations` records one aggregate equation per array. The first
count equals the sum of the rest. A two-element relation binds a repeated
count across partitions. `constraints.targets` identifies small targets and
records the [0, 9] producer literal or the positive exclusion bound when used.
The tests derive published bounds from the report itself.

`RAW10_partition_edge` substitutes a producer literal into `COMP_dup_level`.
The `f195` fixture also limits secondary suppression to the binding tables.
