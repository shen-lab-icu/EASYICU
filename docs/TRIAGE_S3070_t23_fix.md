# S3070 shard 2/3 claim-evidence correction

These dispositions supersede only the eight cited rows in the shard 2 and shard 3
triage reports. GAP means the cited evidence does not establish the full claim;
it does not assert that every part of the implementation is absent. The existing
nearby tests remain useful for their narrower assertions.

| Row | Revised disposition | Evidence gap and proposed ledger work |
|---|---|---|
| S3052-068 | GAP | The staged skill test checks selected words, not enforcement of the 5.5 pt minimum, log-spaced ratio ticks, non-overlap and paired SVG/PNG output. Verify enforcement end to end with boundary and missing-format controls. |
| LEG-144 | GAP | The receipt test compares a digest and size with the captured request, without proving that the real system prompt was sent. Compare the actual translated outgoing system content against the intended prompt, including a missing/empty control. |
| S3052-191 | GAP | Run receipts do not establish content-addressed capsule parent-transition and representation-upgrade proof verification. Specify and test rejection of invalid parents and upgrade proofs. |
| S3052-193 | GAP | Cohort reporting and signatures do not establish cryptographic per-step input-frame consumption sealing. Specify and test binding and rejection after frame tampering. |
| S3052-223 | GAP | Mounting a confirmation extension does not establish finding-specific authorization cards. Verify cards and allowed choices for capability gaps, covariate operationalization, roster, survival and trajectory findings. |
| LEG-053 | GAP | Process-tree cancellation does not establish persisted heartbeat supervision, stalled-task liveness or timeout visibility. Specify and test those behaviors. |
| LEG-163 | GAP | Freezing a supplied spec does not demonstrate that a registered idea's identity and content survive the idea-to-protocol handoff. Verify the handoff and reject mismatched identities. |
| LEG-052 | GAP | A native prediction receipt does not establish external-validation artifact evidence binding. Verify the binding and reject missing and tampered evidence. |

Ledger comparison: X44 addresses broader result lineage, X48 addresses plan-lock
integrity, X157 addresses idea-discovery route disposition and X240 addresses
prediction-validation methods. None explicitly covers the respective missing
capsule/input seals, idea-to-frozen-protocol identity, or external-validation
artifact binding; these are related, not exact duplicates. X214/X216 concern
confirmation summaries, not finding-specific authorization choices. X178
concerns wall-clock cap policy, not persisted heartbeats and stalled-run
visibility. The eight claims therefore require the proposed follow-ups, grouped
in the unit's private final report for allocation by lane B.
