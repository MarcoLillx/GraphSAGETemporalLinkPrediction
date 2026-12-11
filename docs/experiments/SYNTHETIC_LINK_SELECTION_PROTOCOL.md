# Synthetic link selection — Step 21.3

## Scope
This is a pre-generation design, not an experimental result. Both scenarios use the same frozen T6 GraphSAGE checkpoint, real-data feature normalizer, user assignment, and cumulative synthetic text features. No pseudo-label retraining is included in the primary comparison. The real graph stays unchanged and is present as a disconnected component in scenario A. Scenario B permits directed connections between real and synthetic users. Both retain previously generated edges within their own scenario. At each stage the 3,300 newly introduced users are isolated when scoring. All categories are scored against the same pre-addition adjacency for that scenario; generated edges are added simultaneously after selection. Real features remain fixed at T6. Synthetic features are updated through the current snapshot.

## Reference density and selection
Use the directed simple-graph density of T6, d = 820909 / (27002 * 27001). For each eligible directed category with C candidate pairs select K = round_half_up(d * C) highest raw logits, with ties broken by source index then destination index ascending in a common stable ID mapping. No self-loops, duplicate pairs, or new real-to-real edges are allowed. There is no sigmoid threshold or per-user quota. The same three synthetic-to-synthetic category budgets apply to both scenarios; only B receives the two additional mixed-category budgets. This is a controlled density design, not calibration or an estimate of synthetic ground truth. It deliberately does not attempt to reproduce the empirical imbalance between real arrival categories. Fix these rules before looking at generated networks.

| Snapshot | Previous synthetic → new | New → previous synthetic | New → new | Real → new (B only) | New → real (B only) | Total A | Total B |
|---|---:|---:|---:|---:|---:|---:|---:|
| S1 | 0 | 0 | 12,258 | 100,330 | 100,330 | 12,258 | 212,918 |
| S2 | 12,262 | 12,262 | 12,258 | 100,330 | 100,330 | 36,782 | 237,442 |
| S3 | 24,523 | 24,523 | 12,258 | 100,330 | 100,330 | 61,304 | 261,964 |

## Output and comparison
Export the synthetic-only A graph, the full mixed B graph, and the synthetic-induced subgraph of B. Keep all synthetic vertices, including isolated vertices, in both induced graphs. Both synthetic-only graphs must contain 9,900 users and 110,344 directed edges if all selections succeed. The mixed graph must retain the 820,909 real edges and contain 601,980 additional mixed edges and 110,344 synthetic-only edges. These are prescribed counts, not measured outcomes. Compare the synthetic-only graphs on the same vertex set and budget: degree distribution, isolation, components, reciprocity, clustering, modularity, shortest paths, edge overlap, and example generated connections. Report mixed-edge directions and coverage in B. Mean degree and density of the synthetic-only graphs are identical by construction and are not evidence of model accuracy. Do not report predictive precision, recall, MAP or accuracy because ground-truth synthetic edges are absent.

## Required generation checks (next implementation step)
- Verify all shared input hashes and load the frozen model and normalizer.
- Check stable node IDs, no overlap between real and synthetic IDs, candidate counts, and category membership.
- Test exact category top-K selection against a brute-force fixture, deterministic tie-breaking, no self-loops, and no duplicates.
- In S1 compare the synthetic-only selections between A and B before any mixed links enter the adjacency; they should agree under identical numerical execution. Investigate numerical or implementation discrepancies rather than treating them as a scenario effect.
- Verify each stage's edge counts and unchanged historical real adjacency, and enforce the fixed budgets without automatic redistribution.
- Verify induced graph extraction preserves every synthetic vertex, and record checkpoint, feature and policy fingerprints in output manifests.

The next implementation step must perform these checks; this plan alone generates no graph. No synthetic results have been observed or used to select these budgets. The original task allows possible further learning on generated edges; such pseudo-label retraining is not part of this frozen-model comparison and would require a separately defined experiment.
