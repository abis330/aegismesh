# AegisMesh — System Definition

_**This file is the living source of truth for AegisMesh.** Both the interactive isometric atlas and `SYSTEM.md` are generated from it._

_Question status: **5 open · 1 resolved**._

## One paragraph

AegisMesh is a self-supervised anomaly detection and deterministic triage pipeline for an N-UAV autonomous ISR mesh. It simulates contested telemetry and mesh topology, scores per-step uncertainty with a causal patch Transformer (`PatchUQNet`) calibrated via conformal prediction, assesses graph blast radius (`TopologyRiskScorer`), and routes incidents through read-only diagnostic and SOP retrieval sub-agents into a rule-verified policy arbiter (`DeterministicTriageOrchestrator`) with SHA-256 audit traces.

## Decisions locked

| Axis | Decision | ADR |
|---|---|---|
| Anomaly model | Causal patch Transformer (PatchUQNet) with MC-Dropout + Gaussian NLL instead of point-only MSE, separating epistemic vs. aleatoric uncertainty. | detector.py |
| Thresholding | Finite-sample conformal calibration on a strict 80/20 temporal split (alpha=0.01) rather than a fixed z-score cutoff. | detector.py |
| Safety gating | Read-only diagnostic & RAG sub-agents feed a deterministic rule-verified policy arbiter (zero unconstrained LLM actuation). | triage_agent.py |
| Persistence | Purely in-memory execution for v0; no database, vector store, or checkpoint files. | run_benchmark.py |

## Cost model

## Reading order (the atlas chapters)

1. **Mission & Telemetry** — Everything starts with a simulated 8-UAV mission and 6-channel telemetry. _(adds S)_
2. **Uncertainty & Conformal Scoring** — PatchUQNet learns normal telemetry and flags anomalies with calibrated uncertainty. _(adds D)_
3. **Mesh Blast Radius** — Before isolating a troubled drone, we check if it bridges the swarm to the ground. _(adds G)_
4. **Read-Only Sub-Agents** — Two read-only sub-agents classify the fault and retrieve the matching SOP. _(adds I, R)_
5. **Deterministic Policy Arbiter** — A rule-verified arbiter gates autonomous actions and signs an audit trace. _(adds O)_
6. **Benchmark & Planned Persistence** — The benchmark runner evaluates the full pipeline; persistence is planned for v1. _(adds B, P)_
7. **The whole system** — Everything at once, for free exploration.

## Structures

### Simulation & Telemetry

#### S · Swarm Simulator

**In one line.** Generates nominal and contested 6-channel UAV telemetry, 2D positions, and ground-truth incidents.

**What it does.** Simulates an 8-drone mission: a home-base drone near the ground station, a bridge relay drone, and 6 forward reconnaissance drones, then injects GPS spoofing, RF jamming, and camera OOD faults.

**How it's built.** `SwarmTelemetrySimulator.generate_mission()` in `sim.py` outputs `MissionDataset` with `train_telemetry`, `test_telemetry`, `test_positions`, `test_labels`, and 3 `IncidentGroundTruth` windows.

**Steps in execution.**

1. **Nominal flight** — Generate smooth AR(1)-style 6-channel telemetry and orbital 2D positions.
2. **Inject faults** — Apply GNSS spoofing (INC-001), RF jamming (INC-002), and visual OOD (INC-003).
3. **Emit dataset** — Return MissionDataset with binary ground-truth labels.

**Questions.**

- ~~**Q-S1** Should fault injection support overlapping multi-UAV incidents?~~ ✓ Currently 3 sequential single-UAV incidents; multi-UAV simultaneous faults are a natural next benchmark.

### Detection & Topology

#### D · Anomaly Detector

**In one line.** Trains PatchUQNet self-supervised, calibrates conformal thresholds, and scores streaming windows with MC-Dropout and KS drift.

**What it does.** Learns what normal drone behavior looks like, then flags unusual sensor readings along with how confident it is and whether the data distribution has drifted.

**How it's built.** `SwarmAnomalyDetector` wraps `PatchUQNet` in `detector.py`. Uses 80/20 temporal split, Gaussian NLL loss, 8-sample MC-Dropout, conformal quantile `threshold_`, and `ks_2samp` per channel.

**Steps in execution.**

1. **Fit & split** — 80% self-supervised training, 20% held-out conformal calibration.
2. **MC-Dropout** — Run 8 stochastic forward passes to separate epistemic and aleatoric variance.
3. **KS drift** — Run two-sample KS test against baseline_ref_ for each of the 6 features.
4. **Emit score** — Return TelemetryInference with nll_score, is_anomaly, and channel_z2.

**Questions.**

- **Q-D1** Should trained PatchUQNet weights and calibration stats be persisted to disk (e.g. torch.save) instead of retraining every run?
- **Q-D2** Is 8 MC-Dropout samples fast enough for real-time 1 Hz edge inference on-board a UAV?

#### G · Topology Scorer

**In one line.** Builds the live UAV communication graph and measures the blast radius of isolating an anomalous drone.

**What it does.** Checks whether a troubled drone is a critical bridge keeping the rest of the swarm connected to the ground station, and finds nearby healthy backup relays.

**How it's built.** `TopologyRiskScorer` in `detector.py` builds a `networkx.Graph` using `comm_radius_m=115.0` and `min_snr_db=10.0`, computing articulation points, betweenness centrality, and GCS reachability loss.

**Steps in execution.**

1. **Build graph** — Add UAV nodes and edges where distance <= 115 m and SNR >= 10 dB.
2. **Blast radius** — Remove target UAV and measure lost GCS-connected nodes.
3. **Backup relays** — Rank healthy neighbors by distance and return TopologyRiskReport.

### Triage & Policy

#### I · Sensor Sub-Agent

**In one line.** Read-only diagnostic agent that classifies the dominant fault channel and checks epistemic uncertainty.

**What it does.** Looks at which sensor spiked the most and whether the AI is confused, then labels the problem (e.g., GPS spoofing, RF jamming, or unknown).

**How it's built.** `SensorIntegritySubAgent.diagnose()` in `triage_agent.py` ranks `channel_z2`, flags `high_epistemic_uncertainty` above `4 * epistemic_cal_p99_`, and classifies into 4 fault classes.

**Steps in execution.**

1. **Rank channels** — Sort channel_z2 descending to find dominant_channel.
2. **Classify fault** — Map to GNSS_SPOOFING, RF_JAMMING, VISUAL_OOD_DEGRADATION, or COMPOSITE_UNKNOWN.
3. **Check drift** — Collect channels with KS p-value < 0.01.

#### R · Doctrine RAG

**In one line.** Read-only hybrid BM25 + hashed 3-gram dense retriever over the tactical SOP corpus.

**What it does.** Searches the drone playbook (SOPs) using both exact keywords and fuzzy character patterns to find the best matching emergency procedure.

**How it's built.** `DoctrineRAGSubAgent` in `triage_agent.py` indexes `TACTICAL_SOP_CORPUS` (4 SOPs) in memory using BM25 (0.65 weight) + 128-dim MD5 3-gram embeddings (0.35 weight).

**Steps in execution.**

1. **Tokenize** — Extract lowercase alphanumeric tokens for BM25 scoring.
2. **Embed** — Hash character 3-grams into a 128-dim L2-normalized vector.
3. **Retrieve** — Return top-scoring TacticalSOP and hybrid score.

**Questions.**

- **Q-R1** When the SOP corpus grows beyond 4 entries, should DoctrineRAGSubAgent move from in-memory NumPy to a persistent vector store?

#### O · Policy Arbiter

**In one line.** Deterministic safety-critical orchestrator that gates autonomous actions and emits SHA-256 audit traces.

**What it does.** Combines the sensor diagnosis, playbook recommendation, and mesh risk to decide whether the drone can act on its own or must ask a human operator.

**How it's built.** `DeterministicTriageOrchestrator.triage()` in `triage_agent.py` enforces hard safety rules (e.g. abstain on `COMPOSITE_UNKNOWN` or critical epistemic uncertainty; dispatch backup relay before freq-hop on articulation-point jamming) and signs `TriageDecision` with `audit_sha256`.

**Steps in execution.**

1. **Diagnose** — Call SensorIntegritySubAgent.diagnose(inf).
2. **Retrieve SOP** — Query DoctrineRAGSubAgent with fault class and topology flags.
3. **Gate action** — Apply deterministic safety rules and set requires_hitl.
4. **Sign audit** — Compute SHA-256 over canonical JSON evidence payload.

**Questions.**

- **Q-O1** Where should signed TriageDecision audit traces be persisted (e.g. append-only SQLite or JSONL) for post-mission compliance?

### Benchmark & Audit

#### B · Benchmark Runner

**In one line.** Runs end-to-end training, streaming triage, baseline comparison, and paired bootstrap evaluation.

**What it does.** Executes the whole mission from start to finish, compares the AI against a simple z-score baseline, and prints the final scorecard and audit traces.

**How it's built.** `main()` in `run_benchmark.py` computes AUROC, point F1, incident recall, mean MTTD (sec), false-positive ticks, and 1000-sample paired bootstrap 95% CI, printing JSON to stdout.

**Steps in execution.**

1. **Simulate & fit** — Generate mission and fit SwarmAnomalyDetector.
2. **Stream loop** — Step t=12..239: build mesh graph, predict_step, triage first hit per incident.
3. **Evaluate** — Compare PatchUQNet vs rolling_zscore_baseline and print JSON report.

### Planned Extensions (designed for, not built)

#### P · Audit & Model Store _(not switched on)_

**In one line.** Planned: durable storage for PatchUQNet checkpoints, SOP embeddings, and signed TriageDecision audit logs.

**What it does.** Not built yet: a database or file store so trained models and emergency decision logs survive after the script finishes.

**How it's built.** Currently all state is in-memory. Future: SQLite/Postgres for `TriageDecision` audit logs and `torch.save` for model weights.

**Steps in execution.**

1. **Save model** — Persist PatchUQNet weights and conformal threshold_.
2. **Log audit** — Append TriageDecision JSON + audit_sha256 to immutable store.

**Questions.**

- **Q-P1** Select storage backend (SQLite vs. Postgres + object store) when moving from benchmark to deployment.

## Flows (representative packets)

Payload shapes are what the design implies, not measured traffic.

### End-to-end mission & triage

| # | From → To | Packet | Representative payload |
|---|---|---|---|
| 1 | S → D | train_telemetry | `{"shape":"(8, 320, 6)"}` |
| 2 | S → D | test_window | `{"uav_id":1,"t":115,"hist_len":12}` |
| 3 | S → G | positions + snr | `{"uavs":8,"comm_radius_m":115}` |
| 4 | D → O | TelemetryInference | `{"nll_score":6.42,"is_anomaly":true}` |
| 5 | G → O | TopologyRiskReport | `{"is_articulation_point":true,"risk_tier":"CRITICAL"}` |
| 6 | O → I | diagnose(inf) | `{"dominant_channel":"rf_snr_db"}` |
| 7 | I → O | RF_JAMMING | `{"high_epistemic":false}` |
| 8 | O → R | retrieve(query) | `{"query":"RF_JAMMING rf_snr_db articulation relay risk"}` |
| 9 | R → O | SOP-COMMS-02 | `{"score":0.91}` |
| 10 | O → B | TriageDecision | `{"action":"DISPATCH_BACKUP_RELAY","requires_hitl":true}` |

## Questions — index

Reference by ID. ✓ resolved (with date) · otherwise open.

- ~~**Q-S1**~~ (S) ✓ Currently 3 sequential single-UAV incidents; multi-UAV simultaneous faults are a natural next benchmark.
- **Q-D1** (D) Should trained PatchUQNet weights and calibration stats be persisted to disk (e.g. torch.save) instead of retraining every run?
- **Q-D2** (D) Is 8 MC-Dropout samples fast enough for real-time 1 Hz edge inference on-board a UAV?
- **Q-R1** (R) When the SOP corpus grows beyond 4 entries, should DoctrineRAGSubAgent move from in-memory NumPy to a persistent vector store?
- **Q-O1** (O) Where should signed TriageDecision audit traces be persisted (e.g. append-only SQLite or JSONL) for post-mission compliance?
- **Q-P1** (P) Select storage backend (SQLite vs. Postgres + object store) when moving from benchmark to deployment.

## What the platform gives vs what we own

**Platform gives:** PyTorch, NumPy, SciPy (KS-2samp, rankdata), NetworkX graph algorithms, and Python stdlib (dataclasses, hashlib, json).

**We own:** Synthetic swarm & fault simulator, PatchUQNet + conformal calibration, live mesh blast-radius scoring, hybrid BM25+dense SOP retrieval, deterministic safety gating, and benchmark evaluation.

## Planned filesystem

```
aegismesh/
  sim.py            # SwarmTelemetrySimulator, MissionDataset, IncidentGroundTruth
  detector.py       # PatchUQNet, SwarmAnomalyDetector, TopologyRiskScorer
  triage_agent.py   # SensorIntegritySubAgent, DoctrineRAGSubAgent, DeterministicTriageOrchestrator
  run_benchmark.py  # End-to-end training, streaming triage, AUROC/F1/MTTD/bootstrap eval
  requirements.txt  # numpy, scipy, torch, networkx
```

## How this file is maintained

Generated from `docs/aegismesh/atlas/data.mjs` by `bun docs/aegismesh/atlas/build.mjs`, which also builds the interactive atlas (`atlas.html`). Edit the data file, rebuild, republish — never edit this file by hand.
