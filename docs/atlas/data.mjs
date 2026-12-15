// Single source of truth for the AegisMesh System Atlas.
// Build: node docs/aegismesh/atlas/build.mjs (or bun docs/aegismesh/atlas/build.mjs)

export const META = {
  title: 'AegisMesh',
  artifactUrl: '',
  sourcePath: 'docs/aegismesh/atlas/data.mjs',
  buildCmd: 'bun docs/aegismesh/atlas/build.mjs',
  stats: [
    { k: 'System', v: 'AegisMesh · v0' },
    { k: 'Core files', v: '4 Python modules' },
    { k: 'Telemetry', v: '6 channels @ 1 Hz' },
  ],
  intro: `_**This file is the living source of truth for AegisMesh.** Both the interactive isometric atlas and \`SYSTEM.md\` are generated from it._`,
  onePara: `AegisMesh is a self-supervised anomaly detection and deterministic triage pipeline for an N-UAV autonomous ISR mesh. It simulates contested telemetry and mesh topology, scores per-step uncertainty with a causal patch Transformer (\`PatchUQNet\`) calibrated via conformal prediction, assesses graph blast radius (\`TopologyRiskScorer\`), and routes incidents through read-only diagnostic and SOP retrieval sub-agents into a rule-verified policy arbiter (\`DeterministicTriageOrchestrator\`) with SHA-256 audit traces.`,
  costModel: [],
  deepDive: '',
  platformGives: 'PyTorch, NumPy, SciPy (KS-2samp, rankdata), NetworkX graph algorithms, and Python stdlib (dataclasses, hashlib, json).',
  weOwn: 'Synthetic swarm & fault simulator, PatchUQNet + conformal calibration, live mesh blast-radius scoring, hybrid BM25+dense SOP retrieval, deterministic safety gating, and benchmark evaluation.',
  filesystem: `dsa_practice/
  sim.py            # SwarmTelemetrySimulator, MissionDataset, IncidentGroundTruth
  detector.py       # PatchUQNet, SwarmAnomalyDetector, TopologyRiskScorer
  triage_agent.py   # SensorIntegritySubAgent, DoctrineRAGSubAgent, DeterministicTriageOrchestrator
  run_benchmark.py  # End-to-end training, streaming triage, AUROC/F1/MTTD/bootstrap eval
  requirements.txt  # numpy, scipy, torch, networkx`,
};

export const DECISIONS = [
  {
    axis: 'Anomaly model',
    decision: 'Causal patch Transformer (PatchUQNet) with MC-Dropout + Gaussian NLL instead of point-only MSE, separating epistemic vs. aleatoric uncertainty.',
    adr: 'detector.py',
  },
  {
    axis: 'Thresholding',
    decision: 'Finite-sample conformal calibration on a strict 80/20 temporal split (alpha=0.01) rather than a fixed z-score cutoff.',
    adr: 'detector.py',
  },
  {
    axis: 'Safety gating',
    decision: 'Read-only diagnostic & RAG sub-agents feed a deterministic rule-verified policy arbiter (zero unconstrained LLM actuation).',
    adr: 'triage_agent.py',
  },
  {
    axis: 'Persistence',
    decision: 'Purely in-memory execution for v0; no database, vector store, or checkpoint files.',
    adr: 'run_benchmark.py',
  },
];

export const GROUPS = [
  { id: 'sim', title: 'Simulation & Telemetry' },
  { id: 'det', title: 'Detection & Topology' },
  { id: 'tri', title: 'Triage & Policy' },
  { id: 'evl', title: 'Benchmark & Audit' },
  { id: 'off', title: 'Planned Extensions' },
];

export const NODES = [
  {
    id: 'S',
    code: 'S',
    name: 'Swarm Simulator',
    short: 'SIMULATOR',
    group: 'sim',
    gx: 1.5,
    gy: 6.5,
    w: 2,
    d: 2,
    h: 44,
    kind: 'slab',
    one: 'Generates nominal and contested 6-channel UAV telemetry, 2D positions, and ground-truth incidents.',
    what: 'Simulates an 8-drone mission: a home-base drone near the ground station, a bridge relay drone, and 6 forward reconnaissance drones, then injects GPS spoofing, RF jamming, and camera OOD faults.',
    how: '<code>SwarmTelemetrySimulator.generate_mission()</code> in <code>sim.py</code> outputs <code>MissionDataset</code> with <code>train_telemetry</code>, <code>test_telemetry</code>, <code>test_positions</code>, <code>test_labels</code>, and 3 <code>IncidentGroundTruth</code> windows.',
    steps: [
      ['Nominal flight', 'Generate smooth AR(1)-style 6-channel telemetry and orbital 2D positions.'],
      ['Inject faults', 'Apply GNSS spoofing (INC-001), RF jamming (INC-002), and visual OOD (INC-003).'],
      ['Emit dataset', 'Return MissionDataset with binary ground-truth labels.'],
    ],
    cond: [
      { q: 'Should fault injection support overlapping multi-UAV incidents?', r: 'Currently 3 sequential single-UAV incidents; multi-UAV simultaneous faults are a natural next benchmark.' },
    ],
  },
  {
    id: 'D',
    code: 'D',
    name: 'Anomaly Detector',
    short: 'PATCH UQ NET',
    group: 'det',
    gx: 5.5,
    gy: 3.5,
    w: 3,
    d: 3,
    h: 64,
    kind: 'tall',
    one: 'Trains PatchUQNet self-supervised, calibrates conformal thresholds, and scores streaming windows with MC-Dropout and KS drift.',
    what: 'Learns what normal drone behavior looks like, then flags unusual sensor readings along with how confident it is and whether the data distribution has drifted.',
    how: '<code>SwarmAnomalyDetector</code> wraps <code>PatchUQNet</code> in <code>detector.py</code>. Uses 80/20 temporal split, Gaussian NLL loss, 8-sample MC-Dropout, conformal quantile <code>threshold_</code>, and <code>ks_2samp</code> per channel.',
    steps: [
      ['Fit & split', '80% self-supervised training, 20% held-out conformal calibration.'],
      ['MC-Dropout', 'Run 8 stochastic forward passes to separate epistemic and aleatoric variance.'],
      ['KS drift', 'Run two-sample KS test against baseline_ref_ for each of the 6 features.'],
      ['Emit score', 'Return TelemetryInference with nll_score, is_anomaly, and channel_z2.'],
    ],
    cond: [
      'Should trained PatchUQNet weights and calibration stats be persisted to disk (e.g. torch.save) instead of retraining every run?',
      'Is 8 MC-Dropout samples fast enough for real-time 1 Hz edge inference on-board a UAV?',
    ],
  },
  {
    id: 'G',
    code: 'G',
    name: 'Topology Scorer',
    short: 'MESH GRAPH',
    group: 'det',
    gx: 5.5,
    gy: 8.5,
    w: 2.5,
    d: 2.5,
    h: 36,
    kind: 'box',
    one: 'Builds the live UAV communication graph and measures the blast radius of isolating an anomalous drone.',
    what: 'Checks whether a troubled drone is a critical bridge keeping the rest of the swarm connected to the ground station, and finds nearby healthy backup relays.',
    how: '<code>TopologyRiskScorer</code> in <code>detector.py</code> builds a <code>networkx.Graph</code> using <code>comm_radius_m=115.0</code> and <code>min_snr_db=10.0</code>, computing articulation points, betweenness centrality, and GCS reachability loss.',
    steps: [
      ['Build graph', 'Add UAV nodes and edges where distance <= 115 m and SNR >= 10 dB.'],
      ['Blast radius', 'Remove target UAV and measure lost GCS-connected nodes.'],
      ['Backup relays', 'Rank healthy neighbors by distance and return TopologyRiskReport.'],
    ],
    cond: [],
  },
  {
    id: 'I',
    code: 'I',
    name: 'Sensor Sub-Agent',
    short: 'SENSOR AGENT',
    group: 'tri',
    gx: 10.5,
    gy: 2.5,
    w: 2,
    d: 2,
    h: 40,
    kind: 'cards',
    one: 'Read-only diagnostic agent that classifies the dominant fault channel and checks epistemic uncertainty.',
    what: 'Looks at which sensor spiked the most and whether the AI is confused, then labels the problem (e.g., GPS spoofing, RF jamming, or unknown).',
    how: '<code>SensorIntegritySubAgent.diagnose()</code> in <code>triage_agent.py</code> ranks <code>channel_z2</code>, flags <code>high_epistemic_uncertainty</code> above <code>4 * epistemic_cal_p99_</code>, and classifies into 4 fault classes.',
    steps: [
      ['Rank channels', 'Sort channel_z2 descending to find dominant_channel.'],
      ['Classify fault', 'Map to GNSS_SPOOFING, RF_JAMMING, VISUAL_OOD_DEGRADATION, or COMPOSITE_UNKNOWN.'],
      ['Check drift', 'Collect channels with KS p-value < 0.01.'],
    ],
    cond: [],
  },
  {
    id: 'R',
    code: 'R',
    name: 'Doctrine RAG',
    short: 'SOP RAG',
    group: 'tri',
    gx: 10.5,
    gy: 6.5,
    w: 2,
    d: 2,
    h: 30,
    kind: 'store',
    one: 'Read-only hybrid BM25 + hashed 3-gram dense retriever over the tactical SOP corpus.',
    what: 'Searches the drone playbook (SOPs) using both exact keywords and fuzzy character patterns to find the best matching emergency procedure.',
    how: '<code>DoctrineRAGSubAgent</code> in <code>triage_agent.py</code> indexes <code>TACTICAL_SOP_CORPUS</code> (4 SOPs) in memory using BM25 (0.65 weight) + 128-dim MD5 3-gram embeddings (0.35 weight).',
    steps: [
      ['Tokenize', 'Extract lowercase alphanumeric tokens for BM25 scoring.'],
      ['Embed', 'Hash character 3-grams into a 128-dim L2-normalized vector.'],
      ['Retrieve', 'Return top-scoring TacticalSOP and hybrid score.'],
    ],
    cond: [
      'When the SOP corpus grows beyond 4 entries, should DoctrineRAGSubAgent move from in-memory NumPy to a persistent vector store?',
    ],
  },
  {
    id: 'O',
    code: 'O',
    name: 'Policy Arbiter',
    short: 'ARBITER',
    group: 'tri',
    gx: 14.5,
    gy: 4.5,
    w: 2.5,
    d: 2.5,
    h: 52,
    kind: 'gate',
    one: 'Deterministic safety-critical orchestrator that gates autonomous actions and emits SHA-256 audit traces.',
    what: 'Combines the sensor diagnosis, playbook recommendation, and mesh risk to decide whether the drone can act on its own or must ask a human operator.',
    how: '<code>DeterministicTriageOrchestrator.triage()</code> in <code>triage_agent.py</code> enforces hard safety rules (e.g. abstain on <code>COMPOSITE_UNKNOWN</code> or critical epistemic uncertainty; dispatch backup relay before freq-hop on articulation-point jamming) and signs <code>TriageDecision</code> with <code>audit_sha256</code>.',
    steps: [
      ['Diagnose', 'Call SensorIntegritySubAgent.diagnose(inf).'],
      ['Retrieve SOP', 'Query DoctrineRAGSubAgent with fault class and topology flags.'],
      ['Gate action', 'Apply deterministic safety rules and set requires_hitl.'],
      ['Sign audit', 'Compute SHA-256 over canonical JSON evidence payload.'],
    ],
    cond: [
      'Where should signed TriageDecision audit traces be persisted (e.g. append-only SQLite or JSONL) for post-mission compliance?',
    ],
  },
  {
    id: 'B',
    code: 'B',
    name: 'Benchmark Runner',
    short: 'BENCHMARK',
    group: 'evl',
    gx: 14.5,
    gy: 9.5,
    w: 2.5,
    d: 2.5,
    h: 38,
    kind: 'screen',
    one: 'Runs end-to-end training, streaming triage, baseline comparison, and paired bootstrap evaluation.',
    what: 'Executes the whole mission from start to finish, compares the AI against a simple z-score baseline, and prints the final scorecard and audit traces.',
    how: '<code>main()</code> in <code>run_benchmark.py</code> computes AUROC, point F1, incident recall, mean MTTD (sec), false-positive ticks, and 1000-sample paired bootstrap 95% CI, printing JSON to stdout.',
    steps: [
      ['Simulate & fit', 'Generate mission and fit SwarmAnomalyDetector.'],
      ['Stream loop', 'Step t=12..239: build mesh graph, predict_step, triage first hit per incident.'],
      ['Evaluate', 'Compare PatchUQNet vs rolling_zscore_baseline and print JSON report.'],
    ],
    cond: [],
  },
  {
    id: 'P',
    code: 'P',
    name: 'Audit & Model Store',
    short: 'PERSISTENCE',
    group: 'off',
    ghost: true,
    gx: 18.5,
    gy: 6.5,
    w: 2,
    d: 2,
    h: 30,
    kind: 'store',
    one: 'Planned: durable storage for PatchUQNet checkpoints, SOP embeddings, and signed TriageDecision audit logs.',
    what: 'Not built yet: a database or file store so trained models and emergency decision logs survive after the script finishes.',
    how: 'Currently all state is in-memory. Future: SQLite/Postgres for <code>TriageDecision</code> audit logs and <code>torch.save</code> for model weights.',
    steps: [
      ['Save model', 'Persist PatchUQNet weights and conformal threshold_.'],
      ['Log audit', 'Append TriageDecision JSON + audit_sha256 to immutable store.'],
    ],
    cond: ['Select storage backend (SQLite vs. Postgres + object store) when moving from benchmark to deployment.'],
  },
];

export const FLOWS = [
  {
    id: 'mission',
    name: 'End-to-end mission & triage',
    hops: [
      ['S', 'D', 'train_telemetry', { shape: '(8, 320, 6)' }, 'xy'],
      ['S', 'D', 'test_window', { uav_id: 1, t: 115, hist_len: 12 }, 'yx'],
      ['S', 'G', 'positions + snr', { uavs: 8, comm_radius_m: 115 }, 'xy'],
      ['D', 'O', 'TelemetryInference', { nll_score: 6.42, is_anomaly: true }, 'yx'],
      ['G', 'O', 'TopologyRiskReport', { is_articulation_point: true, risk_tier: 'CRITICAL' }, 'xy'],
      ['O', 'I', 'diagnose(inf)', { dominant_channel: 'rf_snr_db' }, 'xy'],
      ['I', 'O', 'RF_JAMMING', { high_epistemic: false }, 'yx'],
      ['O', 'R', 'retrieve(query)', { query: 'RF_JAMMING rf_snr_db articulation relay risk' }, 'xy'],
      ['R', 'O', 'SOP-COMMS-02', { score: 0.91 }, 'yx'],
      ['O', 'B', 'TriageDecision', { action: 'DISPATCH_BACKUP_RELAY', requires_hitl: true }, 'xy'],
    ],
  },
];

export const CH = [
  {
    id: 'sim',
    title: 'Mission & Telemetry',
    reveal: ['S'],
    lede: 'Everything starts with a simulated 8-UAV mission and 6-channel telemetry.',
    story: `<p><code>SwarmTelemetrySimulator</code> generates nominal flight paths and injects 3 ground-truth incidents: <mark>GNSS spoofing, RF jamming, and visual OOD</mark>.</p>`,
    flow: [['S', 'S', 'generate_mission', { train_steps: 320, test_steps: 240 }, 'xy']],
  },
  {
    id: 'detect',
    title: 'Uncertainty & Conformal Scoring',
    reveal: ['D'],
    lede: 'PatchUQNet learns normal telemetry and flags anomalies with calibrated uncertainty.',
    story: `<p><code>SwarmAnomalyDetector</code> trains on 80% of clean data, calibrates a <mark>conformal threshold</mark> on the remaining 20%, and checks for distribution drift with KS tests.</p>`,
    flow: [
      ['S', 'D', 'train_telemetry', { shape: '(8, 320, 6)' }, 'xy'],
      ['S', 'D', 'test_window', { hist_len: 12, features: 6 }, 'yx'],
    ],
  },
  {
    id: 'topo',
    title: 'Mesh Blast Radius',
    reveal: ['G'],
    lede: 'Before isolating a troubled drone, we check if it bridges the swarm to the ground.',
    story: `<p><code>TopologyRiskScorer</code> builds a live <code>networkx</code> mesh graph to detect <mark>articulation points</mark> and rank healthy backup relays.</p>`,
    flow: [
      ['S', 'G', 'positions_t + snr_t', { comm_radius_m: 115.0 }, 'xy'],
      ['G', 'G', 'assess_blast_radius', { risk_tier: 'CRITICAL' }, 'yx'],
    ],
  },
  {
    id: 'agents',
    title: 'Read-Only Sub-Agents',
    reveal: ['I', 'R'],
    lede: 'Two read-only sub-agents classify the fault and retrieve the matching SOP.',
    story: `<p><code>SensorIntegritySubAgent</code> identifies the dominant fault channel, while <code>DoctrineRAGSubAgent</code> runs <mark>hybrid BM25 + 3-gram dense retrieval</mark> over <code>TACTICAL_SOP_CORPUS</code>.</p>`,
    flow: [
      ['D', 'I', 'TelemetryInference', { nll_score: 6.42 }, 'xy'],
      ['I', 'R', 'fault_class', { fault_class: 'RF_JAMMING' }, 'yx'],
    ],
  },
  {
    id: 'arbiter',
    title: 'Deterministic Policy Arbiter',
    reveal: ['O'],
    lede: 'A rule-verified arbiter gates autonomous actions and signs an audit trace.',
    story: `<p><code>DeterministicTriageOrchestrator</code> combines diagnostics, SOPs, and topology risk with <mark>zero unconstrained LLM actuation</mark>, producing a SHA-256 signed <code>TriageDecision</code>.</p>`,
    flow: [
      ['D', 'O', 'TelemetryInference', { is_anomaly: true }, 'xy'],
      ['G', 'O', 'TopologyRiskReport', { is_articulation_point: true }, 'yx'],
      ['O', 'I', 'diagnose', {}, 'xy'],
      ['O', 'R', 'retrieve', {}, 'yx'],
    ],
  },
  {
    id: 'bench',
    title: 'Benchmark & Planned Persistence',
    reveal: ['B', 'P'],
    lede: 'The benchmark runner evaluates the full pipeline; persistence is planned for v1.',
    story: `<p><code>run_benchmark.py</code> compares <code>PatchUQNet</code> against a rolling z-score baseline using <mark>paired bootstrap AUROC</mark>. Persistent storage (<code>P</code>) is currently a ghost for future deployment.</p>`,
    flow: [
      ['O', 'B', 'TriageDecision', { trace_id: 'TR-1-115' }, 'xy'],
      ['O', 'P', 'audit_log (planned)', { audit_sha256: 'sha256...' }, 'yx'],
    ],
  },
  {
    id: 'all',
    title: 'The whole system',
    reveal: [],
    lede: 'Everything at once, for free exploration.',
    story: `<p>Choose a flow (bottom left), hover any structure to read, click to pin, or press <code>→</code> to step inside. Check <mark>Open questions</mark> for practical v1 architecture decisions.</p>`,
    flow: null,
  },
];

export const HOW_HTML = `<div class="eyebrow">AegisMesh · v0</div>
<h1 class="t">How it's built</h1>
<div class="sub">4 Python modules · purely in-memory</div>
<h3 class="sec">Filesystem</h3>
<pre>dsa_practice/
  sim.py            # SwarmTelemetrySimulator
  detector.py       # PatchUQNet, SwarmAnomalyDetector, TopologyRiskScorer
  triage_agent.py   # SensorIntegritySubAgent, DoctrineRAGSubAgent, DeterministicTriageOrchestrator
  run_benchmark.py  # End-to-end benchmark & bootstrap evaluation</pre>`;
