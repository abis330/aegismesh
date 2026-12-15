"""
# Multi-UAV kinematics, mesh topology & adversarial fault injector
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

FEATURE_NAMES: Tuple[str, ...] = (
    "gnss_imu_residual_m",     # GPS vs. motion-sensor disagreement in meters (catches fake GPS signals)
    "rf_snr_db",               # Radio signal strength vs. background noise (how clearly the drone hears)
    "packet_loss_rate",        # Fraction of radio messages dropped (0 = none lost, 1 = all lost)
    "vlm_embed_cosine_shift",  # How weird/different the drone's camera view looks (e.g., smoke or fake video)
    "edge_cpu_temp_c",         # How hot the drone's onboard computer brain is in Celsius
    "battery_drain_norm",      # How fast the battery is draining compared to normal (1.0 = normal)
)


@dataclass(frozen=True)
class IncidentGroundTruth:
    incident_id: str
    uav_id: int
    start_t: int
    end_t: int
    fault_type: str
    description: str


@dataclass
class MissionDataset:
    train_telemetry: np.ndarray        # (N, T_train, D) clean baseline
    test_telemetry: np.ndarray         # (N, T_test, D) contested mission
    test_positions: np.ndarray         # (N, T_test, 2) meters
    test_labels: np.ndarray            # (N, T_test) binary ground truth
    incidents: List[IncidentGroundTruth]


class SwarmTelemetrySimulator:
    """Simulates an N-UAV autonomous ISR mesh under nominal and contested conditions."""

    def __init__(self, num_uavs: int = 8, seed: int = 42) -> None:
        self.num_uavs = num_uavs
        self.rng = np.random.default_rng(seed)

    def _generate_nominal(self, steps: int) -> Tuple[np.ndarray, np.ndarray]:
        n, d = self.num_uavs, len(FEATURE_NAMES)
        data = np.zeros((n, steps, d), dtype=np.float32)
        positions = np.zeros((n, steps, 2), dtype=np.float32)

        t_grid = np.arange(steps, dtype=np.float32)

        # UAV-0 hovers near the GCS (Ground Control Station) relay origin; UAV-1 acts as a forward bridge relay.
        for u in range(n):
            angle0 = (2.0 * np.pi * u) / n
            if u == 0:
                positions[u, :, 0] = 0.0 + self.rng.normal(0.0, 1.0, steps)
                positions[u, :, 1] = 0.0 + self.rng.normal(0.0, 1.0, steps)
            elif u == 1:
                positions[u, :, 0] = 85.0 + 4.0 * np.sin(0.03 * t_grid)
                positions[u, :, 1] = 0.0 + 4.0 * np.cos(0.03 * t_grid)
            else:
                # Forward reconnaissance cluster routed through UAV-1
                cx = 165.0 + 25.0 * np.cos(angle0)
                cy = 35.0 * np.sin(angle0)
                positions[u, :, 0] = cx + 8.0 * np.cos(0.04 * t_grid + angle0)
                positions[u, :, 1] = cy + 8.0 * np.sin(0.04 * t_grid + angle0)

            # Smooth AR(1)-style correlated baseline telemetry
            phase = self.rng.uniform(0, 2 * np.pi)
            data[u, :, 0] = np.clip(
                0.15 + 0.02 * np.sin(0.05 * t_grid + phase) + self.rng.normal(0, 0.035, steps),
                0.01,
                None,
            )
            data[u, :, 1] = 24.0 + 1.0 * np.cos(0.03 * t_grid + phase) + self.rng.normal(0, 1.2, steps)
            data[u, :, 2] = np.clip(0.02 + self.rng.normal(0, 0.008, steps), 0.0, 1.0)
            data[u, :, 3] = np.clip(
                0.12 + 0.02 * np.sin(0.04 * t_grid + phase) + self.rng.normal(0, 0.025, steps),
                0.0,
                1.0,
            )
            data[u, :, 4] = 58.0 + 1.5 * np.sin(0.02 * t_grid + phase) + self.rng.normal(0, 1.0, steps)
            data[u, :, 5] = np.clip(1.0 + self.rng.normal(0, 0.06, steps), 0.5, None)

        return data, positions

    def generate_mission(self, train_steps: int = 320, test_steps: int = 240) -> MissionDataset:
        train_telemetry, _ = self._generate_nominal(train_steps)
        test_telemetry, test_positions = self._generate_nominal(test_steps)
        test_labels = np.zeros((self.num_uavs, test_steps), dtype=np.int32)

        incidents: List[IncidentGroundTruth] = [
            IncidentGroundTruth(
                incident_id="INC-001",
                uav_id=2,
                start_t=55,
                end_t=90,
                fault_type="GNSS_SPOOFING",
                description="Progressive GNSS-IMU innovation divergence consistent with meaconing/spoofing.",
            ),
            IncidentGroundTruth(
                incident_id="INC-002",
                uav_id=1,
                start_t=115,
                end_t=150,
                fault_type="RF_JAMMING",
                description="Severe narrowband RF jamming on critical relay bridge UAV-1.",
            ),
            IncidentGroundTruth(
                incident_id="INC-003",
                uav_id=5,
                start_t=175,
                end_t=210,
                fault_type="VISUAL_OOD_DEGRADATION",
                description="Sharp CLIP/ViT embedding manifold shift from battlefield smoke/sensor spoofing.",
            ),
        ]

        for inc in incidents:
            s, e, u = inc.start_t, inc.end_t, inc.uav_id
            length = e - s
            test_labels[u, s:e] = 1

            if inc.fault_type == "GNSS_SPOOFING":
                ramp = np.linspace(0.8, 4.5, length, dtype=np.float32)
                test_telemetry[u, s:e, 0] += ramp + self.rng.normal(0, 0.15, length)

            elif inc.fault_type == "RF_JAMMING":
                test_telemetry[u, s:e, 1] -= self.rng.uniform(14.5, 17.5, length)
                test_telemetry[u, s:e, 2] = np.clip(
                    test_telemetry[u, s:e, 2] + self.rng.uniform(0.55, 0.80, length), 0.0, 1.0
                )

            elif inc.fault_type == "VISUAL_OOD_DEGRADATION":
                test_telemetry[u, s:e, 3] = np.clip(
                    test_telemetry[u, s:e, 3] + self.rng.uniform(0.48, 0.72, length), 0.0, 1.0
                )
                test_telemetry[u, s:e, 4] += self.rng.uniform(4.0, 7.0, length)

        return MissionDataset(
            train_telemetry=train_telemetry,
            test_telemetry=test_telemetry,
            test_positions=test_positions,
            test_labels=test_labels,
            incidents=incidents,
        )