"""
SmartCompositeEngine — Thompson Sampling over (algorithm, threshold) arms.

A bandit-based engine that jointly selects clustering algorithm and similarity
threshold. Rebuilds are handled externally via --rebuild-every.

Architecture:
    Phase 1 (Days 0-3): Round-robin through all 4 arms
    Phase 2 (Days 4+):  Thompson Sampling with 10% uniform exploration

Arms:
    (louvain, 0.85), (louvain, 0.90), (wcc, 0.85), (wcc, 0.90)

Usage:
    engine = SmartCompositeEngine(driver, database="synthetic", seed=42)
    decision = engine.decide()  # returns AdaptiveDecisionResult with .threshold
    # ... run resolution ...
    engine.add_quality_observation({'f1': 0.78, 'precision': 0.85, 'recall': 0.72})
"""

import logging
import random
import statistics
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple

from .adaptive_decision_engine import (
    AdaptiveDecisionResult,
    DecisionLevel,
    UpdateAction,
    GraphDimensions,
    DimensionTracker,
)


@dataclass
class BetaArm:
    """Single arm in the Thompson Sampling bandit."""
    algorithm: str
    threshold: float
    alpha: float = 1.0        # Beta prior: successes + 1
    beta_param: float = 1.0   # Beta prior: failures + 1
    pull_count: int = 0
    f1_history: List[Tuple[int, float]] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.algorithm}_{self.threshold}"

    def sample(self, rng: random.Random) -> float:
        """Draw from Beta(alpha, beta_param) posterior."""
        return rng.betavariate(self.alpha, self.beta_param)

    def update(self, f1: float, median_f1: float):
        """Update posterior based on whether F1 exceeds the running median.

        Using the median as the reward threshold makes the bandit adaptive
        to the current difficulty level rather than using an absolute target.
        """
        if f1 >= median_f1:
            self.alpha += 1.0
        else:
            self.beta_param += 1.0
        self.pull_count += 1

    @property
    def mean(self) -> float:
        """Posterior mean = alpha / (alpha + beta)."""
        return self.alpha / (self.alpha + self.beta_param)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'algorithm': self.algorithm,
            'threshold': self.threshold,
            'alpha': self.alpha,
            'beta': self.beta_param,
            'pull_count': self.pull_count,
            'posterior_mean': round(self.mean, 4),
            'f1_history': [{'day': d, 'f1': round(f, 4)} for d, f in self.f1_history],
        }


class SmartCompositeEngine:
    """Thompson Sampling bandit over (algorithm, threshold) arms.

    Implements the same interface as AdaptiveDecisionEngine for drop-in use
    in the experiment runner.
    """

    ROUND_ROBIN_DAYS = 4      # Phase 1: days 0-3 (day_count 1-4)
    EXPLORATION_RATE = 0.10   # Phase 2: 10% uniform exploration
    MEDIAN_WINDOW = 10        # Rolling window for median F1 computation
    REBUILD_LOOKBACK = 5      # Compare last N days vs prior N days
    REBUILD_DROP_THRESHOLD = 0.02  # Trigger rebuild if mean F1 drops >= 2pp
    REBUILD_COOLDOWN = 5      # Minimum days between rebuilds
    REBUILD_MIN_DAY = 6       # Don't trigger before day 6 (need round-robin data)

    ARMS_CONFIG = [
        ('louvain', 0.85),
        ('louvain', 0.90),
        ('wcc', 0.85),
        ('wcc', 0.90),
    ]

    def __init__(self, driver, database: str = "neo4j", seed: int = None,
                 drift_threshold: float = None, drift_lookback: int = None,
                 drift_cooldown: int = None, drift_min_day: int = None):
        self.driver = driver
        self.database = database
        self._rng = random.Random(seed)

        # Per-instance overrides for drift detection (fall back to class defaults)
        if drift_threshold is not None:
            self.REBUILD_DROP_THRESHOLD = drift_threshold
        if drift_lookback is not None:
            self.REBUILD_LOOKBACK = drift_lookback
        if drift_cooldown is not None:
            self.REBUILD_COOLDOWN = drift_cooldown
        if drift_min_day is not None:
            self.REBUILD_MIN_DAY = drift_min_day

        self.day_count = 0

        self.arms: List[BetaArm] = [
            BetaArm(algorithm=algo, threshold=thresh)
            for algo, thresh in self.ARMS_CONFIG
        ]

        self.quality_history: List[Dict[str, Any]] = []
        self.org_quality_history: List[Dict[str, Any]] = []

        self.dimension_tracker = DimensionTracker(driver, database)

        self.last_arm: Optional[BetaArm] = None
        self.last_dimensions: Optional[GraphDimensions] = None
        self.last_action: Optional[UpdateAction] = None

        self.threshold_trajectory: List[Dict[str, Any]] = []

        self._last_rebuild_day: int = 0
        self._rebuild_count: int = 0
        self._rebuild_history: List[Dict[str, Any]] = []

        logging.info(f"SmartCompositeEngine initialized: {len(self.arms)} arms, "
                     f"database={database}, seed={seed}")

    # ------------------------------------------------------------------
    # Primary interface
    # ------------------------------------------------------------------

    def decide(self) -> AdaptiveDecisionResult:
        """Select an (algorithm, threshold) arm for this day.

        Phase 1 (days 1-4): Round-robin through arms in fixed order.
        Phase 2 (days 5+):  Thompson Sampling with 10% exploration.
        """
        self.day_count += 1

        # Capture graph dimensions (for analysis, not arm selection)
        dims = self.dimension_tracker.capture(self.day_count)
        self.last_dimensions = dims

        # Check for rebuild trigger before arm selection
        rebuild_reason = self._check_rebuild_needed()
        if rebuild_reason is not None:
            self._last_rebuild_day = self.day_count
            self._rebuild_count += 1
            self._rebuild_history.append({
                'day': self.day_count,
                'reason': rebuild_reason,
            })
            logging.info(f"SmartComposite (Day {self.day_count}): REBUILD TRIGGERED — {rebuild_reason}")

        if self.day_count <= self.ROUND_ROBIN_DAYS:
            arm_index = (self.day_count - 1) % len(self.arms)
            arm = self.arms[arm_index]
            phase = "round-robin"
            confidence = 0.5
            level = DecisionLevel.EXPLORATION
            reason = (f"Round-robin phase (day {self.day_count}/{self.ROUND_ROBIN_DAYS}): "
                      f"{arm.label}")
        else:
            if self._rng.random() < self.EXPLORATION_RATE:
                arm = self._rng.choice(self.arms)
                phase = "exploration"
                confidence = 0.5
                level = DecisionLevel.EXPLORATION
                reason = f"Exploration (10%): {arm.label}"
            else:
                samples = [(a, a.sample(self._rng)) for a in self.arms]
                arm, best_sample = max(samples, key=lambda x: x[1])
                phase = "thompson"
                confidence = arm.mean
                level = DecisionLevel.OUTCOME_BASED
                reason = (f"Thompson Sampling: {arm.label} "
                          f"(posterior mean={arm.mean:.3f}, "
                          f"alpha={arm.alpha:.0f}, beta={arm.beta_param:.0f})")

        self.last_arm = arm
        action = UpdateAction.FULL_REBUILD if rebuild_reason else UpdateAction.INCREMENTAL
        self.last_action = action

        self.threshold_trajectory.append({
            'day': self.day_count,
            'arm': arm.label,
            'algorithm': arm.algorithm,
            'threshold': arm.threshold,
            'phase': phase,
            'rebuild': rebuild_reason is not None,
        })

        if rebuild_reason:
            reason = f"REBUILD: {rebuild_reason} | Arm: {reason}"

        logging.info(f"SmartComposite (Day {self.day_count}): {arm.label} [{phase}]"
                     f"{' [REBUILD]' if rebuild_reason else ''}")

        return AdaptiveDecisionResult(
            action=action,
            algorithm=arm.algorithm,
            reason=reason,
            confidence=confidence,
            level=level,
            graph_dimensions=dims,
            threshold=arm.threshold,
        )

    def add_quality_observation(self, quality: Dict[str, float]):
        """Record person quality observation and update the arm that was played."""
        f1 = quality.get('f1', 0)

        self.quality_history.append({
            'timestamp': datetime.now().isoformat(),
            'day': self.day_count,
            **quality,
        })

        if self.last_arm is not None:
            median_f1 = self._compute_median_f1()
            self.last_arm.update(f1, median_f1)
            self.last_arm.f1_history.append((self.day_count, f1))
            logging.info(f"  Updated arm {self.last_arm.label}: F1={f1:.4f} "
                         f"(median={median_f1:.4f}, "
                         f"alpha={self.last_arm.alpha:.0f}, "
                         f"beta={self.last_arm.beta_param:.0f})")

    def add_org_quality_observation(self, quality: Dict[str, float]):
        """Record organization quality observation (tracked, not used for arm selection)."""
        self.org_quality_history.append({
            'timestamp': datetime.now().isoformat(),
            'day': self.day_count,
            **quality,
        })

    def reset(self):
        """Reset engine state for a new experiment."""
        self.day_count = 0
        self.arms = [
            BetaArm(algorithm=algo, threshold=thresh)
            for algo, thresh in self.ARMS_CONFIG
        ]
        self.quality_history = []
        self.org_quality_history = []
        self.dimension_tracker.reset()
        self.last_arm = None
        self.last_dimensions = None
        self.last_action = None
        self.threshold_trajectory = []
        self._last_rebuild_day = 0
        self._rebuild_count = 0
        self._rebuild_history = []
        logging.info("SmartCompositeEngine state reset.")

    def get_analysis_export(self) -> Dict[str, Any]:
        """Export all data for analysis and visualization."""
        arm_summaries = {}
        for arm in self.arms:
            f1_values = [f1 for _, f1 in arm.f1_history]
            arm_summaries[arm.label] = {
                **arm.to_dict(),
                'avg_f1': round(statistics.mean(f1_values), 4) if f1_values else 0,
            }

        best_arm = max(self.arms, key=lambda a: a.mean) if self.arms else None

        # Compute per-algorithm avg F1 for summary compatibility
        louvain_f1s = [f1 for a in self.arms if a.algorithm == 'louvain'
                       for _, f1 in a.f1_history]
        wcc_f1s = [f1 for a in self.arms if a.algorithm == 'wcc'
                   for _, f1 in a.f1_history]

        return {
            'metadata': {
                'database': self.database,
                'total_days': self.day_count,
                'engine': 'smart_composite',
                'version': '1.0',
                'num_arms': len(self.arms),
                'round_robin_days': self.ROUND_ROBIN_DAYS,
                'exploration_rate': self.EXPLORATION_RATE,
            },
            'quality_history': self.quality_history,
            'org_quality_history': self.org_quality_history,
            'arm_posteriors': arm_summaries,
            'threshold_trajectory': self.threshold_trajectory,
            'dimension_history': [d.to_dict() for d in self.dimension_tracker.history],
            'summary': {
                'best_arm': best_arm.label if best_arm else '',
                'best_arm_posterior_mean': round(best_arm.mean, 4) if best_arm else 0,
                'best_arm_pulls': best_arm.pull_count if best_arm else 0,
                'louvain_avg_f1': round(statistics.mean(louvain_f1s), 4) if louvain_f1s else 0,
                'wcc_avg_f1': round(statistics.mean(wcc_f1s), 4) if wcc_f1s else 0,
                'total_rebuilds': self._rebuild_count,
                'helpful_rebuilds': self._rebuild_count,
                'rebuild_history': self._rebuild_history,
                'org_final_f1': (
                    self.org_quality_history[-1].get('f1', 0)
                    if self.org_quality_history else 0
                ),
                'org_avg_f1': (
                    round(statistics.mean(
                        [q.get('f1', 0) for q in self.org_quality_history[-5:]]
                    ), 4) if self.org_quality_history else 0
                ),
            },
        }

    # ------------------------------------------------------------------
    # Compatibility methods (match AdaptiveDecisionEngine interface)
    # ------------------------------------------------------------------

    def evaluate(self, subgraph: str = None, current_state=None,
                 baseline_state=None, change_metrics=None,
                 historical_precision: float = 0.5):
        """Compatibility wrapper — routes through decide()."""
        result = self.decide()

        class _compat:
            pass

        obj = _compat()
        obj.update_decision = result.action.value
        obj.clustering_algorithm = result.algorithm
        obj.update_reason = result.reason
        obj.clustering_reason = f"Thompson Sampling arm: {self.last_arm.label}" if self.last_arm else ""
        obj.confidence = result.confidence
        obj.record_delta = 0
        return obj

    def record_outcome(self, quality: Dict[str, float], did_rebuild: bool = False):
        """Compatibility alias for add_quality_observation."""
        self.add_quality_observation(quality)

    def record_org_outcome(self, quality: Dict[str, float]):
        """Compatibility alias for add_org_quality_observation."""
        self.add_org_quality_observation(quality)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _check_rebuild_needed(self) -> Optional[str]:
        """Check if F1 trend warrants a full rebuild.

        Compares the mean F1 of the last REBUILD_LOOKBACK days against the
        prior REBUILD_LOOKBACK days. If the drop exceeds REBUILD_DROP_THRESHOLD,
        returns a reason string; otherwise returns None.
        """
        if self.day_count < self.REBUILD_MIN_DAY:
            return None
        if (self.day_count - self._last_rebuild_day) < self.REBUILD_COOLDOWN:
            return None
        if len(self.quality_history) < self.REBUILD_LOOKBACK * 2:
            return None

        recent = [q.get('f1', 0) for q in self.quality_history[-self.REBUILD_LOOKBACK:]]
        prior = [q.get('f1', 0) for q in self.quality_history[-(self.REBUILD_LOOKBACK * 2):-self.REBUILD_LOOKBACK]]

        recent_mean = statistics.mean(recent)
        prior_mean = statistics.mean(prior)
        drop = prior_mean - recent_mean

        if drop >= self.REBUILD_DROP_THRESHOLD:
            return (f"Quality degradation detected: F1 dropped {drop:.4f} "
                    f"(prior {self.REBUILD_LOOKBACK}d mean={prior_mean:.4f} → "
                    f"recent {self.REBUILD_LOOKBACK}d mean={recent_mean:.4f})")
        return None

    def _compute_median_f1(self) -> float:
        """Compute median F1 from recent observations across all arms."""
        recent = [q.get('f1', 0) for q in self.quality_history[-self.MEDIAN_WINDOW:]]
        if not recent:
            return 0.5
        return statistics.median(recent)
