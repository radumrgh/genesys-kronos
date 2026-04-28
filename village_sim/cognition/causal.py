from __future__ import annotations
from typing import TYPE_CHECKING, Any
from collections import defaultdict

if TYPE_CHECKING:
    from village_sim.agents import AgentState


# Phase 37: Protocol for models that support predict() and imagine_rollout()
class _PredictiveModel:
    """Minimal protocol for predictive models used by causal engine."""

    @property
    def is_warm(self) -> bool: ...

    def predict(
        self, state: dict[str, float], action_type: str, location: str
    ) -> dict[str, float]: ...


class CausalLink:
    """Represents a causal relationship."""

    def __init__(self, cause: str, effect: str, strength: float = 0.5):
        self.cause = cause
        self.effect = effect
        self.strength = strength
        self.evidence_count = 0
        self.interventional_count = 0

    def strengthen(self, is_interventional: bool = False) -> None:
        self.evidence_count += 1
        if is_interventional:
            self.interventional_count += 1
        # Interventional evidence counts 3x more
        effective_count = self.evidence_count + 2 * self.interventional_count
        self.strength = min(1.0, 0.3 + (effective_count * 0.1))

    def weaken(self) -> None:
        self.strength = max(0.0, self.strength - 0.05)


class CausalEngine:
    """Causal reasoning with DAG, do-calculus, and interventional inference.

    Phase 32 upgrades:
    - Causal DAG built from NeuralCausalDiscovery adjacency + observed links
    - do() operator for simulating interventions with NeuralForwardModel
    - Interventional flag on observations (3x evidential weight)
    - Backdoor-criterion-based interventional effect estimation
    """

    def __init__(self):
        self.causal_links: dict[str, dict[str, CausalLink]] = defaultdict(dict)
        self.max_links_per_cause = 10
        # Phase 32: causal DAG for do-calculus
        self.causal_dag: dict[str, set[str]] = defaultdict(set)
        # Phase 32: interventional estimates cache
        self._interventional_estimates: dict[tuple[str, str], float] = {}

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def observe(self, cause: str, effect: str, is_interventional: bool = False) -> None:
        """Record a cause-effect relationship.

        Interventional observations (from experiments) receive 3x weight.
        """
        if cause not in self.causal_links:
            self.causal_links[cause] = {}

        if effect in self.causal_links[cause]:
            self.causal_links[cause][effect].strengthen(is_interventional)
        else:
            if len(self.causal_links[cause]) < self.max_links_per_cause:
                link = CausalLink(cause, effect)
                if is_interventional:
                    link.interventional_count = 1
                    link.strengthen(is_interventional=True)
                self.causal_links[cause][effect] = link
            else:
                weakest = min(
                    self.causal_links[cause].values(), key=lambda x: x.strength
                )
                del self.causal_links[cause][weakest.effect]
                self.causal_links[cause][effect] = CausalLink(cause, effect)

        # Update DAG
        self.causal_dag[cause].add(effect)

    def record_outcome(
        self, action: str, outcome_score: float, is_interventional: bool = False
    ) -> None:
        """Helper to record success or failure of an action."""
        if outcome_score > 0.1:
            self.observe(action, "success", is_interventional)
            self.observe(action, f"success_{action}", is_interventional)
        elif outcome_score < -0.1:
            self.observe(action, "failure", is_interventional)
            self.observe(action, f"failure_{action}", is_interventional)

    # ------------------------------------------------------------------
    # Neural DAG integration
    # ------------------------------------------------------------------

    def build_dag_from_neural(self, neural_graph: dict[tuple[str, str], float]) -> None:
        """Populate causal_dag from NeuralCausalDiscovery learned graph.

        Args:
            neural_graph: mapping of (cause_var, effect_var) -> strength
        """
        if neural_graph is None:
            return
        for (cause, effect), strength in neural_graph.items():
            if strength > 0.2:
                self.causal_dag[cause].add(effect)
                # Also create/update symbolic link if it doesn't exist
                if effect not in self.causal_links.get(cause, {}):
                    self.observe(cause, effect)
                    # Override strength with neural estimate
                    self.causal_links[cause][effect].strength = min(1.0, strength)

    # ------------------------------------------------------------------
    # do-calculus
    # ------------------------------------------------------------------

    def do(
        self,
        cause: str,
        state: dict[str, float] | None = None,
        model: Any = None,
        location: str = "unknown",
    ) -> dict[str, float] | None:
        """Simulate an intervention: set 'cause' and propagate effects.

        Uses the NeuralForwardModel to predict downstream biological deltas
        when available. Falls back to symbolic link propagation.

        Args:
            cause: The action or variable to intervene on.
            state: Current state dict (for NFM prediction).
            nfm: NeuralForwardModel for simulation.
            location: Current location (for NFM).

        Returns:
            Predicted deltas dict, or None if simulation not possible.
        """
        if model is not None and state is not None and getattr(model, "is_warm", False):
            return model.predict(state, cause, location)

        # Fallback: symbolic propagation through DAG
        if cause not in self.causal_dag:
            return None

        # Simple heuristic: each effect gets a small delta proportional to link strength
        predicted = {}
        for effect in self.causal_dag[cause]:
            link = self.causal_links.get(cause, {}).get(effect)
            strength = link.strength if link else 0.3
            # Map symbolic effects to biological deltas heuristically
            if effect.startswith("success"):
                predicted["delta_calm"] = (
                    predicted.get("delta_calm", 0.0) + 0.1 * strength
                )
                predicted["delta_health"] = (
                    predicted.get("delta_health", 0.0) + 0.05 * strength
                )
            elif effect.startswith("failure"):
                predicted["delta_fear"] = (
                    predicted.get("delta_fear", 0.0) + 0.1 * strength
                )
                predicted["delta_health"] = (
                    predicted.get("delta_health", 0.0) - 0.05 * strength
                )
            else:
                # Generic effect: small curiosity change
                predicted["delta_curiosity"] = (
                    predicted.get("delta_curiosity", 0.0) + 0.02 * strength
                )

        return predicted if predicted else None

    # ------------------------------------------------------------------
    # Phase 37: Abductive causal reasoning (Pearl's rung 3)
    # ------------------------------------------------------------------

    @staticmethod
    def abduct(
        observed_state: dict[str, float],
        predicted_deltas: dict[str, float],
    ) -> dict[str, float]:
        """Infer exogenous noise variables from prediction error.

        Given the observed actual state and the model-predicted deltas,
        compute the residual (noise) for each biological variable.

        noise[variable] = actual_delta - predicted_delta

        These noise terms represent the "exogenous" influence that the
        model did not account for — luck, hidden variables, or stochastic
        environment effects.
        """
        noise: dict[str, float] = {}
        for key in observed_state:
            if key.startswith("delta_"):
                var = key.replace("delta_", "")
                actual_delta = observed_state.get(key, 0.0)
                predicted_delta = predicted_deltas.get(key, 0.0)
                noise[var] = actual_delta - predicted_delta
        return noise

    def what_if(
        self,
        actual_history: dict[str, float],
        alternative_action: str,
        model: Any,
        location: str = "unknown",
        steps: int = 3,
    ) -> dict[str, Any] | None:
        """Full counterfactual query using abduction + do + prediction.

        Pearl's three steps for counterfactual inference:
        1. Abduction: infer noise from actual observation vs. prediction
        2. Action: apply do(alternative_action) to the abducted state
        3. Prediction: roll forward to see what would have happened

        Args:
            actual_history: The observed state including actual deltas.
            alternative_action: The action to counterfactually evaluate.
            model: Predictive model (NeuralForwardModel or ExtendedWorldModel).
            location: Current location.
            steps: Number of steps to roll forward.

        Returns:
            Dict with counterfactual prediction and confidence, or None.
        """
        if model is None or not getattr(model, "is_warm", False):
            return None

        # Step 1: Abduction — infer noise from actual outcome
        # Predict what the model would have predicted for the actual action
        actual_action = actual_history.get("action_type", "move")
        actual_state = {
            k: v for k, v in actual_history.items() if not k.startswith("delta_")
        }
        predicted_actual = model.predict(actual_state, actual_action, location)
        noise = self.abduct(actual_history, predicted_actual)

        # Step 2: Action — predict under alternative action
        predicted_alt = model.predict(actual_state, alternative_action, location)

        # Step 3: Prediction — add inferred noise to alternative prediction
        counterfactual: dict[str, float] = {}
        for key, pred_delta in predicted_alt.items():
            var = key.replace("delta_", "")
            # Counterfactual = predicted under alternative + noise
            cf_delta = pred_delta + noise.get(var, 0.0)
            counterfactual[key] = cf_delta

        # Confidence decreases with the magnitude of inferred noise
        # (high noise = model poorly understood the situation = low confidence)
        noise_magnitude = sum(abs(v) for v in noise.values()) / max(1, len(noise))
        confidence = max(0.1, 1.0 - noise_magnitude * 2.0)

        # If model supports imagine_rollout, use it for multi-step
        rollout = None
        if hasattr(model, "imagine_rollout"):
            rollout = model.imagine_rollout(
                actual_state, alternative_action, location, steps=steps
            )

        return {
            "counterfactual_deltas": counterfactual,
            "inferred_noise": noise,
            "confidence": confidence,
            "alternative_action": alternative_action,
            "rollout": rollout,
        }

    def deep_regret(
        self,
        actual_history: dict[str, float],
        alternative_action: str,
        model: Any,
        location: str = "unknown",
    ) -> float | None:
        """Phase 37: Compute deep regret using abductive counterfactual.

        Returns the utility difference between counterfactual outcome and
        actual outcome. Positive = alternative would have been better.
        """
        result = self.what_if(actual_history, alternative_action, model, location)
        if result is None:
            return None

        cf_deltas = result["counterfactual_deltas"]
        # Score counterfactual outcome
        cf_score = (
            -cf_deltas.get("delta_hunger", 0.0)
            - cf_deltas.get("delta_fatigue", 0.0)
            - cf_deltas.get("delta_fear", 0.0)
            + cf_deltas.get("delta_energy", 0.0)
            + cf_deltas.get("delta_health", 0.0)
            + cf_deltas.get("delta_calm", 0.0)
        )

        # Score actual outcome
        actual_score = (
            -actual_history.get("delta_hunger", 0.0)
            - actual_history.get("delta_fatigue", 0.0)
            - actual_history.get("delta_fear", 0.0)
            + actual_history.get("delta_energy", 0.0)
            + actual_history.get("delta_health", 0.0)
            + actual_history.get("delta_calm", 0.0)
        )

        return cf_score - actual_score

    # ------------------------------------------------------------------
    # Interventional inference
    # ------------------------------------------------------------------

    def _has_backdoor_path(self, cause: str, effect: str) -> bool:
        """Check if there exists a backdoor path from cause to effect.

        A backdoor path is any path from cause to effect that starts with
        an arrow into cause. We approximate by checking if there's any
        common ancestor in the DAG.
        """
        # Find ancestors of cause
        cause_ancestors: set[str] = set()
        queue = [cause]
        visited = {cause}
        while queue:
            node = queue.pop(0)
            for parent, children in self.causal_dag.items():
                if node in children and parent not in visited:
                    visited.add(parent)
                    cause_ancestors.add(parent)
                    queue.append(parent)

        # Find ancestors of effect
        effect_ancestors: set[str] = set()
        queue = [effect]
        visited = {effect}
        while queue:
            node = queue.pop(0)
            for parent, children in self.causal_dag.items():
                if node in children and parent not in visited:
                    visited.add(parent)
                    effect_ancestors.add(parent)
                    queue.append(parent)

        return bool(cause_ancestors & effect_ancestors)

    def infer_interventional_effect(self, cause: str, effect: str) -> float | None:
        """Estimate P(effect | do(cause)) using simplified do-calculus.

        If there's no backdoor path, observational estimate = interventional.
        If there is, we adjust by the strength of confounding paths.

        Returns:
            Estimated probability/strength of effect under intervention,
            or None if insufficient data.
        """
        # Check cache
        key = (cause, effect)
        if key in self._interventional_estimates:
            return self._interventional_estimates[key]

        # Get observational estimate
        obs = self.causal_links.get(cause, {}).get(effect)
        if obs is None:
            return None

        obs_strength = obs.strength

        # Check for backdoor confounding
        if not self._has_backdoor_path(cause, effect):
            # No confounding: observational = interventional
            self._interventional_estimates[key] = obs_strength
            return obs_strength

        # Adjust for confounding: penalize observational estimate
        # Heuristic: reduce by 20% if there are confounding paths
        adjusted = obs_strength * 0.8
        # Boost if we have interventional evidence
        if obs.interventional_count > 0:
            # Weighted average favoring interventional evidence
            interv_weight = min(0.5, obs.interventional_count / 5.0)
            adjusted = (1 - interv_weight) * adjusted + interv_weight * obs_strength

        self._interventional_estimates[key] = adjusted
        return adjusted

    def clear_interventional_cache(self) -> None:
        """Clear cached interventional estimates (call when DAG changes significantly)."""
        self._interventional_estimates.clear()

    # ------------------------------------------------------------------
    # Legacy inference methods
    # ------------------------------------------------------------------

    def infer_probable_cause(self, effect: str) -> list[tuple[str, float]]:
        """Given an effect, find likely causes."""
        candidates = []
        for cause, links in self.causal_links.items():
            if effect in links:
                candidates.append((cause, links[effect].strength))

        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:3]

    def infer_probable_effect(self, cause: str) -> list[tuple[str, float]]:
        """Given a cause, predict likely effects."""
        if cause not in self.causal_links:
            return []

        effects = []
        for effect, link in self.causal_links[cause].items():
            effects.append((effect, link.strength))

        effects.sort(key=lambda x: x[1], reverse=True)
        return effects[:3]

    def explain_event(self, event: str) -> str:
        """Generate a causal explanation for an event."""
        causes = self.infer_probable_cause(event)
        if not causes:
            return f"Unknown why {event} happens."

        cause_str, confidence = causes[0]
        if confidence > 0.7:
            return f"{event} likely because {cause_str} (confidence: {confidence:.0%})"
        elif confidence > 0.4:
            return f"{event} possibly because {cause_str}"
        else:
            return f"{event} might be related to {cause_str}"

    def merge_links(self, cause1: str, cause2: str) -> None:
        """Merge two causes into a more general cause."""
        if cause1 not in self.causal_links or cause2 not in self.causal_links:
            return

        combined = self.causal_links[cause1]
        for effect, link in self.causal_links[cause2].items():
            if effect in combined:
                combined[effect].strength = max(
                    combined[effect].strength, link.strength
                )
                combined[effect].evidence_count += link.evidence_count
                combined[effect].interventional_count += link.interventional_count
            else:
                combined[effect] = link

        del self.causal_links[cause2]
        # Update DAG
        if cause2 in self.causal_dag:
            self.causal_dag[cause1].update(self.causal_dag[cause2])
            del self.causal_dag[cause2]
        self.clear_interventional_cache()

    # ------------------------------------------------------------------
    # Tier 3: Causal Abstraction & Transfer
    # ------------------------------------------------------------------

    def abstract_subgraph(self, causes: list[str]) -> dict[str, Any]:
        """Abstract a set of causes into a higher-level causal schema.

        Returns a dict with abstract_nodes and abstract_edges.
        """
        abstract_nodes = set()
        abstract_edges = []
        for cause in causes:
            if cause in self.causal_dag:
                abstract_nodes.add(cause)
                for effect in self.causal_dag[cause]:
                    if effect in causes or any(
                        effect in self.causal_dag.get(c, set()) for c in causes
                    ):
                        abstract_nodes.add(effect)
                        link = self.causal_links.get(cause, {}).get(effect)
                        strength = link.strength if link else 0.3
                        abstract_edges.append((cause, effect, strength))
        return {
            "nodes": list(abstract_nodes),
            "edges": abstract_edges,
            "schema_type": self._infer_schema_type(abstract_edges),
        }

    @staticmethod
    def _infer_schema_type(edges: list[tuple[str, str, float]]) -> str:
        """Infer the abstract schema type from edge patterns."""
        causes = {e[0] for e in edges}
        effects = {e[1] for e in edges}
        if "success" in effects and "failure" in effects:
            return "outcome_prediction"
        if any("danger" in e[1] for e in edges):
            return "threat_model"
        if any("safe" in e[1] or "abundance" in e[1] for e in edges):
            return "opportunity_model"
        return "generic_causal"

    def transfer_to_domain(
        self,
        abstract_schema: dict[str, Any],
        target_domain: dict[str, str],
    ) -> list[tuple[str, str, float]]:
        """Transfer an abstract causal schema to a novel domain.

        Args:
            abstract_schema: Output of abstract_subgraph().
            target_domain: Mapping from abstract node names to domain-specific names.

        Returns:
            List of (cause, effect, strength) tuples in the target domain.
        """
        transferred = []
        for cause, effect, strength in abstract_schema.get("edges", []):
            mapped_cause = target_domain.get(cause, cause)
            mapped_effect = target_domain.get(effect, effect)
            transferred.append((mapped_cause, mapped_effect, strength))
            # Seed the engine with transferred knowledge at reduced strength
            self.observe(mapped_cause, mapped_effect)
            if (
                mapped_cause in self.causal_links
                and mapped_effect in self.causal_links[mapped_cause]
            ):
                self.causal_links[mapped_cause][mapped_effect].strength = strength * 0.7
        return transferred

    def find_analogous_causes(
        self, effect: str, similarity_threshold: float = 0.3
    ) -> list[tuple[str, float]]:
        """Find causes in other domains that are analogous to the given effect.

        Uses structural similarity: causes that produce structurally similar
        effects (e.g., both lead to "success_X" and "failure_X" patterns).
        """
        target_structure = set()
        if effect in self.causal_dag:
            target_structure = set(self.causal_dag[effect])

        analogies = []
        for cause, effects in self.causal_dag.items():
            if cause == effect:
                continue
            # Jaccard similarity of downstream effects
            union = target_structure | effects
            intersection = target_structure & effects
            sim = len(intersection) / len(union) if union else 0.0
            if sim >= similarity_threshold:
                # Average strength of shared links
                shared_strengths = [
                    self.causal_links[cause].get(e).strength
                    for e in intersection
                    if cause in self.causal_links
                    and e in self.causal_links[cause]
                    and self.causal_links[cause].get(e)
                ]
                avg_strength = (
                    sum(shared_strengths) / len(shared_strengths)
                    if shared_strengths
                    else 0.0
                )
                analogies.append((cause, avg_strength * sim))

        analogies.sort(key=lambda x: x[1], reverse=True)
        return analogies[:5]
