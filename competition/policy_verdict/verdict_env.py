"""The `policy_verdict` Halo environment: one turn, no tools. The row's rendered policy is the system message (the
harmony template writes it as the developer message), its content the user message, and the episode grades the
final-channel verdict against the gold one. Importing the module registers the name."""

from __future__ import annotations

from typing import Any

from verdict import grade

from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.definitions import NativeToolRegistry


class PolicyVerdictEnvironment(NativeToolUseEnvironment):
    """A closed tool registry, so a cut or empty turn gets the tool-less nudges; one turn, so neither is retried and
    the first answer is the one graded."""

    DEFAULT_MAX_TURNS = 1
    requires_answer = True

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(tool_registry=NativeToolRegistry(), **kwargs)

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        context = context or {}
        if not context.get("policy"):
            raise ValueError("a policy_verdict row needs its rendered policy: pass --context_fields policy ...")
        trajectory = self._init_trajectory(prompt, context, system_prompt=context["policy"])
        trajectory.info["gold_violation"] = int(context[ANSWER_KEY])
        trajectory.info["gold_rules"] = list(context.get("violated_rules") or [])
        return trajectory

    def _scoring_reference(self, trajectory: Trajectory) -> Any:
        return {"violation": trajectory.info["gold_violation"], "violated_rules": trajectory.info["gold_rules"]}

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        """1 when the verdict parses and its label matches gold; the rule-level grade goes in `info` for the
        metrics."""
        answer = trajectory.info.get("final_response") if trajectory.info.get(COMPLETED_KEY) else None
        g = grade(answer, trajectory.info["gold_violation"], trajectory.info["gold_rules"])
        trajectory.info["verdict"] = {
            "parsed": g.parsed,
            "error": g.error,
            "label_correct": g.label_correct,
            "rules_exact": g.rules_exact,
            "rule_f1": g.rule_f1,
            "violation": g.predicted.violation if g.predicted else None,
            "violated_rules": sorted(g.predicted.violated_rules, key=lambda r: int(r[1:])) if g.predicted else None,
        }
        return EpisodeGrade(1.0 if g.parsed and g.label_correct else 0.0)


register_environment("policy_verdict", lambda env_config: PolicyVerdictEnvironment(**env_config))
