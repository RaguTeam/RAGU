import json
import math
from abc import ABC, abstractmethod
from tqdm.asyncio import tqdm_asyncio

from ragu.common.base import RaguGenerativeModule
from ragu.common.global_parameters import Settings
from ragu.common.logger import logger
from ragu.common.prompts.entity_alignment import (
    ENTITY_ALIGNMENT_INSTRUCTION,
    EntityDecision,
    EntityDecisionBatch,
)
from ragu.common.prompts.messages import render
from ragu.common.prompts.prompt_storage import require_prompt_schema
from ragu.graph.types import Entity
from ragu.models.decision_client import DecisionClient, DecisionRequest, DecisionResponse
from ragu.models.llm import LLM

__all__ = [
    "EN_FRIDA_INSTRUCTION_TEMPLATE",
    "EntityDecider",
    "EntityDecision",
    "EntityDecisionBatch",
    "FridaEntityDecider",
    "LLMEntityAlignmentDecider",
    "RU_FRIDA_INSTRUCTION_TEMPLATE",
]


class EntityDecider(ABC):
    @abstractmethod
    async def decide(
        self,
        entity: Entity,
        candidates: list[Entity],
    ) -> list[EntityDecision]:
        pass


def _entity_payload(entity: Entity) -> dict[str, str]:
    return {
        "id": entity.id,
        "name": entity.entity_name,
        "type": entity.entity_type,
        "description": entity.description,
    }


RU_FRIDA_INSTRUCTION_TEMPLATE = (
    "Описывает ли «{name}» с описанием «{description}» ту же реальную сущность, "
    "что и source_entity?"
)
EN_FRIDA_INSTRUCTION_TEMPLATE = (
    'Does "{name}" with description "{description}" denote the same real-world '
    "entity as the source entity?"
)
_FRIDA_CALIBRATION_PROBE_NAME = "K7XZQ-Calibration-Probe-0"


def _default_frida_instruction_template() -> str:
    if Settings.language.strip().lower().startswith("ru"):
        return RU_FRIDA_INSTRUCTION_TEMPLATE
    return EN_FRIDA_INSTRUCTION_TEMPLATE


def _parse_noul_probability(response: DecisionResponse, candidate_name: str) -> float:
    answers = response.get("answers")
    if not isinstance(answers, dict):
        raise TypeError("Decision model response must contain answers")
    answer = answers.get("same_entity")
    if not isinstance(answer, dict) or "noul" not in answer:
        raise ValueError(f"Decision model response has no noul answer for {candidate_name}")
    try:
        probability = float(answer["noul"])
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid noul probability for {candidate_name}") from error
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError(f"Invalid noul probability for {candidate_name}")
    return probability


class LLMEntityAlignmentDecider(RaguGenerativeModule, EntityDecider):
    def __init__(self, llm: LLM):
        RaguGenerativeModule.__init__(
            self,
            prompts={"entity_alignment": ENTITY_ALIGNMENT_INSTRUCTION},
        )
        self.llm = llm

    async def decide(
        self,
        entity: Entity,
        candidates: list[Entity],
    ) -> list[EntityDecision]:
        if not candidates:
            return []

        instruction = self.get_prompt("entity_alignment")
        require_prompt_schema(instruction, "entity_alignment", EntityDecisionBatch)
        candidate_data = [_entity_payload(candidate) for candidate in candidates]
        conversation = render(
            instruction.messages,
            entity_id=entity.id,
            entity_name=entity.entity_name,
            entity_type=entity.entity_type,
            entity_description=entity.description,
            candidates_json=json.dumps(candidate_data, ensure_ascii=False, indent=2),
        )[0]
        response = await self.llm.chat_completion(
            conversation=conversation.to_openai(),
            output_schema=EntityDecisionBatch,
        )
        return response.decisions


class FridaEntityDecider(EntityDecider):
    """
    Decide entity identity with FRIDA-Decisions or a compatible model.

    The deployed ``frida_jev`` model does not discriminate candidates sent in
    a single batched request, so each candidate is decided in its own request:
    the state carries only the source entity without its internal ID, the
    candidate name and description are embedded in the ``noul`` question
    instruction, and ``candidate_entities`` stays empty. Candidates with
    probability greater than or equal to ``threshold`` are accepted.

    :param decider_client: HTTP structured decision client.
    :param threshold: Minimum probability of the affirmative answer.
    :param instruction_template: ``noul`` question template with a ``{name}``
        placeholder for the candidate name and an optional ``{description}``
        placeholder for its description. When omitted, the built-in template
        matching ``Settings.language`` is used.
    :param criteria: Optional option-to-description map added to the question.
    """

    def __init__(
        self,
        decider_client: DecisionClient,
        threshold: float = 0.5,
        instruction_template: str | None = None,
        criteria: dict[str, str] | None = None,
    ):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if instruction_template is not None and "{name}" not in instruction_template:
            raise ValueError("instruction_template must contain a {name} placeholder")
        self.decider_client = decider_client
        self.threshold = threshold
        self.instruction_template = instruction_template or _default_frida_instruction_template()
        self.criteria = criteria

    async def decide(
        self,
        entity: Entity,
        candidates: list[Entity],
    ) -> list[EntityDecision]:
        if not candidates:
            return []

        probabilities = await tqdm_asyncio.gather(
            *[self._noul_probability(entity, candidate) for candidate in candidates],
            desc="FRIDA entity alignment",
        )
        return [
            EntityDecision(
                candidate_id=candidate.id,
                same_entity=probability >= self.threshold,
            )
            for candidate, probability in zip(candidates, probabilities)
        ]

    async def calibrate(self, entity: Entity) -> None:
        """
        Verify that the model and instruction template actually discriminate.

        Runs two control probes through the same per-candidate request path as
        :meth:`decide`: an identical copy of ``entity`` must score at or
        above ``threshold`` and an unrelated probe name must score below it.

        :param entity: Any entity used as the probe source.
        :raises ValueError: When the probes do not separate around the
            threshold.
        """
        identical = Entity(
            entity_name=entity.entity_name,
            entity_type=entity.entity_type,
            description=entity.description,
            source_chunk_id=list(entity.source_chunk_id),
            documents_id=list(entity.documents_id),
        )
        probe = Entity(
            entity_name=_FRIDA_CALIBRATION_PROBE_NAME,
            entity_type=entity.entity_type,
            description="",
            source_chunk_id=[],
        )

        same_score, different_score = await tqdm_asyncio.gather(
            self._noul_probability(entity, identical),
            self._noul_probability(entity, probe),
            desc="FRIDA decider calibration",
        )
        logger.debug(
            f"FRIDA decider calibration: same={same_score:.3f}, "
            f"different={different_score:.3f}, threshold={self.threshold}"
        )

        problems = []
        if same_score < self.threshold:
            problems.append(
                f"identical candidate scored {same_score:.3f} below threshold {self.threshold}"
            )
        if different_score >= self.threshold:
            problems.append(
                f"unrelated probe scored {different_score:.3f} at or above threshold {self.threshold}"
            )
        if problems:
            raise ValueError(
                "FRIDA decider calibration failed: "
                + "; ".join(problems)
                + f". Check the model and instruction language "
                f"(template: {self.instruction_template!r})"
            )

    async def _noul_probability(self, entity: Entity, candidate: Entity) -> float:
        question = {
            "type": "noul",
            "instructions": self.instruction_template.format(
                name=candidate.entity_name,
                description=candidate.description,
            ),
        }
        if self.criteria:
            question["criteria"] = self.criteria
        request: DecisionRequest = {
            "state": {
                "source_entity": {
                    "name": entity.entity_name,
                    "type": entity.entity_type,
                    "description": entity.description,
                },
                "candidate_entities": [],
            },
            "questions": {"same_entity": question},
        }
        response = await self.decider_client.decide(request)
        return _parse_noul_probability(response, candidate.entity_name)
