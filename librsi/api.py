"""Public plugin contract. Importing it does not load models or the legacy runtime."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import copy


@dataclass(frozen=True)
class Availability:
    available: bool
    reason: str = 'ready'
    metadata: dict = field(default_factory=dict)


@dataclass
class OperatorResult:
    candidate: dict | None = None
    metadata: dict = field(default_factory=dict)
    reason: str | None = None


@dataclass
class Context:
    state: dict
    diagnosis: dict
    improve_rows: list
    config: dict
    iteration: int
    seed: int
    workdir: Path
    history: list = field(default_factory=list)
    working_pool: str | None = None
    qualification: dict = field(default_factory=dict)
    model_qualification: dict = field(default_factory=dict)
    # Adapter-only execution bindings. Custom implementations use services.
    _legacy: dict = field(default_factory=dict, repr=False)


class Component:
    version = '1'

    def __init__(self, **params):
        if params:
            raise ValueError(f'Unknown parameters for {type(self).__name__}: {sorted(params)}')
        self._state = {}

    def state_dict(self):
        return copy.deepcopy(self._state)

    def load_state_dict(self, value):
        self._state = copy.deepcopy(value)

    def observe(self, feedback):
        """Update in-memory state only; the framework commits it with the event."""


class Selector(Component):
    def planned_operator(self, context: Context) -> str | None:
        """Optional fixed slot, even if it must decline for unmet prerequisites.

        Returning None preserves availability-based scheduling. This method is
        read-only; a planned but unavailable operator records a declined round
        without running its algorithm or substituting another operator.
        """
        return None

    def select(self, context: Context, available: list[str]) -> str:
        raise NotImplementedError


class Operator(Component):
    kind: str

    def available(self, context: Context) -> Availability:
        return Availability(True)

    def improve(self, context: Context, services: Any) -> OperatorResult:
        raise NotImplementedError

