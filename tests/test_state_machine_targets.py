"""The state-machine target table and its type name the same targets.

``StateMachineTarget`` (a ``Literal``) types the client's ``target`` parameter,
and ``STATE_MACHINE_TARGETS`` builds the load_state_machine tool's schema enum,
its description and its refusal. mypy checks that every key of the table is a
``StateMachineTarget``, not that every ``StateMachineTarget`` has a key; this
test checks both, so widening the type without the table fails here rather
than at a runner.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import get_args

from qontinui_mcp.client import STATE_MACHINE_TARGETS, StateMachineTarget


def test_the_target_table_holds_exactly_the_typed_targets_and_is_read_only() -> None:
    assert set(get_args(StateMachineTarget)) == set(STATE_MACHINE_TARGETS)
    assert isinstance(STATE_MACHINE_TARGETS, MappingProxyType)
