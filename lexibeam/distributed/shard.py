"""Shard a compiled :class:`~lexibeam.grammar.Grammar` by grammar state.

Ownership rule: a state (and every arc leaving it) belongs to exactly one
worker.  Cross-shard arcs stay inside the *source* shard; their target state is
referred to by its global name and routed by the coordinator through the
:class:`ShardPlan`.  A shard file is therefore self-contained for one worker
and never contains another worker's adjacency lists.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from types import MappingProxyType

from ..arc import Arc
from ..grammar import Grammar
from .spill import dump_record


def stable_owner(state, shard_count):
    """Deterministic hash used when no explicit assignment is provided."""
    digest = 0
    for char in state:
        digest = (digest * 1_000_003) ^ ord(char)
        digest &= 0xFFFF_FFFF
    return digest % shard_count


@dataclass(frozen=True, slots=True)
class ShardPlan:
    """Small, shareable routing table: state name -> owning shard id."""

    owners: MappingProxyType
    shard_count: int

    @classmethod
    def build(cls, grammar, shard_count, assignment=None):
        if type(shard_count) is not int or shard_count < 1:
            raise ValueError('shard_count must be positive')
        if assignment is not None and len(assignment) != shard_count:
            raise ValueError('assignment must list every shard once')
        # Every arc endpoint gets an owner even when it is not on an accepting
        # path; workers then skip those targets exactly like the full decoder.
        all_states = set(grammar.productive)
        for arc in grammar.arcs:
            all_states.add(arc.source)
            all_states.add(arc.target)
        owners = {}
        if assignment is None:
            for state in sorted(all_states):
                owners[state] = stable_owner(state, shard_count)
        else:
            used = set()
            for shard_id, states in enumerate(assignment):
                for state in states:
                    if state in owners:
                        raise ValueError(f'state {state} assigned twice')
                    owners[state] = shard_id
                used.update(states)
            for state in sorted(all_states - used):
                owners[state] = stable_owner(state, shard_count)
        owners = MappingProxyType(owners)
        return cls(owners, shard_count)

    def owner_of(self, state):
        try:
            return self.owners[state]
        except KeyError as exc:
            raise KeyError(f'state {state!r} is not part of the sharded grammar') from exc

    def states_of(self, shard_id):
        return frozenset(state for state, owner in self.owners.items() if owner == shard_id)

    def to_dict(self):
        return {'shard_count': self.shard_count,
                'owners': [{'state': state, 'shard': owner}
                           for state, owner in sorted(self.owners.items())]}

    @classmethod
    def from_dict(cls, payload):
        return cls(MappingProxyType({row['state']: row['shard']
                                     for row in payload['owners']}),
                   payload['shard_count'])


@dataclass(frozen=True, slots=True)
class ShardData:
    """Everything a single worker is ever allowed to see."""

    shard_id: int
    start: str
    finals: MappingProxyType
    silent: MappingProxyType
    labelled: MappingProxyType
    productive: frozenset
    boundary_targets: frozenset
    arcs: tuple
    plan: ShardPlan

    def owns(self, state):
        return self.plan.owner_of(state) == self.shard_id

    def save(self, path):
        payload = {
            'shard_id': self.shard_id,
            'start': self.start,
            'finals': dict(self.finals),
            'productive': sorted(self.productive),
            'boundary_targets': sorted(self.boundary_targets),
            'arcs': [{'id': number, 'arc': _arc_to_dict(arc)}
                     for number, arc in self.arcs],
            'plan': self.plan.to_dict(),
        }
        with open(path, 'w', encoding='utf-8') as handle:
            handle.write(dump_record(payload))
        os.chmod(path, 0o600)
        return path


def _arc_to_dict(arc):
    return {'source': arc.source, 'target': arc.target,
            'token': arc.token, 'emit': arc.emit, 'cost': arc.cost}


def load_shard(path):
    with open(path, encoding='utf-8') as handle:
        payload = json.loads(handle.readline())
    plan = ShardPlan.from_dict(payload['plan'])
    arcs = tuple((row['id'], Arc(**row['arc'])) for row in payload['arcs'])
    silent, labelled = {}, {}
    for number, arc in arcs:
        if arc.token is None:
            silent.setdefault(arc.source, []).append((number, arc))
        else:
            labelled.setdefault(arc.source, {}).setdefault(arc.token, []).append((number, arc))
    return ShardData(
        payload['shard_id'], payload['start'],
        MappingProxyType(payload['finals']),
        MappingProxyType({state: tuple(rows) for state, rows in silent.items()}),
        MappingProxyType({state: MappingProxyType(
            {token: tuple(rows) for token, rows in tokens.items()})
            for state, tokens in labelled.items()}),
        frozenset(payload['productive']),
        frozenset(payload['boundary_targets']),
        tuple(arcs), plan,
    )


def split_grammar(grammar: Grammar, plan: ShardPlan):
    """Return one :class:`ShardData` per shard without copying the full graph.

    Arc global ids (indices into ``grammar.arcs``) are preserved, so alignment
    steps point at the original word graph no matter where they were computed.
    """
    shards = []
    for shard_id in range(plan.shard_count):
        owned = plan.states_of(shard_id)
        arcs = tuple((number, arc) for number, arc in enumerate(grammar.arcs)
                     if arc.source in owned)
        boundaries = frozenset(arc.target for _, arc in arcs
                               if plan.owner_of(arc.target) != shard_id)
        silent, labelled = {}, {}
        for number, arc in arcs:
            if arc.token is None:
                silent.setdefault(arc.source, []).append((number, arc))
            else:
                labelled.setdefault(arc.source, {}).setdefault(arc.token, []).append((number, arc))
        shards.append(ShardData(
            shard_id, grammar.start,
            MappingProxyType(dict(grammar.finals)),
            MappingProxyType({state: tuple(rows) for state, rows in silent.items()}),
            MappingProxyType({state: MappingProxyType(
                {token: tuple(rows) for token, rows in tokens.items()})
                for state, tokens in labelled.items()}),
            grammar.productive & owned, boundaries, arcs, plan,
        ))
    return tuple(shards)


def write_shards(grammar, plan, directory):
    """Split and persist shards into private ``shard-<id>/graph.jsonl`` dirs."""
    os.makedirs(directory, exist_ok=True)
    paths = {}
    for shard in split_grammar(grammar, plan):
        root = os.path.join(directory, f'shard-{shard.shard_id}')
        os.makedirs(root, exist_ok=True)
        os.chmod(root, 0o700)
        path = os.path.join(root, 'graph.jsonl')
        shard.save(path)
        paths[shard.shard_id] = path
    return paths
