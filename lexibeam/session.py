from .beam import Beam
from .commit import seal
from .constraints import PrefixConstraint
from .finalize import n_best
from .limits import EditLimit
from .patch import apply_suffix
from .room import EditWindow
from .status import show
from .step import open_frontier


class Stream:
    def __init__(self, grammar, *, beam=Beam(), prefix=PrefixConstraint(), window=EditLimit()):
        self.grammar = grammar
        self.beam = beam
        self.prefix = prefix
        self.window = window
        self._room = EditWindow((open_frontier(grammar, beam),), ())
        self._committed = ()

    def append(self, frames):
        return self.replace(self._room.last.position, frames)

    def replace(self, from_position, frames):
        _, retained = self._room.through(from_position)
        suffix = self.window.collect(len(retained), frames)
        self._room = apply_suffix(self.grammar, self.beam, self.prefix, self._room, from_position, suffix)
        return self.progress()

    def commit(self, position):
        self._room, self._committed = seal(self._room, position, self._committed)
        return self.progress()

    def progress(self):
        return show(self._room, self._committed)

    def work(self):
        return tuple((state.position, state.work) for state in self._room.states)

    def results(self, k=1):
        return n_best(self.grammar, self._room.last, self.prefix, k)
