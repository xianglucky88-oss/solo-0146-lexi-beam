from dataclasses import dataclass

from .frontier import FrameState


@dataclass(frozen=True, slots=True)
class EditWindow:
    states: tuple[FrameState, ...]
    frames: tuple

    @property
    def first(self):
        return self.states[0].position

    @property
    def last(self):
        return self.states[-1]

    def through(self, position):
        if type(position) is not int or not self.first <= position <= self.last.position:
            raise ValueError('revision starts outside the editable frame range')
        offset = position - self.first
        return self.states[:offset + 1], self.frames[:offset]

    def trim(self, position):
        offset = position - self.first
        return EditWindow(self.states[offset:], self.frames[offset:])
