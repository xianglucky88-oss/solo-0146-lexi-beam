from dataclasses import dataclass
from itertools import islice


@dataclass(frozen=True, slots=True)
class EditLimit:
    frames: int = 128

    def __post_init__(self):
        if type(self.frames) is not int or self.frames < 1:
            raise ValueError('editable frame ceiling must be positive')

    def collect(self, retained, incoming):
        remaining = self.frames - retained
        frames = tuple(islice(incoming, remaining + 1))
        if len(frames) > remaining:
            raise ValueError('editable frame ceiling exceeded; commit an earlier position')
        return frames
