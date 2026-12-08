from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PrefixConstraint:
    words: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.words, tuple) or any(not isinstance(word, str) or not word for word in self.words):
            raise ValueError('required output prefix must be a tuple of nonempty labels')

    def compatible(self, words):
        common = min(len(words), len(self.words))
        return words[:common] == self.words[:common]

    def complete(self, words):
        return len(words) >= len(self.words) and self.compatible(words)
