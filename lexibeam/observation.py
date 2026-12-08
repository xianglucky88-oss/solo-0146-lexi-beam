from math import isfinite
from types import MappingProxyType


def freeze_frame(scores):
    checked = {}
    for token, cost in scores.items():
        if not isinstance(token, str) or not token:
            raise ValueError('observation token must be a nonempty string')
        value = float(cost)
        if not isfinite(value) or value < 0:
            raise ValueError('observation costs must be finite and nonnegative')
        checked[token] = value
    return MappingProxyType(checked)
