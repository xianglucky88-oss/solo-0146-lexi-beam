from math import isfinite


def cost_sum(*costs):
    result = sum(costs)
    if not isfinite(result):
        raise OverflowError('path cost exceeds floating point range')
    return result
