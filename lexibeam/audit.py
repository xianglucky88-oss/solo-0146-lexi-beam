from .costs import cost_sum
from .observation import freeze_frame


def replay(grammar, observations, transcript):
    frames = tuple(freeze_frame(frame) for frame in observations)
    current, index, cost = grammar.start, 0, 0.0
    words, align = [], []
    for position, number in transcript.steps:
        if type(number) is not int or not 0 <= number < len(grammar.arcs):
            raise ValueError('trace contains an unknown arc')
        arc = grammar.arcs[number]
        if arc.source != current:
            raise ValueError('trace crosses disconnected states')
        sound = 0.0
        if arc.token is None:
            if position != index - 1:
                raise ValueError('silent arc position disagrees with the path')
        else:
            if position != index or index >= len(frames) or arc.token not in frames[index]:
                raise ValueError('trace disagrees with provided frame costs')
            sound = frames[index][arc.token]
            index += 1
        if arc.emit is not None:
            words.append(arc.emit)
            align.append(position)
        current = arc.target
        cost = cost_sum(cost, arc.cost, sound)
    if index != len(frames) or current not in grammar.finals:
        raise ValueError('trace does not consume all frames and finish legally')
    return (tuple(words), cost_sum(cost, grammar.finals[current]), current, tuple(align)) == (
        transcript.words, transcript.cost, transcript.state, transcript.alignment,
    )
