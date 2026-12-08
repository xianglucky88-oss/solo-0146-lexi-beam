from .advance import follow


def labelled_children(grammar, frontier, frame, position):
    children = []
    scanned = 0
    for item in frontier:
        indexed = grammar.labelled.get(item.state, {})
        for token in sorted(indexed.keys() & frame.keys()):
            for number, arc in indexed[token]:
                scanned += 1
                if arc.target in grammar.productive:
                    children.append(follow(item, number, arc, position, frame[token]))
    return children, scanned
