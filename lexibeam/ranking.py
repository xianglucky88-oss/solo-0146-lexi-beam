def rank(item):
    return item.cost, item.words, item.state


def best_by(items, identity, ranking=rank):
    best = {}
    for item in items:
        key = identity(item)
        if key not in best or ranking(item) < ranking(best[key]):
            best[key] = item
    return best
