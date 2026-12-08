def shared_words(frontier):
    if not frontier.paths:
        return ()
    output = []
    for column in zip(*(item.words for item in frontier.paths)):
        if len(set(column)) > 1:
            break
        output.append(column[0])
    return tuple(output)
