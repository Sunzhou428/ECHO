"""Select one original-budget consumption group; never advance real request state."""


def consumption_group(request, cached, budget, expanded):
    c = request.num_computed_tokens
    remaining = [
        (i, f)
        for i, f in enumerate(request.mm_features)
        if f.data is not None
        and f.identifier not in cached
        and f.mm_position.offset + f.mm_position.length > c
    ]
    start = c
    if expanded and remaining:
        first = min(f.mm_position.offset for _, f in remaining)
        start = c + max(0, (first - c) // budget) * budget
    end = min(request.num_prompt_tokens, start + budget)
    items = [
        (i, f)
        for i, f in remaining
        if f.mm_position.offset < end
        and f.mm_position.offset + f.mm_position.length > start
    ]
    return start, end, items
