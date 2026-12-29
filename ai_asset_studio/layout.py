"""Bounding-box shelf packing; positions refer to bottom-center roots."""


def arrange(items, gap=2.0, columns=5, mode="grid"):
    # Items: (identifier, width, depth) in metres.
    if not items:
        return {}
    if mode == "none":
        return {key: (0., 0., 0.) for key, _, _ in items}
    if mode == "x":
        columns = len(items)
    elif mode == "y":
        columns = 1
    columns = max(1, int(columns))
    gap = max(0., float(gap))
    positions = {}
    y = 0.
    for start in range(0, len(items), columns):
        row = items[start:start+columns]
        depth = max(d for _, _, d in row)
        x = 0.
        for key, w, d in row:
            positions[key] = (x + w/2., y + d/2., 0.)
            x += w + gap
        y += depth + gap
    return positions
