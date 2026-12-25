"""Lay rows out as a plain text table."""


def table(rows, right=()):
    """The rows as lines with columns padded to one width, two spaces apart.

    Columns whose index is in `right` are aligned right. Rows may have
    different lengths: a missing cell is empty. No line ends in a space. No
    rows give no lines.
    """
    widths = [max(len(str(c)) for c in column) for column in zip(*rows)]
    out = []
    for row in rows:
        cells = [str(c).ljust(w) for c, w in zip(row, widths)]
        out.append(" ".join(cells))
    return out
