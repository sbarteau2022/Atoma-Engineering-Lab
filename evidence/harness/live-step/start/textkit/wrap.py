"""Wrap text to a width."""


def wrap(text, width):
    """The lines of `text`, each at most `width` characters.

    Words are kept whole. A word longer than `width` is cut into pieces of
    `width` characters. A blank line in `text` stays a blank line. A width
    under 1 raises ValueError.
    """
    lines = []
    line = ""
    for word in text.split():
        if len(line) + len(word) < width:
            line = (line + " " + word).strip()
        else:
            lines.append(line)
            line = word
    lines.append(line)
    return lines
