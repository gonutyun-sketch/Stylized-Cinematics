"""The cut list of the animatic. Picture, process view and sound all read it."""
import film_time as ft
FPS = 60
CUTS = [('A1', 0, 83), ('S1', 0, 34), ('CU', 0, 39), ('SD', 59, 141), ('S2', 0, ft.N - 1), ('IM', 0, 10), ('S3', 0, 113), ('B1', 0, 71), ('S4', 0, 131)]
EDIT = [(n, f) for n, a, b in CUTS for f in range(a, b + 1)]
N = len(EDIT)


def at(n, f):
    """Seconds on screen for a frame of a shot."""
    return EDIT.index((n, f)) / FPS
