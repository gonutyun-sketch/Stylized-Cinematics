"""Screen time to motion time for the cut: the swing runs at real speed, then holds two frames on the strike."""
import numpy as np
KEYS = [(0, 2.74), (20, 3.04), (32, 3.245), (34, 3.248), (49, 3.43)]      # frame, motion time
N = KEYS[-1][0] + 1
STRIKE = 32


def cut_time(f):
    return float(np.interp(f, *zip(*KEYS)))
