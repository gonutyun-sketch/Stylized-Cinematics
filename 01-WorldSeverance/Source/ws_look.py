"""Colour direction. WS_LOOK unset = the first neutral study; A = restrained, B = deep blue-grey.

Only sky, haze, fill light and stone carry colour. The figure, the blade and the ink stay neutral.
"""
import os

NAME = os.environ.get('WS_LOOK', '')
LOOKS = {
    '': dict(lo=(.185, .190, .203), hi=(.030, .032, .037), fog=(.155, .160, .172), fill=(.82, .89, 1), fillp=.40,
             stone=(1, 1, 1), floor=(1, 1.005, 1.03), dust=(1, 1.01, 1.04)),
    'A': dict(lo=(.125, .180, .245), hi=(.016, .027, .044), fog=(.100, .148, .205), fill=(.48, .72, 1), fillp=.62,
              stone=(.84, .97, 1.14), floor=(.82, .98, 1.18), dust=(.82, .99, 1.20)),
    'B': dict(lo=(.070, .165, .290), hi=(.007, .021, .052), fog=(.055, .132, .235), fill=(.26, .58, 1), fillp=.95,
              stone=(.68, .94, 1.28), floor=(.64, .95, 1.38), dust=(.64, .97, 1.36)),
}
L = LOOKS[NAME]
