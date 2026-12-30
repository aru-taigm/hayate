# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Color ramp -> table of 257 colours (Cycles 5.2 reads the ramp at i/256; checked by compiler/check/node_test.py)."""
import numpy as np

SIZE = 257
S = 0.71      # tension of the cardinal spline
# rows: 1, t, t^2, t^3; columns: the four stops around the segment, from left to right; t runs from the second stop to the third
SPLINE = dict(CARDINAL=np.array([[0, 1, 0, 0], [-S, 0, S, 0], [2*S, S-3, 3-2*S, -S], [-S, 2-S, S-2, S]]),
              B_SPLINE=np.array([[1, 4, 1, 0], [-3, 0, 3, 0], [3, -6, 3, 0], [-1, 3, -3, 1]])/6)


def table(ramp):
    """ramp: {"interpolation", "color_mode", "elements": [[position, [r, g, b, a]], ...]} with ascending positions"""
    stops, kind = ramp['elements'], ramp['interpolation']; color = np.array([c for _, c in stops], float)
    if len(stops) == 1: return list(np.repeat(color, SIZE, 0))
    if ramp.get('color_mode', 'RGB') != 'RGB': raise ValueError(f'color ramp mode {ramp["color_mode"]}')
    if kind not in ('CONSTANT', 'LINEAR', 'EASE', *SPLINE): raise ValueError(f'color ramp interpolation {kind}')
    at = np.array([p for p, _ in stops], float); x = np.arange(SIZE)/(SIZE-1); seg = np.r_[at, np.inf][None] > x[:, None]; seg = seg.argmax(1)      # the first stop behind x, also when key frames have put them out of order
    # the first and the last colour go on to 0 and 1, and once more beyond that for the splines
    left, right = np.r_[0., at][seg], np.r_[at, 1.][seg]; color = np.concatenate([color[:1]]*2+[color]+[color[-1:]]*2); width = right-left
    t = np.where(width > 0, (x-left)/np.where(width > 0, width, 1), np.where(seg < len(at), 1., 0.))[:, None]; a, b = color[seg+1], color[seg+2]
    if kind not in SPLINE: a = np.where(x[:, None] <= at[0], color[0], a); b = np.where(x[:, None] <= at[0], color[0], b)      # several stops on the first position: the first one counts there
    if kind == 'CONSTANT': return list(a)
    if kind in SPLINE:
        t = np.clip(t, 0, 1); w = np.concatenate([t**0, t, t*t, t**3], 1)@SPLINE[kind]
        return list(np.clip(sum(w[:, k:k+1]*color[seg+k] for k in range(4)), 0, 1))
    if kind == 'EASE': t = t*t*(3-2*t)
    return list(a+(b-a)*t)
