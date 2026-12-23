"""Course-only chain with evidence over several frames (no network): registration of consecutive
frames (registration_best) -> multiframe.body_mask.

The registration of each pair is computed once and reused by all the frames of the window, so the
cost per mask is one registration plus one call of body_mask.  The mask of frame t needs the frames
up to t + max(offsets), i.e. a delay of 4 steps."""
from __future__ import annotations

from .multiframe import MultiParams, MultiResult, body_mask
from .registration_best import register_best


def register_sequence(grays, register=None):
    """(Hs, oks, registrations) for consecutive frames.  register(a, b) -> object with .H and .ok."""
    register = register or (lambda a, b: register_best(a, b, lines=False))
    regs = [register(a, b) for a, b in zip(grays[:-1], grays[1:])]
    return [r.H for r in regs], [bool(r.ok) for r in regs], regs


def stream_masks(frames, p: MultiParams | None = None, register=None):
    """frames: iterable of grey images.  Yields (index, MultiResult, registration or None) in order."""
    p = p or MultiParams()
    reach = max(p.offsets) + p.memory
    register = register or (lambda a, b: register_best(a, b, lines=False))
    win, regs, first, nxt = [], [], 0, 0          # win[i] is frame first + i; regs[i]: win[i] -> win[i+1]

    def emit(i):
        r = body_mask(win, [g.H for g in regs], [bool(g.ok) for g in regs], i, p)
        return first + i, r, regs[i] if i < len(regs) else None

    for g in frames:
        if win:
            regs.append(register(win[-1], g))
        win.append(g)
        if first + len(win) - 1 - nxt >= reach:
            yield emit(nxt - first)
            nxt += 1
            while nxt - first > reach:
                win.pop(0); regs.pop(0); first += 1
    while win and nxt - first < len(win):
        yield emit(nxt - first)
        nxt += 1


def mask_at(grays, t: int, p: MultiParams | None = None, register=None) -> MultiResult:
    """Mask of grays[t] from the whole list (one-off use; stream_masks is faster on a video)."""
    Hs, oks, _ = register_sequence(grays, register)
    return body_mask(grays, Hs, oks, t, p)
