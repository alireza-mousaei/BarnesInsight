"""Optional review-video effects driven by the saved, scored visit timeline."""
import math

import cv2
import numpy as np

from trajectory_plot import error_events_from_timeline


_INK = (45, 26, 17)
_PAPER = ((115, 80, 255), (80, 224, 255), (196, 212, 21),
          (245, 93, 163), (249, 133, 44), (59, 143, 255))
_POPUP_SECONDS = 1.2
_PARTY_SECONDS = 2.1


def _point(xy):
    return tuple(np.rint(xy).astype(int))


def _ease(t):
    t = min(1., max(0., t))
    return t * t * (3 - 2 * t)


def _star(image, center, radius, color):
    points = np.array([(0, -1), (.2, -.2), (1, 0), (.2, .2),
                       (0, 1), (-.2, .2), (-1, 0), (-.2, -.2)])
    cv2.fillPoly(image, [np.rint(center + radius * points).astype(np.int32)], color, cv2.LINE_AA)


def _popup(image, anchor, scale, age, color):
    """Grow, float away from the contact point, then fade into the current frame."""
    h, w = image.shape[:2]
    t = age / _POPUP_SECONDS
    drift = t * (2 - t)
    dx = 1 if anchor[0] < w / 2 else -1
    dy = -1 if anchor[1] > 235 * scale else 1
    p = anchor + scale * np.array([dx * (46 + 50 * drift), dy * (89 + 100 * drift)])
    radius = max(1, round(66 * scale))
    p = np.clip(p, radius, (w - radius, h - radius))
    x, y = _point(p)
    tile = image[y - radius:y + radius, x - radius:x + radius]
    before = tile.copy()
    center = np.array([radius, radius])
    size = .7 * scale * (.53 + .47 * _ease(t / .13) + .09 * math.sin(t * 21) * math.exp(-3 * t))
    # A two-tone outline keeps the sign legible on light and dark mazes.
    font = cv2.FONT_HERSHEY_DUPLEX
    weight = max(1, round(4 * size))
    (tw, th), _ = cv2.getTextSize("+1", font, size * 1.8, weight)
    origin = (radius - tw // 2, radius + th // 2)
    outline = max(1, round(6 * size))
    cv2.putText(tile, "+1", origin, font, size * 1.8, _INK, weight + outline, cv2.LINE_AA)
    cv2.putText(tile, "+1", origin, font, size * 1.8, color, weight, cv2.LINE_AA)
    if t < .6:
        for x, y in ((-46, -14), (43, 12), (28, -28), (-30, 23)):
            _star(tile, center + size * np.array([x, y]), 7 * size * math.sin(math.pi * t / .6), color)
    fade = _ease((t - .72) / .28)
    cv2.addWeighted(tile, 1 - fade, before, fade, 0, dst=tile)


def _particles():
    """Repeatable confetti trajectories without modifying the scoring RNG."""
    rng = np.random.default_rng(718)
    for i in range(72):
        angle = rng.uniform(-1.45, .15)
        velocity = rng.uniform(185, 375) * np.array([math.cos(angle), math.sin(angle)])
        yield velocity, rng.uniform(0, .16), rng.uniform(0, 2 * math.pi), _PAPER[i % len(_PAPER)]


_CONFETTI = tuple(_particles())


def _party(image, anchor, scale, age):
    """Point the popper into the frame. Confetti always falls toward the bottom."""
    h, w = image.shape[:2]
    direction = np.array([1 if anchor[0] < w / 2 else -1, -1 if anchor[1] < h / 3 else 1])
    mouth = anchor + scale * direction * [110, -74]
    low = np.maximum(0, np.floor(mouth - 410 * scale).astype(int))
    high = np.minimum((w, h), np.ceil(mouth + 410 * scale).astype(int))
    tile = image[low[1]:high[1], low[0]:high[0]]
    mouth -= low
    before = tile.copy() if age > 1.52 else None
    size = scale * (.35 + .65 * _ease(age / .18)) * (1 - _ease((age - 1.08) / .35))
    axis = direction * [.85, -.53]
    across = np.array([-axis[1], axis[0]])

    def cone(x, side):
        return mouth + size * (axis * x + across * side * .38 * (79 + x))

    if size > 0:
        corners = np.rint([cone(-79, 0), cone(0, -1), cone(0, 1)]).astype(np.int32)
        cv2.fillPoly(tile, [corners], (28, 178, 255), cv2.LINE_AA)
        for a, b in ((-66, -58), (-48, -35), (-23, -9)):
            band = [cone(a, -1), cone(a, 1), cone(b, 1), cone(b, -1)]
            cv2.fillPoly(tile, [np.rint(band).astype(np.int32)], _PAPER[0], cv2.LINE_AA)
        cv2.polylines(tile, [corners], True, _INK, max(1, round(3 * size)), cv2.LINE_AA)
        angle = math.degrees(math.atan2(axis[1], axis[0]))
        for axes, color in (((10, 30), _INK), ((6, 26), (93, 52, 127))):
            cv2.ellipse(tile, _point(mouth), _point(np.array(axes) * size), angle, 0, 360, color, -1, cv2.LINE_AA)

    t = age - .18
    if t <= 0:
        return
    if t < .3:
        _star(tile, mouth + 24 * scale * axis, scale * 28 * (1 - t / .3), (216, 251, 255))
    # Short paper streamers unfurl before the individual pieces fall.
    if t < 1.05:
        s = np.linspace(max(0, t - .37), min(t, .68), 48)[:, None]
        for i, angle in enumerate(np.linspace(-1.2, -.05, 4)):
            unit = direction * [math.cos(angle), math.sin(angle)]
            wave = np.sin(37 * s + i) * 8 * [-unit[1], unit[0]]
            ribbon = mouth + scale * (345 * s * unit + wave + s ** 2 * [0, 170])
            points = np.rint(ribbon).astype(np.int32)
            for thickness, paint in ((5, _INK), (3, _PAPER[i])):
                cv2.polylines(tile, [points], False, paint, max(1, round(thickness * scale)), cv2.LINE_AA)
    for i, (velocity, delay, phase, color) in enumerate(_CONFETTI):
        elapsed = t - delay
        if elapsed < 0:
            continue
        displacement = direction * velocity * (1 - math.exp(-.82 * elapsed)) / .82
        position = mouth + scale * (displacement + [0, 163 * elapsed ** 2])
        angle = phase + 7 * elapsed
        extent = 5 * scale * np.array([math.cos(angle), math.sin(angle)])
        if i % 8 == 0:
            _star(tile, position, 10 * scale, _INK)
            _star(tile, position, 7 * scale, color)
        else:
            for thickness, paint in ((6, _INK), (4, color)):
                cv2.line(tile, _point(position - extent), _point(position + extent),
                         paint, max(1, round(scale * thickness)), cv2.LINE_AA)
    if before is not None:
        fade = _ease((age - 1.52) / (_PARTY_SECONDS - 1.52))
        cv2.addWeighted(tile, 1 - fade, before, fade, 0, dst=tile)


class VisitEffects:
    """Trigger each scored visit once and keep its position fixed at onset."""

    def __init__(self, data, timeline, escape_frame, anterior, posterior, colors):
        palette = dict(zip(("reference", "working", "repetitive"), colors))
        # Each scored visit increments one error counter, so each triggers one marker.
        self.events = {f: palette[kind] for f, kind in error_events_from_timeline(timeline)
                       if escape_frame is None or f < escape_frame}
        if escape_frame is not None:
            self.events[escape_frame] = None
        self.anterior = anterior
        self.posterior = posterior
        self.holes = {}
        if "Is_mouse_interacting" in data:
            hits = data.loc[(data.Is_mouse_interacting == 1) & data.Frame.isin(self.events),
                            ["Frame", "Center_X", "Center_Y"]]
            self.holes = {f: (x, y) for f, x, y in hits.itertuples(index=False, name=None)}
        self.active = []

    def draw(self, image, index, seconds):
        h, w = image.shape[:2]
        if index in self.events:
            color = self.events[index]
            for positions in (self.anterior, self.holes, self.posterior):
                point = positions.get(index)
                if point is not None and 0 <= point[0] < w and 0 <= point[1] < h:
                    self.active.append((seconds, np.asarray(point), color))
                    break
        if not self.active:
            return
        scale = min(h, w) / 720
        live = []
        for start, anchor, color in self.active:
            age = seconds - start
            if age >= (_PARTY_SECONDS if color is None else _POPUP_SECONDS):
                continue
            if color is None:
                _party(image, anchor, scale, age)
            else:
                _popup(image, anchor, scale, age, color)
            live.append((start, anchor, color))
        self.active = live
