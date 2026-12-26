"""Read video frames upright, as video players and DeepLabCut show them.

Phones and some cameras store frames sideways or upside down, with metadata
that tells players how to turn them. OpenCV applies that metadata by default,
and DeepLabCut reads videos through OpenCV, so its coordinates belong to the
upright frame. PyAV returns frames as they are stored.

Every part of the toolkit that looks at pixels uses these helpers, so escape
hole clicks, maze fits, DeepLabCut coordinates, frame previews and exported
videos share one coordinate system. Videos without the metadata are unchanged.
"""
import cv2

_TURNS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def open_upright_capture(path):
    """An OpenCV capture whose frames, width and height are upright."""
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return capture


def clockwise_rotation(path) -> int:
    """Clockwise turn (0, 90, 180 or 270 degrees) that makes stored frames upright.

    0 when the file has no rotation metadata, cannot be opened, or asks for an
    angle that is not a quarter turn, which OpenCV does not apply either.
    """
    capture = cv2.VideoCapture(str(path))
    try:
        angle = capture.get(cv2.CAP_PROP_ORIENTATION_META) if capture.isOpened() else 0
    finally:
        capture.release()
    return int(angle) if angle in _TURNS else 0


def upright(image, rotation):
    """Turn a stored frame by ``rotation`` from :func:`clockwise_rotation`."""
    return cv2.rotate(image, _TURNS[rotation]) if rotation else image


def upright_size(width, height, rotation):
    """``(width, height)`` of a stored frame once it is upright."""
    return (height, width) if rotation in (90, 270) else (width, height)
