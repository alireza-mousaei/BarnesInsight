"""Quality notes and warnings for scoring, escape-hole matching and missing positions."""
import warnings

import numpy as np

from project_config import load_default_config, validate_check_fraction


class MissingMouseCoordinatesWarning(UserWarning):
    """Both centroids are unavailable for too long within the trial's interior."""


class TrackingRejected(ValueError):
    """Too much tracking is missing to score the trial, by the project's own limits."""


class AnalysisQualityWarning(UserWarning):
    """Scoring has ambiguous visits, unmarked trials or no usable tracking observations."""


class MissingVideoWarning(UserWarning):
    """A video listed in the project was not found and is skipped."""


class EscapeHoleMatchWarning(AnalysisQualityWarning):
    """Selected escape-hole coordinates are unexpectedly far from the matched hole."""


class TrackingFileWarning(AnalysisQualityWarning):
    """Tracks were joined, detections were left out, or a tracking file has no confidence scores."""


def _check_fraction(value):
    return validate_check_fraction(
        load_default_config()["tracking_check_fraction"] if value is None else value)


def checked_frames(frames, fraction=None):
    """The middle part of a trial's frames, where missing tracking counts.

    The mouse is often out of view at the very start and end. *fraction* is the
    ``tracking_check_fraction`` setting; an equal number of frames is left out
    at each end.
    """
    frames = np.asarray(frames)
    edge = min(int((1 - _check_fraction(fraction)) / 2 * len(frames) + 1e-9), (len(frames) - 1) // 2)
    return frames[edge:len(frames) - edge]


def trial_quality_notes(data, frames, *, ambiguous_frames=(), tracking_check_fraction=None):
    """Describe coverage and frames left unassigned by exclusive hole selection.

    *frames* are the trial's frames, from its marked start to its end. Coverage
    is checked in their middle part (see :func:`checked_frames`). It describes
    usable pairs after centroid reconstruction, not the fraction of
    independently observed DLC points. Missing table rows count.
    """
    fraction = _check_fraction(tracking_check_fraction)
    notes = []
    coordinates = data[["Anterior_X", "Anterior_Y", "Posterior_X", "Posterior_Y"]].to_numpy(dtype=float)
    usable = data.loc[np.isfinite(coordinates).all(axis=1), "Frame"].unique()
    middle = checked_frames(frames, fraction)
    covered = int(np.isin(middle, usable).sum())
    if covered < len(middle):
        notes.append(f"Paired centroid coverage after reconstruction: {covered}/{len(middle)} "
                     f"frames ({100 * covered / len(middle):.1f}%) in the middle "
                     f"{100 * fraction:g}% of the trial. Missing pose is treated as "
                     "no interaction; distance bridges gaps between usable positions.")
    if not len(usable):
        warnings.warn("No usable centroid pairs: zero indices cannot establish inactivity.",
                      AnalysisQualityWarning, stacklevel=2)
    if len(ambiguous_frames):
        note = (f"Ambiguous hole assignment on {len(ambiguous_frames)} scoring frame(s), "
                f"starting at frame {ambiguous_frames[0]}; competing holes have equal angle "
                "and anterior distance, or no usable geometry. No hole was assigned on "
                "these frames. Inspect these visits before interpreting the scores.")
        notes.append(note)
        warnings.warn(note, AnalysisQualityWarning, stacklevel=2)
    return " ".join(notes) or "n/a"


def _tracked(centroids, frames):
    """Whether each frame has its anterior and its posterior centroid, as two arrays."""
    indexed = centroids.set_index("Frame")
    if not indexed.index.is_unique:
        raise ValueError("Centroid frame numbers must be unique")
    coordinates = indexed.reindex(frames)
    return tuple(np.isfinite(coordinates[[f"{end}_X", f"{end}_Y"]].to_numpy(dtype=float)).all(axis=1)
                 for end in ("Anterior", "Posterior"))


def _gaps(missing, frames, end_frame, timing):
    """Runs of missing frames as (first frame, last frame, seconds).

    A missing frame occupies time until the next frame of the trial.
    """
    changes = np.diff(np.r_[False, missing, False].astype(int))
    for first, stop in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
        first_frame, last_frame = int(frames[first]), int(frames[stop - 1])
        yield first_frame, last_frame, timing.elapsed(first_frame, min(last_frame + 1, end_frame))


def _longer(duration, limit):
    return duration > limit and not np.isclose(duration, limit, rtol=1e-12, atol=0)


def warn_missing_mouse_coordinates(centroids, start_frame, end_frame, *, timing,
                                   max_seconds=None, tracking_check_fraction=None):
    """Warn if neither centroid is known for longer than *max_seconds*.

    *max_seconds* is the ``tracking_gap_warning_seconds`` setting. Only the
    middle of the trial is checked (see :func:`checked_frames`), and the frames
    at the edges are removed before gaps are measured. Missing rows count as
    unknown positions. Durations use recorded times in variable mode and the
    configured clock in constant mode. One summary warning is emitted, without
    modifying the data.
    """
    start_frame, end_frame = int(start_frame), int(end_frame)
    if end_frame <= start_frame:
        return
    if max_seconds is None:
        max_seconds = load_default_config()["tracking_gap_warning_seconds"]
    fraction = _check_fraction(tracking_check_fraction)
    frames = checked_frames(np.arange(start_frame, end_frame + 1), fraction)
    anterior, posterior = _tracked(centroids, frames)
    long_runs = [gap for gap in _gaps(~anterior & ~posterior, frames, end_frame, timing)
                 if _longer(gap[2], max_seconds)]
    if long_runs:
        examples = "; ".join(f"frames {first}–{last} ({duration:.2f} s)"
                             for first, last, duration in long_runs[:5])
        warnings.warn(
            f"Both mouse centroids are unknown for longer than {max_seconds:g} seconds in "
            f"{len(long_runs)} interval(s) within the middle {100 * fraction:g}% of the trial: {examples}.",
            MissingMouseCoordinatesWarning, stacklevel=2,
        )


def reject_poor_tracking(centroids, start_frame, end_frame, *, timing, max_gap_seconds=None,
                         max_missing_orientation=None, tracking_check_fraction=None):
    """Raise :class:`TrackingRejected` if a trial misses more tracking than the project allows.

    *max_gap_seconds* is the ``tracking_gap_rejection_seconds`` setting: the longest
    time in a row without either centroid. *max_missing_orientation* is the
    largest fraction of frames without both centroids, whose orientation is
    unknown. ``None`` turns a limit off. Both look at the middle of the trial
    (see :func:`checked_frames`), after missing centroids were rebuilt.
    """
    if max_gap_seconds is None and max_missing_orientation is None:
        return
    start_frame, end_frame = int(start_frame), int(end_frame)
    fraction = _check_fraction(tracking_check_fraction)
    frames = checked_frames(np.arange(start_frame, end_frame + 1), fraction)
    anterior, posterior = _tracked(centroids, frames)
    problems = []
    if max_gap_seconds is not None:
        gaps = list(_gaps(~anterior & ~posterior, frames, end_frame, timing))
        first, last, seconds = max(gaps, key=lambda gap: gap[2], default=(0, 0, 0.0))
        if _longer(seconds, max_gap_seconds):
            problems.append(f"both centroids are missing for {seconds:.2f} s in frames {first}–{last} "
                            f"(tracking_gap_rejection_seconds is {max_gap_seconds:g})")
    if max_missing_orientation is not None:
        missing = int((~(anterior & posterior)).sum())
        share = missing / len(frames)
        if _longer(share, max_missing_orientation):
            problems.append(f"{missing} of {len(frames)} frames ({100 * share:.1f}%) lack one or both centroids "
                            f"(max_missing_orientation is {max_missing_orientation:g})")
    if problems:
        raise TrackingRejected(
            f"Trial not scored, too much tracking is missing in its middle {100 * fraction:g}%: "
            f"{'; '.join(problems)}."
        )
