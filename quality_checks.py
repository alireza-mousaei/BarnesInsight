"""Quality notes and warnings for scoring, escape-hole matching and missing positions."""
import warnings

import numpy as np


class MissingMouseCoordinatesWarning(UserWarning):
    """Both centroids are unavailable for too long within the trial's interior."""


class AnalysisQualityWarning(UserWarning):
    """Scoring has ambiguous visits, unmarked trials or no usable tracking observations."""


class MissingVideoWarning(UserWarning):
    """A video listed in the project was not found and is skipped."""


class EscapeHoleMatchWarning(AnalysisQualityWarning):
    """Selected escape-hole coordinates are unexpectedly far from the matched hole."""


# Share of a trial's frames, around its middle, that the coverage note looks at.
# The mouse is often out of view at the very start and end.
COVERAGE_SHARE = 0.95


def trial_quality_notes(data, frames, *, ambiguous_frames=()):
    """Describe coverage and frames left unassigned by exclusive hole selection.

    *frames* are the trial's frames, from its marked start to its end. Coverage
    is checked in the middle 95% of them. It describes usable pairs after
    centroid reconstruction, not the fraction of independently observed DLC
    points. Missing table rows count.
    """
    notes = []
    coordinates = data[["Anterior_X", "Anterior_Y", "Posterior_X", "Posterior_Y"]].to_numpy(dtype=float)
    usable = data.loc[np.isfinite(coordinates).all(axis=1), "Frame"].unique()
    edge = int((1 - COVERAGE_SHARE) / 2 * len(frames))
    middle = np.asarray(frames)[edge:len(frames) - edge]
    covered = int(np.isin(middle, usable).sum())
    if covered < len(middle):
        notes.append(f"Paired centroid coverage after reconstruction: {covered}/{len(middle)} "
                     f"frames ({100 * covered / len(middle):.1f}%) in the middle "
                     f"{COVERAGE_SHARE:.0%} of the trial. Missing pose is treated as "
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


def warn_missing_mouse_coordinates(centroids, start_frame, end_frame, *, timing):
    """Warn for >2 s with neither centroid known, excluding the first/last 5%.

    Margins use original frame numbers, as specified by the selected trial.
    Missing rows count as unknown positions. Durations use recorded times in
    variable mode and the configured clock in constant mode. A missing frame
    occupies time until the next frame; edge margins are removed before runs
    are measured. One summary warning is emitted, without modifying the data.
    """
    start_frame, end_frame = int(start_frame), int(end_frame)
    if end_frame <= start_frame:
        return
    frames = np.arange(start_frame, end_frame + 1)
    indexed = centroids.set_index("Frame")
    if not indexed.index.is_unique:
        raise ValueError("Centroid frame numbers must be unique")
    coordinates = indexed.reindex(frames)
    anterior = coordinates[["Anterior_X", "Anterior_Y"]].to_numpy(dtype=float)
    posterior = coordinates[["Posterior_X", "Posterior_Y"]].to_numpy(dtype=float)
    unknown = ~np.isfinite(anterior).all(axis=1) & ~np.isfinite(posterior).all(axis=1)
    margin = .05 * (end_frame - start_frame)
    unknown &= (frames >= start_frame + margin) & (frames <= end_frame - margin)
    changes = np.diff(np.r_[False, unknown, False].astype(int))
    starts, stops = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
    long_runs = []
    for first, stop in zip(starts, stops):
        first_frame, last_frame = int(frames[first]), int(frames[stop - 1])
        after_frame = min(last_frame + 1, end_frame)
        duration = timing.elapsed(first_frame, after_frame)
        if duration > 2 and not np.isclose(duration, 2, rtol=1e-12, atol=0):
            long_runs.append((first_frame, last_frame, duration))
    if long_runs:
        examples = "; ".join(f"frames {first}–{last} ({duration:.2f} s)"
                             for first, last, duration in long_runs[:5])
        warnings.warn(
            f"Both mouse centroids are unknown for longer than 2 seconds in "
            f"{len(long_runs)} interval(s) within the trial's central 90%: {examples}. "
            "The first and last 5% of trial frames are excluded from this check.",
            MissingMouseCoordinatesWarning, stacklevel=2,
        )
