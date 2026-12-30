"""Read tracking files: DeepLabCut's directly, other software's through movement.

:mod:`dlc_processing` reads DeepLabCut's CSV and H5 files, and other files in
their layout, such as Lightning Pose's CSV. All other files are read with
movement (https://movement.neuroinformatics.dev), which is imported only when
one is opened. DeepLabCut files do not go through movement because it renumbers
their rows from 0, and BarnesInsight needs the original frame numbers.

Every file becomes the same table: one row per video frame, and the columns
``part``, ``part.1`` and ``part.2`` for each body part's x, y and confidence.
"""
import csv
import itertools
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from dlc_processing import load_dlc_data, resolve_dlc_file
from quality_checks import TrackingFileWarning

DLC_SUFFIXES = (".csv", ".h5", ".hdf5")
# In the order they are looked for when a video has several files of the same name.
TRACKING_SUFFIXES = (*DLC_SUFFIXES, ".slp", ".nwb", ".json")
# What movement reads each ending as. It tells CSV files apart by their columns.
MOVEMENT_FORMATS = {".csv": "auto", ".h5": "SLEAP", ".slp": "SLEAP", ".nwb": "NWB", ".json": "COCO"}
# Confidence can slightly exceed 1 (SLEAP reports peak heights); far above 1 it is on another scale.
MAX_CONFIDENCE = 2


class TrackingFileError(ValueError):
    """A tracking file that cannot be read, or cannot be scored."""


def is_dlc_file(path):
    """Whether a file has DeepLabCut's layout.

    An H5 file that cannot be opened counts as DeepLabCut's, whose reader then
    says what is wrong with it.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with open(path, newline="", encoding="utf-8-sig", errors="replace") as stream:
            rows = list(itertools.islice(csv.reader(stream), 4))
        # The third header row names the coordinates, or the fourth when there are several animals.
        return any({"x", "y"}.issubset(row[1:]) for row in rows[2:])
    if suffix in DLC_SUFFIXES:
        try:
            with pd.HDFStore(path, mode="r") as store:
                return bool(store.keys())  # DeepLabCut saves a pandas table; SLEAP does not.
        except (ImportError, OSError, RuntimeError):
            return True
    return False


def resolve_tracking_file(path):
    """The file to read for the path given by the user.

    This is *path* itself, except that DeepLabCut's CSV is preferred to the H5
    file of the same name (see :func:`dlc_processing.resolve_dlc_file`).
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in TRACKING_SUFFIXES:
        raise TrackingFileError(
            f"{path.name} is not a supported tracking file: its name must end in {', '.join(TRACKING_SUFFIXES)}"
        )
    if suffix not in DLC_SUFFIXES or (suffix != ".csv" and path.is_file() and not is_dlc_file(path)):
        return path
    return resolve_dlc_file(path)


def find_tracking_file(folder, name):
    """The tracking file called *name* in *folder*, whatever its ending.

    The first ending in ``TRACKING_SUFFIXES`` that exists is used. Without any
    such file, the result is the path of the missing CSV.
    """
    expected = Path(folder) / f"{name}.csv"
    found = resolve_dlc_file(expected)
    if found.is_file():
        return found
    others = (expected.with_suffix(ending) for suffix in TRACKING_SUFFIXES if suffix not in DLC_SUFFIXES
              for ending in (suffix, suffix.upper()))
    return next((path for path in others if path.is_file()), expected)


def load_tracking_data(path, bodyparts, *, start_frame, end_frame, total_frames):
    """Read one animal's tracking from a file of any supported software.

    Returns the table described at the top of this module and a dictionary that
    says how the file was read, for the run report. Gives a
    :class:`~quality_checks.TrackingFileWarning` when tracks were joined,
    detections were skipped or the file has no confidence scores, and raises
    :class:`TrackingFileError` for a file from other software that cannot be
    scored.
    """
    path = resolve_tracking_file(path)
    if is_dlc_file(path):
        table = load_dlc_data(path, bodyparts, start_frame=start_frame, end_frame=end_frame,
                              total_frames=total_frames)
        return table, {"format": "DeepLabCut layout", "reader": "BarnesInsight"}
    dataset, reader = _read_with_movement(path, total_frames)
    table, details = _tracking_table(path, dataset, bodyparts, start_frame=start_frame,
                                     end_frame=end_frame, total_frames=total_frames)
    return table, {"format": MOVEMENT_FORMATS[path.suffix], "reader": reader,
                   "source_software": dataset.attrs.get("source_software")} | details


def _import_movement(path):
    """Import movement without its side effect of sending all Python warnings to its own log."""
    try:
        with warnings.catch_warnings():  # Restores warnings.showwarning, which movement replaces.
            warnings.simplefilter("ignore")
            import movement
            from movement.io import load, load_poses
    except ImportError as exc:
        raise ImportError(
            f"{path.name} is not in DeepLabCut's layout, and reading other software's files needs the movement "
            f"package ({exc}). Install the toolkit's requirements again: "
            "python -m pip install --only-binary=:all: -r requirements.txt"
        ) from exc
    return movement, load, load_poses


def _read_with_movement(path, total_frames):
    """Return movement's dataset, with its time axis in video frames, and movement's version."""
    file_format = MOVEMENT_FORMATS.get(path.suffix)
    if file_format is None:
        ending = ".h5" if path.suffix.lower() == ".hdf5" else path.suffix.lower()
        raise TrackingFileError(f"{path.name} is not a DeepLabCut file. Rename it to end in {ending}: "
                                "movement, which reads other software's files, expects that ending")
    movement, load, load_poses = _import_movement(path)
    try:
        if file_format == "NWB":
            dataset = _read_nwb(path, load_poses, total_frames)
        elif file_format == "COCO":  # By default, the first image listed would become frame 0.
            dataset = load.load_dataset(path, file_format, use_frame_numbers_from_file=True)
        elif path.suffix == ".slp":
            instances = _count_instances(path)
            dataset = load.load_dataset(path, file_format)
            dataset = dataset.assign(instances=("time", [instances[frame] for frame in dataset["time"].values]))
        else:
            dataset = load.load_dataset(path, file_format)
    except TrackingFileError:
        raise
    except Exception as exc:  # A damaged or unexpected file can fail anywhere inside the reader.
        if file_format == "auto":
            raise TrackingFileError(
                f"{path.name} is not a tracking CSV that can be read. DeepLabCut and Lightning Pose CSV files "
                "start with the rows scorer, bodyparts and coords. SLEAP tracking is read from its analysis "
                ".h5 or .slp file, not from its CSV export."
            ) from exc
        raise TrackingFileError(f"{path.name} could not be read in the {file_format} format: "
                                f"{type(exc).__name__}: {exc}") from exc
    return dataset, f"movement {movement.__version__}"


def _count_instances(path):
    """Count the animals on each frame of a SLEAP project.

    movement leaves some out without a warning. It reads one instance per track
    and frame, or one per frame when there are no tracks. When there are, it
    skips instances without one. It also reads only the first video.
    """
    from sleap_io import load_slp

    labels = load_slp(str(path), open_videos=False)
    if not labels.labeled_frames:
        raise TrackingFileError(f"{path.name} has no tracked body parts")
    if len(labels.videos) > 1:
        raise TrackingFileError(f"{path.name} holds {len(labels.videos)} videos, so it is not clear which one to "
                                "use. Export an analysis file (.h5) for each video from SLEAP instead")
    if len({tuple(skeleton.node_names) for skeleton in labels.skeletons}) > 1:
        raise TrackingFileError(f"{path.name} holds skeletons with different body parts; it must have one")
    counts = Counter()
    for frame in labels.labeled_frames:
        predicted, placed = (
            Counter(instance.track for instance in instances if np.isfinite(instance.numpy()).all(axis=1).any())
            for instances in (frame.predicted_instances, frame.user_instances)
        )
        # An instance placed by hand replaces the predicted one of the same track.
        counts[int(frame.frame_idx)] += sum({**predicted, **placed}.values())
    return counts


def _read_nwb(path, load_poses, total_frames):
    """Read the file's only PoseEstimation object, if each of its rows is one video frame.

    movement numbers the rows from 0 without using their times. Some exports
    leave out the frames in which a body part was not found, separately for
    each body part, so their rows no longer say which frame they belong to.
    """
    import pynwb

    with pynwb.NWBHDF5IO(path, mode="r") as io:
        file = io.read()
        found = [(module, item) for module in file.processing.values()
                 for item in module.data_interfaces.values() if type(item).__name__ == "PoseEstimation"]
        if len(found) != 1:
            raise TrackingFileError(f"{path.name} must hold one PoseEstimation object, for one animal, "
                                    f"but it holds {len(found)}")
        module, pose = found[0]
        rows = {name: len(series.data) for name, series in pose.pose_estimation_series.items()}
        if set(rows.values()) != {total_frames}:
            counts = ", ".join(f"{name}: {count}" for name, count in rows.items()) or "none"
            raise TrackingFileError(
                f"{path.name} must have one row per video frame for every body part ({total_frames}), or its "
                f"rows cannot be matched to frames. Rows found: {counts}. Use the tracking software's own file"
            )
        dataset = load_poses.from_nwb_file(file, processing_module_key=module.name, pose_estimation_key=pose.name)
    if dataset.sizes["time"] != total_frames:
        raise TrackingFileError(f"The body parts in {path.name} have different frame rates")
    return dataset.assign_coords(time=np.arange(total_frames)).assign_attrs(time_unit="frames")


def _tracking_table(path, dataset, bodyparts, *, start_frame, end_frame, total_frames):
    """Turn movement's dataset into one animal's table, with a row for every video frame."""
    if "keypoint" not in dataset.sizes:
        raise TrackingFileError(f"{path.name} holds bounding boxes. BarnesInsight needs body parts, "
                                "to know which way the mouse is facing")
    if dataset.sizes["space"] != 2:
        raise TrackingFileError(f"{path.name} holds 3D positions. BarnesInsight needs 2D positions "
                                "in pixels of the analyzed video")
    if dataset.attrs.get("time_unit") != "frames":
        raise TrackingFileError(f"{path.name} does not number its rows by video frame")
    parts = [str(part) for part in dataset["keypoint"].values]
    missing = sorted(set(bodyparts).difference(parts))
    if missing:
        raise TrackingFileError(
            f"{path.name} has no body part called {', '.join(missing)}. It has: {', '.join(parts)}. "
            "Set anterior_bodyparts and posterior_bodyparts in project_config.yaml to these names"
        )
    names = [part + suffix for part in parts for suffix in ("", ".1", ".2")]
    if len(set(names)) != len(names):
        raise TrackingFileError(f"Body parts in {path.name} must have different names, also after adding .1 or .2")

    position = dataset["position"].transpose("time", "individual", "keypoint", "space")
    confidence = dataset["confidence"].broadcast_like(position.isel(space=0, drop=True))  # COCO: one per animal.
    confidence = confidence.transpose("time", "individual", "keypoint").to_numpy().astype(float)
    position = position.to_numpy().astype(float)
    frames = dataset["time"].to_numpy().astype(np.int64)
    present = np.isfinite(position).all(axis=3).any(axis=2)  # Which animals have a point on each frame.
    animals = present.sum(axis=1)
    if "instances" in dataset:  # Also count the animals that movement left out.
        animals = np.maximum(animals, dataset["instances"].to_numpy())
    if not animals.any():
        raise TrackingFileError(f"{path.name} has no tracked body parts")
    outside = frames[(animals > 0) & ((frames < 0) | (frames >= total_frames))]
    if outside.size:
        raise TrackingFileError(f"{path.name} has tracking for frame {outside[0]}, but the video's frames are "
                                f"0 to {total_frames - 1}. Check that the file belongs to this video")

    # One mouse can be split into several tracks. They are joined unless two share a frame of the trial.
    in_trial = (frames >= start_frame) & (frames <= end_frame)
    shared = frames[in_trial & (animals > 1)]
    if shared.size:
        raise TrackingFileError(
            f"{path.name} has more than one detection on {shared.size} frame(s) of the trial (first: frame "
            f"{shared[0]}), so it is not clear which one is the mouse. Track the video again with at most one "
            "animal per frame, or delete the others"
        )
    tracks = [str(name) for name in dataset["individual"].values[present[in_trial].any(axis=0)]]
    rows, chosen = np.arange(len(frames)), present.argmax(axis=1)
    position, confidence = position[rows, chosen], confidence[rows, chosen]
    position[animals > 1] = np.nan

    tracked = np.isfinite(position).all(axis=2)
    scored = tracked & np.isfinite(confidence)
    highest = confidence[scored].max(initial=0)
    if highest > MAX_CONFIDENCE:
        raise TrackingFileError(f"Confidence scores in {path.name} must be between 0 and 1, "
                                f"but the highest is {highest:g}")
    confidence = np.where(scored, np.minimum(confidence, 1.0), 1.0)  # Points placed by hand have no score.
    position[~tracked] = confidence[~tracked] = np.nan

    if len(tracks) > 1:
        warnings.warn(f"{path.name} has {len(tracks)} tracks, at most one per frame of the trial. They were "
                      f"read as one mouse: {_shorten(tracks)}.", TrackingFileWarning, stacklevel=3)
    skipped = int((in_trial & (animals == 1) & ~present.any(axis=1)).sum())
    if skipped:
        warnings.warn(f"{path.name} has {skipped} frame(s) of the trial where the only instance has no track, "
                      "unlike others in the file. They count as not tracked.", TrackingFileWarning, stacklevel=3)
    if tracked.any() and not scored.any():
        warnings.warn(f"{path.name} has no confidence scores. All its points count as certain, and "
                      "dlc_confidence_cutoff has no effect.", TrackingFileWarning, stacklevel=3)

    values = np.concatenate([position, confidence[:, :, None]], axis=2).reshape(len(frames), -1)
    table = pd.DataFrame(values, index=frames, columns=names).reindex(np.arange(total_frames))
    return table, {"tracks": tracks, "points_without_confidence": int((tracked & ~scored).sum())}


def _shorten(names, limit=5):
    """Join names for a message, leaving out those after the first few."""
    rest = len(names) - limit
    return ", ".join(names[:limit]) + (f" and {rest} more" if rest > 0 else "")
