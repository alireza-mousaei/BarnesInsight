# Usage reference

Settings, output files and behaviour of the analysis workflow. For the usual
steps start with the [README](../README.md); for the Python functions see the
[function reference](function_reference.md); for definitions written for a
manuscript see [METHODS.md](../METHODS.md).

- [Project files](#project-files)
- [Tracking files](#tracking-files)
- [Settings](#settings)
- [The maze plane](#the-maze-plane)
- [Reviewed and approved maze files](#reviewed-and-approved-maze-files)
- [Output files](#output-files)
- [Resuming and collecting results](#resuming-and-collecting-results)
- [Warnings and notes](#warnings-and-notes)
- [Reproducibility reports](#reproducibility-reports)
- [Maze QC images](#maze-qc-images)
- [Escape-hole selection and trial marking](#escape-hole-selection-and-trial-marking)
- [Tuning settings with hand scores](#tuning-settings-with-hand-scores)
- [Review videos](#review-videos)
- [Trajectory figures](#trajectory-figures)

## Project files

A project is a folder holding two files that `workflow.init_project` creates,
and every file the toolkit writes for its videos. The videos can be in the
project folder itself or in any other folders: pass them as
`init_project(PROJECT_DIR, video_folders=[...])`, with `recursive=True` to
include subfolders. Per-video outputs are saved in the project folder under
the video's name, wherever the video is, so every video in a project needs
its own file name, ignoring the extension and letter case (not `trial.mp4` and
`Trial.avi`, even in different folders). A clash is reported when the project
is created or loaded.

- **`project_config.yaml`**: analysis settings. It starts as a commented copy
  of [`default_project_config.yaml`](../default_project_config.yaml); any
  setting missing from it takes the default. A name that is not a setting,
  such as a misspelled one, is ignored with a warning. Saving from Python
  (`save_project_config`) drops the comments and section headings, so edit the
  file by hand where you can.
- **`video_config.csv`**: one row per video with `video` (path),
  `start_frame`, `end_frame`, `escape_box_coordinates` and `dlc_file`. Frame
  numbers count decoded frames from 0 and both ends are included; an
  `end_frame` of 0 means the last frame. `(0, 0)` means no escape hole has been
  selected. Paths can be relative to the project or absolute, including
  Windows paths; `init_project` writes absolute paths. An optional `escaped`
  column records whether the
  mouse entered the escape box (`True`/`False`; `yes`/`no` and `1`/`0` are also
  read, and an empty cell means not recorded). `mark_start_end` adds it the
  first time it saves a choice; files without it are read as before.

**Rotated videos.** Phones and some cameras store frames sideways or upside
down, with metadata that tells players how to turn them. Every step uses the
upright frame, as DeepLabCut does, and exported videos are upright. If other
software tracked such a video, check in a review video that the tracking lies on
the mouse. A maze file fitted for such a video before version 1.0.1 used the
stored frame; the analysis refuses it and asks you to fit that maze again.

**Maze files.** Each video's fitted maze is stored in the project folder as
`<video name>_maze.json` (see [maze registration](maze_registration.md)). A
maze file that an earlier version saved beside the video is copied into the
project folder the first time the project needs it; the original is left in
place.

## Tracking files

Each video needs one tracking file with the body parts of a single mouse. Files
in DeepLabCut's layout are read by BarnesInsight itself. All others are read with
[movement](https://movement.neuroinformatics.dev), which is loaded only for them.

| Software | File | Read by |
| --- | --- | --- |
| DeepLabCut | `.csv`, `.h5` or `.hdf5` | BarnesInsight |
| Lightning Pose | Prediction `.csv`, which has DeepLabCut's layout (not the ensemble output, which has more columns) | BarnesInsight |
| SLEAP | Analysis file (`.h5`) or project with the predictions (`.slp`) | movement |
| Software that exports NWB (ndx-pose) | `.nwb` | movement |
| Software that exports COCO keypoint results | `.json` | movement |

**Names.** The file is expected in the project folder as
`<video name><DLC_suffix>` with one of these endings, unless `dlc_file` gives its
path (a relative path is taken from the project folder). Despite their names,
`DLC_suffix`, `dlc_file`, `dlc_confidence_cutoff` and `move_matching_dlc_files`
apply to all tracking software. A file beside the video is not used. The name must
match exactly, for example:

| Tracking file of `trial1.mp4` | `DLC_suffix` |
| --- | --- |
| `trial1DLC_resnet50_BarnesJan1shuffle1_100000.csv` (DeepLabCut) | `DLC_resnet50_BarnesJan1shuffle1_100000` |
| `trial1.predictions.slp` (SLEAP) | `.predictions` |
| `trial1.mp4.predictions.slp` (other versions of SLEAP) | `.mp4.predictions` |
| `trial1.analysis.h5` (SLEAP) | `.analysis` |

Analysis files exported from SLEAP's menus have the video name at the end, such as
`labels.000_trial1.analysis.h5`. Rename them, or give their paths in `dlc_file`.

If several files share a name, the first of `.csv`, `.h5`, `.hdf5`, `.slp`, `.nwb`
and `.json` is used. If it cannot be read, that is an error; the next one is not
tried. `move_matching_dlc_files(PROJECT_DIR, DLC_DIR, config)` finds matching CSV
files in `DLC_DIR` and its subfolders and moves them into the project folder; pass
`file_type="h5"`, `"slp"`, `"nwb"` or `"json"` to move those files instead.

**DeepLabCut files** must hold one animal and one scorer, with `x`, `y` and
`likelihood` for every body part used and rows numbered by the original video
frame. Rows outside the trial can be missing; rows inside it must be present (they
can be empty).

**Files of other software** must hold 2D body parts in pixels of the analyzed
video. Bounding boxes (such as VIA-tracks) and 3D tracking (such as Anipose) are
refused. Frames and body parts that were not tracked count as missing.

- **One mouse.** If the software broke the mouse's path into several tracks, they
  are joined and a note says so. If any frame of the trial has more than one
  detection, the file is refused, because it is not clear which one is the mouse.
  To avoid this, set the largest number of animals to 1 when tracking (**Max
  Instances** in SLEAP).
- **SLEAP.** A `.slp` file with several videos is refused; export an analysis file
  for each video. For a project without tracks, SLEAP before version 1.6.3 writes
  only one animal per frame to the analysis file, even if it found several.
  BarnesInsight cannot notice this, so check the project in SLEAP or use the
  `.slp` file. SLEAP's CSV export is not read.
- **Confidence.** Points without a score, such as those placed by hand in SLEAP,
  count as certain, and a note says so if the file has no scores at all. SLEAP's
  scores can be slightly above 1 and are then read as 1. The defaults of
  `dlc_confidence_cutoff` and `keypoint_weighting` were chosen for DeepLabCut's
  likelihood; see
  [known limitations](../REPOSITORY_REVIEW.md#confidence-scores-of-other-tracking-software).
- **NWB.** The file must hold one animal and one row per video frame for every body
  part. Some programs leave out the frames in which a body part was not found, so
  that its later positions would be read too early. Such files are refused; use the
  tracking software's own file.
- **COCO.** `image_id` must be the video frame, counted from 0. These files do not
  name the body parts: use `keypoint_0`, `keypoint_1` and so on, in the order of
  your model, in `anterior_bodyparts` and `posterior_bodyparts`.

movement keeps a log of its own in the folder `.movement` in your home folder.

## Settings

All settings of `project_config.yaml`, with their defaults. The tables below are
sorted by topic. The file itself has four sections, sorted by whether you should
change the settings:

1. **Your project**: set these before you analyze. They describe your videos,
   maze and tracking model.
2. **Scoring**: worth adjusting to your videos. They change the scores, so use
   the same values for every group.
3. **Advanced**: best left alone unless something goes wrong, such as poor maze
   fits. They can change the scores.
4. **Warnings and display**: change these freely. They do not change the scores.

### General and timing

| Setting | Default | Meaning |
| --- | --- | --- |
| `project_path` | filled in | The project folder |
| `DLC_suffix` | `""` | Text between the video name and the ending of the [tracking file](#tracking-files), for any software; for DeepLabCut, your model suffix |
| `num_of_holes` | 40 | Holes in the maze; used for fitting and scoring |
| `frame_rate_mode` | `variable` | `variable`: each frame's time is its presentation timestamp in the file; `constant`: frame / `video_fps` |
| `video_fps` | 30 | Frames per second, used only in constant mode (fractions allowed) |
| `max_trial_duration` | 180 | Longest analyzed trial, in seconds after the start frame |
| `mouse_escaped_autocheck_fraction` | 0.9 | When you mark a trial shorter than this fraction of `max_trial_duration`, **Mouse entered the escape box** is ticked for you; 0 never ticks it |
| `physical_maze_diameter` | `null` | Platform diameter in cm; distances and speeds are reported in cm when set |
| `save_all_generated_dataframes` | `false` | Also save `<video>_centroids.csv` |
| `anterior_bodyparts` | `[]` | Head-side body parts; empty means snout, left_ear, right_ear, thorax |
| `posterior_bodyparts` | `[]` | Tail-side body parts; empty means hip, left_hindpaw, right_hindpaw, base_of_tail |

In variable mode the timestamps are read with PyAV from the video's packets
(falling back to decoding, then to FFmpeg's `ffprobe`), relative to the first
frame. Missing, repeated or decreasing timestamps stop the analysis rather than
being replaced by a nominal frame rate. Timestamps are cached in memory and in
`~/.cache/barnesinsight/timing/` (set `BARNESINSIGHT_TIMING_CACHE_DIR` to move
it), and re-read when a video's size or modification time changes. In constant
mode `video_fps` must match the recording. Changing the mode does not change
saved frame numbers; check trial bounds after changing it.

### Pose filtering and centroids

| Setting | Default | Meaning |
| --- | --- | --- |
| `dlc_confidence_cutoff` | 0.20 | Keypoints with lower confidence (DeepLabCut's likelihood) are rejected |
| `maze_buffer_zone` | 0.10 | Keypoints farther than (1 + this) × platform radius from the maze centre are rejected; 0 = the rim, negative values above −1 shrink the area |
| `average_mouse_body_length` | 50 | Body length in maze-plane pixels, the unit for the next two settings |
| `anatomical_coherence_body_lengths` | 1.5 | On frames with ≥ 3 remaining keypoints, reject keypoints farther than this many body lengths from their median; `null` disables |
| `body_length_per_second_threshold` | 10 | Reject a keypoint whose move from its last accepted position implies a faster speed (500 maze-plane px/s by default) |
| `keypoint_weighting` | `double_sigmoid` | How much each accepted keypoint counts in its centroid: `double_sigmoid` or `linear` |
| `centroid_reconstruction_seconds` | 2 | Rebuild a missing centroid from a frame at most this many seconds away; 0 disables |

Filters run in the order of the table, so a keypoint that jumps away from the
body cannot become the reference for the speed filter. The speed filter uses
the project clock, and frames before the trial give it a history. Accepted
keypoints are averaged into an anterior and a posterior centroid, weighted by
their confidence `p`:

```text
double_sigmoid:  f(p) = 0.30 * expit(9 * (p - 0.35)) + 0.70 * expit(50 * (p - 0.75))
                 w(p) = (f(p) - f(0)) / (f(1) - f(0))   for p >= 0.20, otherwise 0
linear:          w(p) = p

centroid = sum(w(p) * xy) / sum(w(p))
```

`expit(x) = 1 / (1 + exp(-x))`. With `double_sigmoid`, the weight rises steeply
around `p` = 0.75: a keypoint at 0.5 counts 23% as much as one at 1, and one at
0.8 already counts 94%. With `linear`, these are 50% and 80%. Raising
`dlc_confidence_cutoff` rejects more points in both cases. Lowering it below 0.20
adds points only with `linear`, because `double_sigmoid` gives them no weight.

When one centroid is missing on a frame, it is rebuilt from the other one with
the anterior-to-posterior vector of the nearest frame where both were observed
(within `centroid_reconstruction_seconds`; the earlier on ties). Rebuilt
centroids are never used to rebuild others, and frames with both centroids
missing stay missing.

### Tracking quality checks

| Setting | Default | Meaning |
| --- | --- | --- |
| `tracking_check_fraction` | 0.95 | Middle part of the trial that these checks look at. 0.95 leaves out the first and last 2.5% of its frames; 1 checks the whole trial |
| `tracking_gap_warning_seconds` | 2 | Warn if both centroids are missing for longer than this in a row; `null` never warns |
| `tracking_gap_rejection_seconds` | `null` | Refuse to score the trial if both centroids are missing for longer than this many seconds in a row; `null` never refuses |
| `max_missing_orientation` | `null` | Refuse to score the trial if more than this fraction of the checked frames (0–1) lacks one or both centroids; `null` never refuses |

The checks run after missing centroids are rebuilt. With one centroid the mouse's
position is known but not its orientation, so the frame counts for
`max_missing_orientation` and not as a gap. `tracking_check_fraction` also sets
where the coverage note in `Notes` looks.

**No trial is refused by default.** To exclude poorly tracked trials, choose the
limits before you look at the results and use the same ones for every group. For
example, this refuses trials with a gap of more than 5 s or without orientation
on more than 20% of the frames:

```yaml
tracking_gap_rejection_seconds: 5
max_missing_orientation: 0.2
```

A refused trial has no scores. Its reason is in the run report and in the `Notes`
column of `all_indices.csv`, and `run_project` goes on with the other videos
(unless you use `stop_on_error=True`). Files from an earlier analysis of that
video stay in the folder, but its old scores are left out of the pooled tables.

### Hole visits

| Setting | Default | Meaning |
| --- | --- | --- |
| `hotspot_radius` | 15 | Visit zone: hole radius plus this, in maze-plane pixels |
| `critical_angle` | 45 | Largest body angle (degrees) that counts as facing the hole |
| `smoothing_window_seconds` | 0.4 | Centred moving-average window applied to each hole's visit trace; 0 disables |
| `max_gap_seconds` | 0.4 | Longest gap within a visit that is filled |
| `min_visit_seconds` | 0.4 | Shortest visit kept |

On each frame, a hole is a candidate when the anterior centroid lies in its
zone and the body angle (between the posterior→anterior and
posterior→hole-centre vectors) is below `critical_angle`. Holes refined as
separate ellipses keep their shape, with the semi-major axis grown by
`hotspot_radius`. Each hole's trace is then smoothed (kept where the window
mean is ≥ 0.5), gaps are filled and short visits removed. If several holes are
still active on one frame, the one with the smaller body angle wins, then the
one with the shorter anterior distance; exact ties leave the frame unassigned
and are reported in `Notes`. Visits shortened below `min_visit_seconds` by this
step are removed without filling gaps again. If this leaves frames with no
hole in the middle of a visit, the visit is rejoined when its hole was still
active on all of those frames, so a neighbor that briefly wins an overlap does
not turn one visit into two. A visit to another hole in between keeps them
apart. The same final visits drive the errors, the `_merged.csv` flags, the
event timeline and the review videos.

### Distances

| Setting | Default | Meaning |
| --- | --- | --- |
| `trajectory_smoothing_seconds` | 0.0 | Optional smoothing of the body path before distance and speed; 0 or `null` disables |

Distance is measured on the midpoint of the two centroids, summing the
straight-line steps between consecutive frames where both centroids exist.
`Distance_traveled_before_escape` stops at the frame where the first
escape-hole visit begins (the whole trial if there is none). `Average_speed`
divides the total distance by the time between the first and last of those
frames. With `physical_maze_diameter` set, one factor converts the whole maze
plane to cm: `physical_maze_diameter / (2 × platform radius in maze-plane
pixels)`; without it, units are maze-plane pixels. If a diameter is set but the
maze radius is unusable, the analysis stops rather than reporting pixels.
Smoothing uses a Savitzky–Golay filter (order ≤ 2) on evenly timed stretches
and local quadratic regression on unevenly timed ones, and never smooths across
tracking gaps.

### Maze registration

Under `maze_registration:`. The [maze registration guide](maze_registration.md)
explains when to change them.

| Setting | Default | Meaning |
| --- | --- | --- |
| `ring_radius` | 0.88 | Hole-ring radius relative to the platform radius (1.0); the starting value when `estimate_ring_radius` is on |
| `hole_radius` | 0.045 | Hole radius relative to the platform radius |
| `estimate_ring_radius` | `true` | Read the ring radius from each video |
| `sensitivity` | 1.0 | Edge and hole detection sensitivity, 0.25–3.0; higher finds fainter features |
| `use_background` | `true` | Fit a background image instead of the first frame |
| `background_method` | `median` | `median` or `mean` of the sampled frames |
| `background_samples` | 25 | Frames sampled for the background (≥ 3) |
| `initial_diameter_px` | `null` | Optional approximate platform diameter in pixels |
| `initial_orientation_deg` | `null` | Optional hint for the rotation of the hole pattern |
| `optimize_template_radii` | `false` | Also fit `ring_radius` and `hole_radius` freely |
| `refine_local` | `true` | Fit hole ellipses and check for [shape and radius outliers](maze_registration.md#how-the-hole-outlines-are-checked) |
| `min_goodness_of_fit` | 90.0 | Quality score (0–100) needed for automatic acceptance |
| `auto_fit_target` | 95.0 | Auto Fit keeps searching for a better fit until it reaches this score, or `min_goodness_of_fit` if that is higher |
| `hole_offset_tolerance` | 0.20 | Largest median distance between fitted and detected holes for automatic acceptance, in hole radii |
| `min_matching_holes_ratio` | 0.60 | Smallest fraction of the maze's holes that must match a detected hole for automatic acceptance |
| `numbering_direction` | `clockwise` | Direction of hole numbers in the image |

`ring_radius + hole_radius` may not exceed 1.08.

Each maze file keeps the acceptance limits and the verdict from when it was
fitted. New limits therefore apply to new fits, and to a saved fit once you
adjust it or fit it again in the review window. There, **Min fit score** starts
from the saved fit's own value.

### Reserved settings

`escape_box_detection_mode: manual` and `escape_box_marker_names: []` are kept
for a planned option to locate the escape box from a DLC landmark. They have no
effect yet: the escape hole is always selected by hand.

## The maze plane

All scoring after maze registration takes place in the **maze plane**: the
video mapped by the fitted homography onto a top-down view of the maze floor.
There the platform and holes are circles and a pixel covers the same distance
anywhere on the maze. The plane is scaled so the platform radius equals the
geometric mean of the rim ellipse's semi-axes in the video, rotated to match
the image at the maze centre and centred on the maze. For an overhead camera,
maze-plane coordinates equal video pixels.

Keypoint filtering, centroids, visit zones, `Body_angle`, distances, speeds and
the escape-hole match all use maze-plane coordinates, so `hotspot_radius` and
`average_mouse_body_length` are maze-plane pixels. On an oblique camera, video
pixels at the near and far edges of the maze can differ in size by 30% or more;
in the maze plane they do not. The values still depend on resolution and zoom,
so check them when your camera setup changes.

Positions and hole geometry in `_merged.csv` are mapped back to video pixels so
they line up with the video; `Body_angle`, `Anterior_dist` and `Posterior_dist`
stay maze-plane measurements. `_centroids.csv` has both. The run report records
the plane (`analysis_parameters.maze_plane`) and the distance calibration
(`analysis_parameters.distance_calibration`).

The homography maps the floor only. Body parts above the floor keep a parallax
offset that grows with camera tilt and body height.

## Reviewed and approved maze files

A maze fit is used automatically when its status is `good` or
`acceptable_needs_review`. Any other fit is used only after a person approves
it in the review window. Both **Save to Detections** and **Save all detections**
ask about each such fit individually. The approval (time, status and score) is stored in the JSON's
`registration_source`. Any later edit clears it. Adjusting a fit by hand does
not count as approval. `run_project` refuses unapproved fits and says why.

`run_project` only reads maze files; it never fits or changes them. A video
without `<video>_maze.json` is listed when the run starts and then fails with
`MissingMazeFileError`, while the other videos are still analyzed.

Maze files saved or approved in the review window are never replaced by
automatic detection: `detect_mazes` keeps them and reports them as reviewed
and refits only the others. Pass `replace_reviewed_maze=True` to refit them as
well. Any replaced maze file is
first copied to `run_reports/maze_backups/<video>_maze.<UTC time>.bak.json`,
and the new file records the backup.

## Output files

Written to the project folder by `run_project`, one set per video:

| File | Contents |
| --- | --- |
| `<video>_merged.csv` | One row per trial frame and hole, plus a `main_maze` row for the rim |
| `<video>_indices.csv` | `metric`, `value` pairs for the measures below |
| `<video>_event_timeline.csv` | `Frame`, `Reference_error`, `Working_error`, `Repetitive_error`: running counts, increasing where a visit starts and frozen after the first escape-hole visit |
| `<video>_centroids.csv` | Optional: `Frame`, centroids in video pixels, and `Anterior_plane_X/Y`, `Posterior_plane_X/Y` in the maze plane |
| `<video>_analysis_state.json` | Completion record used for resuming, with the settings used |

Also in the project folder: `all_indices.csv` (one row per video with
`file_name` and `video_path`), the run reports in `run_reports/`, the maze
QC images in `run_reports/maze_qc/` (see [Maze QC images](#maze-qc-images)),
and backups of replaced maze files in `run_reports/maze_backups/`.
For videos stored outside the project folder, results that an earlier
version saved beside them are not reused: resuming analyzes those videos again
into the project folder.

**`_merged.csv` columns.** Rows are ordered by `Frame`, then hole number, with
`main_maze` last.

| Column | Meaning |
| --- | --- |
| `Frame` | Video frame number |
| `Cluster` | Hole number (0 to N−1) or `main_maze` |
| `Center_X`, `Center_Y`, `Radius` | Hole or rim centre and mean radius, video pixels |
| `Ellipse_radius_1`, `Ellipse_radius_2`, `Ellipse_angle` | The hole or rim ellipse in the video |
| `Anterior_X/Y`, `Posterior_X/Y` | Body centroids, video pixels |
| `Body_angle` | Degrees between the body axis and the direction to the hole (maze plane) |
| `Anterior_dist`, `Posterior_dist` | Centroid-to-hole distances, maze-plane pixels |
| `Is_mouse_interacting` | 1 on frames of a final visit to this hole |
| `Searched` | 1 from the first visit to this hole onward |
| `Is_escape_box` | 1 on the escape hole's rows |
| `Timestamp_seconds`, `Trial_time_seconds` | Time from the first video frame and from the trial start |

**Measures in `_indices.csv` and `all_indices.csv`.**

| Measure | Meaning |
| --- | --- |
| `Experiment_start`, `Experiment_end` | Analyzed frames, after the duration cap |
| `Time_to_find_escape_box` | Seconds from trial start to the start of the first escape-hole visit; `NaN` if none |
| `Time_to_enter_escape_box` | Seconds from start to end frame (the trial duration) |
| `Escaped` | The `escaped` entry of `video_config.csv`: `True` if the mouse entered the escape box at the marked end, `False` if not, `NaN` if not recorded. `False` also when `max_trial_duration` cut the trial before the marked end (a note says so). Use it as the event indicator when treating `Time_to_enter_escape_box` as censored |
| `Reference_error` | Different holes visited before the first escape-hole visit |
| `Working_error` | Non-consecutive revisits to an already visited hole before the first escape-hole visit (excludes repetitive errors) |
| `Repetitive_error` | Back-to-back visits to the same hole before the first escape-hole visit (excluded from working errors) |
| `Time_interacting_with_escape_box` | Summed duration of all escape-hole visits over the trial, in seconds. Each frame lasts until the next frame's timestamp; `NaN` if no trial frame has both centroids |
| `Time_interacting_with_non_escape_holes` | The same for visits to every other hole |
| `First_hole_angle_deviation` | Angle in degrees around the maze centre between the first visited hole and the escape hole, along the shorter arc: 360 / `num_of_holes` per hole position, 0 to 180. 0 if the escape hole was visited first; `NaN` if no hole was visited |
| `Total_distance_traveled`, `Total_distance_unit` | Path length of the body midpoint over the trial |
| `Distance_traveled_before_escape`, `Distance_before_escape_unit` | Path length up to the first escape-hole visit |
| `Average_speed`, `Average_speed_unit` | Total distance divided by the tracked time |
| `Notes` | Data-quality notes; `n/a` when there are none |
| `Maze_registration_status`, `Maze_registration_score`, `Maze_supported_holes` | Assessment of the maze fit |
| `Maze_user_approved`, `Maze_manually_adjusted` | Whether a person approved or adjusted the fit |

When no escape-hole visit is detected, all visits in the trial count towards
the errors. The visit times and the first-hole angle use the same cleaned
visits as the errors, but cover the whole trial, including visits after the
escape hole was found. Measures that cannot be calculated are written as `NaN`.
Calculations use full precision; CSV files are rounded to 2 decimal places for
geometry, positions, angles, distances and speeds, 1 for latencies and visit
times, and 5 for timestamps.

Individual CSV, YAML, JSON and video files are written to a temporary file and
moved into place only when complete, so a failure does not leave a half-written
output.

## Resuming and collecting results

Steps that would replace outputs ask **`Overwrite? [y/N/r]`** once per batch,
or take `on_existing="overwrite"`, `"skip"` or `"resume"`:

| Answer | Effect |
| --- | --- |
| `y` | Redo the step, replacing outputs as each item finishes |
| `N` or Enter | Leave the step unchanged |
| `r` | Keep finished items; do missing, changed or interrupted ones |

Resume works per video. Each analysis writes `_analysis_state.json` last, after
all its outputs, with fingerprints of the settings, the video, pose and maze
files, the analysis code and the outputs. A video is analyzed again when any of
these changed, when an output is missing, or when its last run was interrupted.
`all_indices.csv` is rewritten after every video. Review videos have their own
record (`_annotation_state.json`). Older outputs without a record are checked
for consistency before they are reused; if their settings may differ, choose
`y`.

To rebuild `all_indices.csv` from the per-video files, or to pool several
projects:

```python
workflow.compile_indices_csv(PROJECT_DIR)              # add recursive=True for subfolders
workflow.combine_all_indices_csv(PARENT_DIR)           # writes PARENT_DIR/master_indices.csv
```

`master_indices.csv` identifies videos by full path and records the source
project of each row; a video analyzed in two projects keeps two rows. Neither
function re-runs analysis or changes the source files.

## Warnings and notes

These do not change the data or stop the analysis. They are shown on the
console, and those about a trial's tracking or scoring are also written to
`Notes`.

| Warning | When |
| --- | --- |
| Maze fit status note | The fit's status is not `good`, or it was approved by a person below the threshold |
| `TrackingFileWarning` | A [tracking file](#tracking-files) that is not in DeepLabCut's layout has several tracks that were joined, has detections without a track that were left out, or has no confidence scores |
| `EscapeHoleMatchWarning` | The clicked escape position is farther than `max(2 × hole radius, ½ × closest hole spacing)` from the nearest hole |
| `MissingMouseCoordinatesWarning` | Both centroids are missing for more than `tracking_gap_warning_seconds` (2 s) in a row within the middle 95% of the trial (`tracking_check_fraction`) |
| Coverage note | Some frames in the same middle 95% of the trial, between its marked start and end, lack a usable centroid pair (after reconstruction) |
| Ambiguous assignment note | Frames up to the first escape-hole visit where competing holes tied |
| No trial marked | Neither the start nor the end of the trial was marked: it is scored from the first frame to the last, or up to `max_trial_duration` |
| `MissingVideoWarning` | `run_project` or `annotate_processed_videos` did not find a video file. The video is skipped and recorded as `missing` in the run report |
| `UnknownSettingWarning` | `project_config.yaml` has a name that is not a setting, often a misspelling. The closest setting name is suggested |

A trial with no usable centroid pair at all, a trial beyond your
[tracking limits](#tracking-quality-checks), or a maze file that does not match
the video's size or `num_of_holes`, stops that video's analysis with an error.

## Reproducibility reports

Each `run_project` call writes `run_reports/run_<time>.json` and a readable
`.log`. So does each `annotate_processed_videos` call, with `kind` set to
`annotation` and each video's outcome (completed, reused, skipped or missing).
Analysis reports record:

- the effective settings, the project YAML and `video_config.csv` as read;
- for each video, the tracking and maze files used (with content hashes), how the
  tracking file was read (with movement's version if it was used), trial bounds
  after the cap, timing, maze-fit summary, maze plane, distance calibration,
  output paths, indices and outcome (completed, reused, failed, missing);
- the toolkit version, hashes of the source files, the Git revision if
  available, Python and package versions, operating system and FFmpeg version.

A reused video keeps the parameters recorded when it was analyzed and links to
that run's report. Reports do not copy videos, pose files or the software
environment; archive those separately. The log is appended after each video,
while the JSON is saved at most every 10 s during the run and once at the end,
so a crash can leave the JSON marked `running` with the log further ahead.

`workflow.create_reproducibility_report(PROJECT_DIR)` saves a snapshot of the
current settings and environment without analysis. It cannot describe how
earlier results were produced.

## Maze QC images

Each maze fit has one image, `run_reports/maze_qc/<video>_maze_qc.png`, saved
as soon as the fit is saved: by `detect_mazes` right after it fits each video,
and by the review window each time you save a fit there. A new fit replaces
the video's previous image, so the folder always shows the fit the analysis
will use, and you can check a batch while it runs. Resuming `detect_mazes`
adds images for kept fits that have none.

The image shows the fit drawn at full resolution on the image it was fitted on
(the background just built, or the single frame used). A header gives the
fit's status, score, supported holes and review, the image it was fitted on
and the ring radius. When the escape hole has been selected, the clicked
position is a magenta cross and the hole it is assigned to, the one used for
scoring, is outlined in green; a click that matches no hole is stated in the
header. Images take about 1.5 MB each at 1080p. An image that cannot be saved
only gives a warning. `workflow.save_maze_qc(PROJECT_DIR, video)` redraws one,
for example after selecting the escape hole, rebuilding the background from
the frames recorded in the maze file. `run_project` makes no QC images.

The toolkit version is set in `project_config.TOOLKIT_VERSION` and written to
every JSON the toolkit produces; changing it makes resume redo affected steps.

## Escape-hole selection and trial marking

**Escape hole (`select_escape_boxes`).** Each window shows a random frame.
Click the escape hole; the gamma slider brightens the display without changing
coordinates. **Pick another frame** shows a different frame, closing the window
keeps the saved value and moves to the next video, and **Abort labeling** stops
the batch. The click only needs to land on the hole: it is matched to the
nearest fitted hole during analysis.

**Trial bounds (`mark_start_end`).** The player opens at once. In variable
mode it reads frame times in the background, and **Set Start**, **Set End**,
the frame-step buttons and **Done** are enabled when that finishes (playback
and scrubbing work meanwhile). **−1 Frame**/**+1 Frame** or the arrow keys show
the exact decoded frame with that number, the numbering the analysis uses.
Frames are decoded in the background: the frame number updates on every click,
and when clicks come faster than frames decode only the newest one is shown.
**Set Start**/**Set End** wait until a stepped frame is on screen. If the file
cannot be indexed exactly, previews fall back to OpenCV and a note says so.
**Mouse entered the escape box** starts unticked, or from the saved `escaped`
value. Once both ends are marked, it is ticked automatically when the trial is
shorter than 90% of `max_trial_duration` (162 s for the default 180 s; change
the 90% with `mouse_escaped_autocheck_fraction`), and an automatic tick is taken
back if you then mark a longer trial. Untick it when the trial ended early
without entry (for example, the recording stopped or the mouse found the hole
but did not go in). Once you click the checkbox, your
choice is kept. **Done** saves the bounds and this choice. **Abort labeling** is
always available.

> **Watch for:** if the mouse enters during the last 10% of the limit, you must check the box
> yourself. Otherwise the trial is saved as not escaped.

The last 10% is what the default `mouse_escaped_autocheck_fraction` of 0.9 leaves.
With 0.8, for example, watch the last 20%.

## Tuning settings with hand scores

`Parameter_screen.ipynb` compares the analysis with videos you scored yourself
and shows how `hotspot_radius`, `critical_angle`, `smoothing_window_seconds`,
`max_gap_seconds` and `min_visit_seconds` change the agreement. It doesn't
change any setting or result.

> **This is an aid, not the deciding factor.** The screen can help you choose settings, but by no
> means should it decide them for you. Its only reference is human scoring, and human judgment
> can be biased and may not stay uniform even within one video. Values that match the hand scores
> better can still make the analysis less accurate. Check every change against the videos before
> you adopt it.

### Counting errors by hand

`workflow.annotate_errors(PROJECT_DIR)` opens a player for each video, starting
at the marked trial start with the fitted maze drawn on the video. The escape
hole is green, holes you have marked are grey and all others are yellow. A hole
stays grey while any visit to it is left in the list. Click a hole at the start
of each visit. The click is counted with the same rules as in
the analysis:

| Click | Counted as |
| --- | --- |
| A hole that was not visited before | Reference error |
| A visited hole, after another hole | Working error |
| The hole that was visited last | Repetitive error |
| The escape hole, for the first time | Escape hole found: sets the time to find it and ends the counting |
| Anything after that | Not counted |

The order of the visits in the video decides, not the order of your clicks. If
you go back and add or delete a visit, the others are named again. Point at a
hole to see its number and what a click would count as.

| Control | Shortcut |
| --- | --- |
| Play or pause | Space |
| Speed, 0.1× to 4× | Up and Down arrows |
| Step one frame | Left and Right arrows |
| Go to the trial start | Home |
| Undo the last click | Ctrl+Z |
| Delete the visits selected in the list | Delete |
| Show or hide the maze (holes stay clickable) | M |

Click a visit in the list to go to its frame. Playback pauses at the trial end.
A click during playback is saved at the frame on screen, so pause or slow down
when the time to find the escape hole must be exact. **Done** saves the video
and opens the next one, **Skip video** leaves it as it was, and **Abort
labeling** stops. If you never clicked the escape hole, **Done** asks whether the
mouse really never visited it.

A video needs its escape hole, trial bounds and an accepted or approved maze
fit. Videos that aren't ready are listed and skipped. The analysis's own scores
are never shown, so they can't influence yours.

### The hand-score file

`parameter_screen/hand_scores.csv` in the project folder has one row per video:

| Column | Contents |
| --- | --- |
| `video` | File name, with or without its extension |
| `animal` | Optional. Videos of the same animal are left out together when the screen checks its result on unseen videos. Without it, each video counts as a different animal and that check looks better than it should |
| `Reference_error`, `Working_error`, `Repetitive_error` | Counts before the first visit to the escape hole |
| `Time_to_find_escape_box` | Seconds from the marked start, or `never` |

You can also fill it in by hand; `Parameter_screen.ipynb` creates it with your
video names. Leave a cell blank if you didn't score it, and enter `0` for no
errors. `Total_errors`, `Time_interacting_with_escape_box`,
`Time_interacting_with_non_escape_holes` and `First_hole_angle_deviation` are
used too if you add them. The annotation window fills in its four columns and
keeps everything else.

It also saves every visit you marked in `hand_scores_visits.csv` beside it, with
its frame, time, hole, position and what it counted as.

If some videos already have hand scores, `annotate_errors` asks what to do.
Resume (`r`) opens only the videos without any. Overwrite (`y`) opens every video
with no visits marked, so you count it again from zero. Its old counts and visits
are replaced when you click **Done**; a video you skip keeps them.

### Reading the result

The notebook changes one setting at a time, then tests every combination. With
that many combinations, one always fits a few videos well by chance. Therefore it
also picks the settings without one animal and tests them on that animal: judge
the tuning by that result. If your current values are among those that do about
as well as the best, there is no reason to change them.

The screen scores videos with the installed version of the toolkit and checks
its scores against the normal analysis. Repeat it after an update that changes
scoring.

## Review videos

`annotate_processed_videos` writes `<video>_annotated.mp4`: H.264 through
FFmpeg (libx264, all CPU cores, CRF 18), at the source resolution, with each
frame at its original presentation time so variable-rate recordings stay in
sync. Use the original video and CSV timestamps for timing measurements.

The renderer prepares fixed outlines and hole numbers once and updates
their colors as visits start and end. CSVs with moving geometry still draw
each frame separately. To try NVIDIA hardware encoding, pass `hardware=True`
to the workflow or single-video annotation functions. If NVENC cannot open,
BarnesInsight uses libx264. Changing this setting invalidates an annotation
on resume.

Set the colors under `annotation_colors:` in `project_config.yaml`, each as
`[red, green, blue]` from 0 to 255:

| Setting | Default | Element |
| --- | --- | --- |
| `maze_outline` | `[0, 176, 200]` | Maze rim |
| `escape_hole` | `[8, 103, 0]` | Escape hole, not being visited |
| `active_hole` | `[20, 255, 0]` | Any hole being visited |
| `unexplored_hole` | `[226, 202, 0]` | Other hole, not yet visited |
| `explored_hole` | `[113, 113, 113]` | Other hole, visited before |
| `anterior_centroid` | `[0, 255, 198]` | Front of the mouse |
| `posterior_centroid` | `[236, 0, 255]` | Back of the mouse |
| `reference_error` | `[250, 249, 239]` | Reference errors, on the scoreboard and as `+1` |
| `working_error` | `[255, 91, 111]` | Working errors, same places |
| `repetitive_error` | `[255, 160, 45]` | Repetitive errors, same places |
| `escape_found` | `[89, 236, 202]` | "Escape hole found!" on the scoreboard |

Colors you leave out keep their defaults. After changing one, run
`annotate_processed_videos` again: resume renders the videos anew, and
`run_project` does not score them again.

With `show_live_indices=True` (the default), a box in the lower left shows the
running error counts from `_event_timeline.csv` (zero before the trial, final
values after it). By default, reference errors appear in white, working errors
in red and repetitive errors in orange. The "Escape hole found!" message, in
mint, appears from the first accepted escape-hole visit on.

### Optional animations

```python
workflow.annotate_processed_videos(PROJECT_DIR, whimsical=True)
```

Each scored visit to an incorrect hole triggers one floating `+1` in the
matching scoreboard color. The marker starts near the
tracked front of the mouse. If that point is missing, BarnesInsight tries
the visited hole, then the rear tracking point. A party popper appears once
when the mouse first finds the escape hole, even if it never enters the box.

Effects are off by default and follow the video's presentation times. They
use the saved event timeline even if you hide the scoreboard with
`show_live_indices=False`. Changing modes and choosing resume regenerates
the same `<video>_annotated.mp4`. To keep both copies, use a separate
`output_path` with `annotate_video_with_csv`. Scoring and CSVs stay unchanged.

## Trajectory figures

`generate_trajectory_plots` draws `<video>_trajectory.png` (300 dpi) from
`_merged.csv`: the body-midpoint path over the trial, coloured from start to
end, on the top-down maze. With `show_errors=True` (the default) each error in
`_event_timeline.csv` is marked on the path where its visit began:

| Error | Symbol |
| --- | --- |
| Reference error | White triangle |
| Working error | Red cross |
| Repetitive error | Orange diamond |

A marker sits on the nearest tracked frame when the visit's first frame has no
position. Returns to the same hole put markers on top of each other. The
legend is then placed below the maze.
