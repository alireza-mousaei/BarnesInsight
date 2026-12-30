# Function reference

The functions and command-line tools you use to run BarnesInsight. Run Python
from the repository folder (or add it to `sys.path`) so the modules import.
Settings come from the project's `project_config.yaml`; see the
[usage reference](usage_reference.md) for what each setting does.

- [Project workflow (`workflow`)](#project-workflow)
- [Review outputs](#review-outputs)
- [Maze registration (`maze_registration_core`)](#maze-registration)
- [Analysis building blocks](#analysis-building-blocks)
- [Interactive windows](#interactive-windows)
- [Command-line tools](#command-line-tools)

## Project workflow

`import workflow`. These functions take a project folder: the folder holding
`project_config.yaml`, `video_config.csv` and every file the toolkit writes.
The videos can be stored in the project folder or anywhere else; outputs are
always saved in the project folder, named after the video. They are listed in
the order you normally call them.

### Answering "Overwrite? [y/N/r]"

Every step that would replace existing outputs asks once per batch, or takes
the answer as `on_existing`:

| `on_existing` | Prompt answer | Effect |
| --- | --- | --- |
| `"overwrite"` | `y` | Redo the step, replacing outputs as each item finishes |
| `"skip"` | `N` or Enter | Leave the step's outputs unchanged |
| `"resume"` | `r` | Keep finished items; do missing, changed or interrupted ones |
| `None` (default) | | Ask when outputs exist |

### `init_project`

```python
workflow.init_project(path, *, video_folders=None, recursive=False, on_existing=None)
```

Creates the folder if needed, copies the commented default settings to
`project_config.yaml` (filling in `project_path`) and writes
`video_config.csv` with one row per video.

- `video_folders`: a folder or a list of folders to collect videos from
  (default: the project folder). Videos are listed with their full paths.
- `recursive`: also collect videos from subfolders.

Videos ending in `_annotated` or `_detections` are skipped. Every video needs
its own file name, ignoring the extension and letter case (`Mouse1.mp4` and
`mouse1.avi` clash), because its outputs are saved in the project folder under
that name; a clash raises `ValueError` naming the videos. With
`on_existing="resume"`, existing settings and saved selections are kept and
new videos are appended; pass the same `video_folders` again to pick up videos
added there.

### `load_project_config`, `save_project_config`

```python
config = workflow.load_project_config(project_path)
workflow.save_project_config(project_path, config)
```

`load_project_config` returns the defaults overlaid with the project's
`project_config.yaml` as a dictionary (creating the file if it is missing).
Names in the file that are not settings are ignored with a
`project_config.UnknownSettingWarning`, which suggests the closest setting.
`save_project_config` writes a dictionary back. Saving drops the comments of
the template; editing the YAML file by hand keeps them.

### `load_video_config`, `create_video_config`

```python
table = workflow.load_video_config(project_path, *, write_back=True)
table = workflow.create_video_config(project_path, *, video_folders=None, recursive=False, on_existing=None)
```

`load_video_config` returns `video_config.csv` as a DataFrame with absolute
video paths, creating the file if it is missing (`write_back=False` reads
without writing). Columns: `video`, `start_frame`, `end_frame`,
`escape_box_coordinates` (an `(x, y)` pixel position, stored as text; `(0, 0)`
means not yet selected), `dlc_file` (optional explicit tracking file; a relative
path is taken from the project folder) and, once trials are marked, `escaped`.
An `end_frame` of 0 means the last frame. In your own scripts, turn the text
into numbers with `ast.literal_eval`. Loading checks that video names are
unique. `create_video_config` rebuilds the table from the videos in
`video_folders`, as `init_project` does; resume keeps existing rows and
appends new videos. `workflow.find_videos(folders, recursive=False)` returns
the video paths it would list.

### `select_escape_boxes`

```python
workflow.select_escape_boxes(path, *, on_existing=None)
```

Opens a window for each video showing a random frame; click the escape hole.
The gamma slider brightens the display only. **Pick another frame** shows a
different frame, closing the window keeps the saved value and moves on, and
**Abort labeling** stops the batch. Each selection is saved to
`video_config.csv` immediately. Resume opens only videos without a valid
selection.

### `mark_start_end`

```python
workflow.mark_start_end(path, *, on_existing=None)
```

Opens a player for each video. Play or scrub to the trial start and click
**Set Start**, then to the end and click **Set End**; **Done** saves both.
**−1 Frame**/**+1 Frame** (or the arrow keys) step exactly one decoded frame.
In variable-rate mode the frame times are read in the background first, and
the marking buttons stay disabled until they are ready. **Mouse entered the
escape box** starts unticked and is ticked automatically when the marked trial
is shorter than 90% of `max_trial_duration` (the project's
`mouse_escaped_autocheck_fraction`); click it to correct it. The choice
is saved in the `escaped` column of `video_config.csv`, which is added the first
time it is needed, and pre-fills the checkbox next time. **Abort labeling** stops the
batch. Resume opens only videos without valid bounds, so to add the escape
choice to videos marked earlier, fill the `escaped` column by hand or redo
them with `on_existing="overwrite"`.

> **Watch for:** if the mouse enters during the last 10% of the limit, you must check the box
> yourself. Otherwise the trial is saved as not escaped.

### `annotate_errors`

```python
workflow.annotate_errors(path, *, on_existing=None)
```

Opens a player for each video with the fitted maze drawn on it, to count errors
by hand. Click a hole at the start of each visit; the error is named by the
same rules as in the analysis. Playback speed goes from 0.1× to 4×. The counts
are saved after each video to `parameter_screen/hand_scores.csv` in the project
folder, which `Parameter_screen.ipynb` reads, and the visits to
`hand_scores_visits.csv` beside it. Returns the path of the first file.

This step is optional and not part of the analysis. Run it after steps 2–4: a
video without an escape hole, trial bounds or a usable maze file is skipped with
a message. Resume opens only videos without hand scores; overwrite counts every
video again from zero, and replaces a video's old counts when you click
**Done**. See
[tuning settings with hand scores](usage_reference.md#tuning-settings-with-hand-scores)
for the controls and files, and for why the result should not decide your
settings on its own.

### `move_matching_dlc_files`

```python
moved = workflow.move_matching_dlc_files(
    videos_dir, pose_dir, config, *, file_type="csv", recursive=True, on_existing=None,
)
```

Moves tracking files named `<video name><DLC_suffix>`, from DeepLabCut or other
software, from `pose_dir` and all its subfolders into `videos_dir`, normally the
project folder. The videos are
those in `videos_dir` and, for a project folder, those listed in its
`video_config.csv`, wherever they are stored. `config` supplies `DLC_suffix`
(pass the result of `load_project_config`).

- `file_type`: `"csv"` (default) moves only `.csv` files; `"h5"` moves only
  `.h5` and `.hdf5` files; `"slp"`, `"nwb"` and `"json"` move only files with that
  ending. DeepLabCut writes both CSV and H5 for each video, and only the chosen
  type is moved. When `videos_dir` already has a file of the same name that the
  analysis [reads first](usage_reference.md#tracking-files), such as a CSV beside a
  moved H5 file, a warning names it.
- `recursive=False` searches only `pose_dir` itself.
- A video with more than one matching file of the chosen type (in different
  folders, or as both `.h5` and `.hdf5`) gets none moved: the files are listed
  in a `RuntimeWarning`, so you can move the right one by hand. The other
  videos' files are still moved.
- Files already in `videos_dir` stay where they are, so `pose_dir` may contain
  the project folder.
- Files are copied and then deleted from their folder, so a failed copy loses
  nothing.

Returns the paths of the moved files. `move_matching_csvs` does the same for
`.csv` files only.

### `detect_mazes`

```python
summary = workflow.detect_mazes(
    path, *, refine_local=None, use_background=None, background_method=None,
    background_samples=None, replace_reviewed_maze=False, on_existing=None, max_workers=2,
)
```

Fits the maze in every video in `video_config.csv` and saves
`<video>_maze.json` in the project folder. Right after each fit it saves
`run_reports/maze_qc/<video>_maze_qc.png` (see [`save_maze_qc`](#save_maze_qc)),
so you can check the fits while the batch runs; the image is drawn on the
background just fitted, without reading the video again. Arguments left as
`None` use the `maze_registration` settings of the project.

- `max_workers` limits concurrent videos to a positive integer (default 2).
  Each worker keeps its own background samples in memory. Use 1 for serial
  processing. The progress bar advances as videos finish. The returned rows
  follow `video_config.csv` order.
- `refine_local` (on in new projects) fits each ellipse independently and
  checks for shape and radius outliers in the
  [maze plane](maze_registration.md#how-the-hole-outlines-are-checked).
- `use_background`, `background_method` (`"median"` or `"mean"`),
  `background_samples` (≥ 3): how the background image is built; with
  `use_background=False` the first frame is fitted.
- `replace_reviewed_maze`: re-detect maze files that were saved or approved
  in the review window. Without it they are always kept, even with
  `on_existing="overwrite"`.

Any replaced maze file is first copied to
`run_reports/maze_backups/<video>_maze.<UTC time>.bak.json`. Resume keeps existing maze files that match
the video's size and `num_of_holes`, and re-detects missing or unreadable ones;
a kept fit without a QC image gets one. A maze file that an earlier version
saved beside the video is copied into the project folder (the original stays)
and treated like the project's own. A video whose fit fails is listed with its
error and the batch continues.

Returns a DataFrame with one row per video:

| Column | Meaning |
| --- | --- |
| `video`, `json_path` | Video and maze file |
| `status` | Fit status (`good`, `acceptable_needs_review`, `below_threshold_needs_review`, `poor`, `invalid`), or `missing`, `skipped`, `error` |
| `accepted` | `True` when the fit passed the automatic checks |
| `heuristic_score` | Quality score, 0–100 |
| `supported_holes`, `num_holes` | Holes supported by the image, and holes in the model |
| `local_ellipses` | Holes with local ellipses, including estimates listed in `warnings` |
| `reused`, `reviewed`, `approved` | Existing file kept; saved in the review window; approved by a person |
| `backup_path` | Backup of a replaced file |
| `warnings`, `error` | Quality notes, or the error that stopped the fit |

Videos with `accepted == False` need review in `detect_mazes_gui` before
`run_project` will use them. See [maze registration](maze_registration.md).

### `detect_maze_for_video`

```python
result = workflow.detect_maze_for_video(
    video_path, config=None, *, output_path=None, save=True, refine_local=None,
    use_background=None, background_method=None, background_samples=None,
    replace_reviewed_maze=False, progress=None, cancelled=None,
)
```

Fits one video and returns a `MazeRegistrationResult`. `config` is a project
settings dictionary (defaults when `None`). With `save=True` the result is
written to `output_path` (default `<video>_maze.json` beside the video, since
this function does not know the project; pass
`workflow.project_maze_json(project, video)` to save it where the project
looks). It does not save a QC image; call `save_maze_qc` for that. Raises
`workflow.ReviewedMazeExistsError` instead of replacing a maze file that was
saved or approved in the review window, unless `replace_reviewed_maze=True`.
`progress(percent, message)` and `cancelled()` are optional callbacks.

### `detect_mazes_gui`

```python
saved_paths = workflow.detect_mazes_gui(path, *, config=None)
```

Opens the maze review window on a project folder, a video, or a list of
videos, and returns the maze files saved before it was closed. **Save to
Detections** saves the active video. **Save all detections** saves every
unsaved entry in the open session. Both run in the background. The window
saves each JSON and QC image in the project, or just the JSON beside the
video when opened on videos alone. See the [review guide](maze_registration.md#using-the-review-window).
Saving a fit with a low score asks you to approve it, and closing with unsaved
edits asks whether to save or discard them.

### `save_maze_qc`

```python
image_path = workflow.save_maze_qc(project_path, video, result=None, *, image=None)
```

Saves `run_reports/maze_qc/<video>_maze_qc.png`, replacing the previous image
of that video: the fit drawn on the image it was fitted on, with a header
giving its status, score, supported holes, review, source image and ring
radius. When the escape hole has been selected, the click is drawn as a
magenta cross and the hole it is assigned to is outlined in green; a click
that matches no hole is stated in the header. `result` defaults to the saved
maze file; `image` is the image the fit was made on, rebuilt from the frames
recorded in the maze file when not given. `detect_mazes` and the review window
call it for you; call it yourself to redraw an image, for example after
selecting the escape hole. A failure gives a `RuntimeWarning` and returns
`None` instead of stopping a batch.

### `run_project`

```python
workflow.run_project(path, *, stop_on_error=False, on_existing=None)
```

Analyzes every video in `video_config.csv` and writes `<video>_merged.csv`,
`<video>_indices.csv`, `<video>_event_timeline.csv` (and `<video>_centroids.csv`
when `save_all_generated_dataframes` is true) in the project folder, then
`all_indices.csv` and a report under `run_reports/`. The **Calculating indices**
progress bar counts videos in project order, including reused or skipped ones.

- Each video is analyzed with its `<video>_maze.json` in the project folder.
  `run_project` does not fit mazes or make QC images: run `detect_mazes` or
  `detect_mazes_gui` first. Videos without a maze file are listed when the run
  starts and then fail with `workflow.MissingMazeFileError`.
- The tracking file is `dlc_file` from `video_config.csv` if given (a relative
  path is taken from the project folder), otherwise
  `<video name><DLC_suffix>.csv`, or another
  [supported ending](usage_reference.md#tracking-files), in the project folder. A
  file beside the video is not used; a missing file makes that video fail with a
  message saying where it was expected.
- A maze fit that did not pass the automatic checks is refused unless a person
  approved it in the review window.
- The optional `escaped` column of `video_config.csv` is reported as
  `Escaped`; a value other than true, false or empty makes that video fail.
- A video that fails is recorded in `all_indices.csv` (error in `Notes`) and in
  the run report, and the remaining videos are analyzed. `stop_on_error=True`
  stops at the first failure.
- A video file that cannot be found is skipped with a
  `quality_checks.MissingVideoWarning` and recorded as `missing` in the run
  report. Videos with no trial start or end marked give a warning and are
  scored from their first frame to the last, or up to `max_trial_duration`.
- Resume keeps videos whose recorded inputs, settings and outputs are
  unchanged and analyzes the rest.

### `recognize_maze_and_process`

```python
maze_df, centroids_df, merged_final, merged, indices = workflow.recognize_maze_and_process(
    filename, config, start_frame, end_frame, escape_box_coordinates, *,
    dlc_file=None, save_intermediate=None, anterior_bodyparts=None,
    posterior_bodyparts=None, output_suffixes=None, maze_file=None,
    escaped=None, output_dir=None, on_existing=None,
)
```

Analyzes one video, as `run_project` does for each row. `output_dir` is the
folder its outputs are written to and its maze and tracking files are read from
(`run_project` passes the project folder); by default it is the video's
folder. A relative `dlc_file` is taken from it too. The maze must already be fitted: `maze_file` defaults to
`<video>_maze.json` in that folder, and
`workflow.MissingMazeFileError` is raised if it does not exist. `start_frame` and
`end_frame` are video frame numbers (`None` or an end of 0 means the first and
last frame); `escape_box_coordinates` is an `(x, y)` image position. Optional
arguments override the tracking file, the body-part groups, whether the centroids
CSV is saved, the output suffixes (a dictionary with keys `centroids`,
`merged`, `indices`, `event_timeline`) and the maze file. `escaped` (`True`,
`False` or `None`) is reported as `Escaped`. Returns the per-frame
image geometry, centroids, scored table, unscored table and the indices
dictionary, with positions in video pixels. Returns `None` when the outputs
exist and the answer is skip; a resumed video returns `(None, None, merged,
None, indices)` read from its saved files.

### `annotate_processed_videos`

```python
workflow.annotate_processed_videos(
    path, *, show_live_indices=True, hardware=False, whimsical=False,
    output_suffixes=None, on_existing=None,
)
```

Writes `<video>_annotated.mp4` for every analyzed video: H.264 at the source
resolution, each frame at its original presentation time. The overlay shows
the maze rim and holes (colored by state), the two body centroids and, with
`show_live_indices=True`, a running error count and "Escape hole found!" once
the escape hole has been visited. Videos whose analysis is incomplete or whose
outputs changed since analysis are skipped. So are missing video files, with a
`quality_checks.MissingVideoWarning`. A report under `run_reports/` records the
outcome of each video.

By default, the scoreboard uses white for reference errors, red for working
errors and orange for repetitive errors. The project's `annotation_colors` set
these and the overlay's colors. Set `hardware=True` to try NVIDIA NVENC encoding.
If unavailable, encoding falls back to the default CPU encoder, libx264.
Set `whimsical=True` for one floating `+1` per scored error and a party popper
at the first accepted escape-hole visit. These effects use the event timeline
even with the scoreboard hidden. See [review videos](usage_reference.md#review-videos).

### `generate_trajectory_plots`

```python
paths = workflow.generate_trajectory_plots(
    path, *, cmap="viridis", dpi=300, rectify=True, point="midpoint",
    start_color=None, end_color=None, show_escape_hole=True,
    show_hole_numbers=False, show_errors=True, line_width=2.0,
    output_suffix="_trajectory.png", output_suffixes=None, on_existing=None,
)
```

Draws each analyzed video's trial path over the maze outline and saves it as
`<video><output_suffix>`. `rectify=True` draws the top-down maze from the maze
file (in cm when `physical_maze_diameter` is set); `False` draws in video
pixels. `point` is `"midpoint"`, `"anterior"` or `"posterior"`. The path is
colored by time with `cmap`; `start_color` and `end_color` override the start
and end markers. With `show_errors=True`, each error in
`<video>_event_timeline.csv` is marked where its visit began: reference errors
as white triangles, working errors as red crosses and repetitive errors as
orange diamonds. Returns the paths of the figures.

### `compile_indices_csv`, `combine_all_indices_csv`

```python
table = workflow.compile_indices_csv(path, *, output_path=None, recursive=False, on_existing=None)
master = workflow.combine_all_indices_csv(base_dir, *, output_path=None, on_existing=None)
```

`compile_indices_csv` rebuilds `all_indices.csv` from the per-video
`_indices.csv` files of a project (and of subfolders with `recursive=True`)
without re-running analysis; files that an earlier version saved beside the
videos are read when the project folder has none. Analyses with an incomplete record are skipped.
`combine_all_indices_csv` pools every `all_indices.csv` under `base_dir` into
`master_indices.csv`, with full video paths and the source project of each
row. Both return the table they wrote and never change the source files.

### `create_reproducibility_report`

```python
report_path = workflow.create_reproducibility_report(path, *, config=None, video_config=None)
```

Saves a snapshot of the current settings, video table and software
environment under `run_reports/` without analyzing anything. `run_project`
writes a full report for every run automatically; a snapshot cannot document
how older results were produced.

### Maze-file helpers

```python
workflow.is_reviewed_maze_json(path)   # True if saved, adjusted or approved in the review window
workflow.backup_maze_json(path)        # copy to run_reports/maze_backups/<name>.<UTC time>.bak.json; returns the copy's path
workflow.project_maze_json(project, video)          # <project>/<video>_maze.json; copies in one found beside the video
workflow.project_output_path(project, video, suffix)  # <project>/<video name><suffix>
workflow.maze_qc_image_path(project, video)         # <project>/run_reports/maze_qc/<video>_maze_qc.png
workflow.maze_json_path(video_path)                 # <video>_maze.json beside the video (used outside projects)
```

## Review outputs

### `annotate_video_with_csv`

```python
from annotate_video import annotate_video_with_csv

annotate_video_with_csv(
    video_path, csv_path, output_path=None, *, config=None,
    show_live_indices=False, event_timeline_path=None, hardware=False, whimsical=False,
)
```

Annotates one video from its `_merged.csv`. The default output is
`<video>_annotated.mp4`. `show_live_indices=True` also draws the error count,
read from `<video>_event_timeline.csv` or `event_timeline_path`. `config`
supplies the timing settings (otherwise read from beside the video). Pass
`whimsical=True` for animated visit markers with or without the scoreboard.
Use a different `output_path` to keep both versions. Returns the output path.

### `annotate_video_with_detections`

```python
from annotate_video import annotate_video_with_detections

annotate_video_with_detections(video_path, detections_path, output_path=None, *, config=None, hardware=False)
```

Draws only the maze on every frame, from a `<video>_maze.json` file (or a
per-frame geometry CSV), to check a fit over the whole video before pose data
are available. The default output is `<video>_detections.mp4`.

### `create_trajectory_figure`, `save_trajectory_figure`

```python
from trajectory_plot import create_trajectory_figure, save_trajectory_figure

fig = create_trajectory_figure(merged_df, *, maze_result=None, physical_maze_diameter=None, ...)
save_trajectory_figure("trial_merged.csv", "trial_trajectory.png", maze_json_path="trial_maze.json", dpi=300)
```

`create_trajectory_figure` returns a matplotlib `Figure` for a merged table;
it takes the same drawing options as `generate_trajectory_plots` plus `title`,
`figsize`, `fps` or `timing` (to label the trial duration) and
`event_timeline` (an event-timeline table, for the error markers).
`save_trajectory_figure` reads a merged CSV or DataFrame, loads the maze file
when given, takes `event_timeline` as a table or CSV path, and saves a PNG;
other keyword arguments are passed to `create_trajectory_figure`.
`trajectory_plot.error_events_from_timeline(table)` returns the `(frame, kind)`
pairs the markers are drawn from.

### `save_maze_qc_image`

```python
from maze_qc import save_maze_qc_image, registration_source_image

save_maze_qc_image("trial_maze_qc.png", "trial.mp4", reg_core.load_registration_json("trial_maze.json"),
                   image=None, escape_hole=None, escape_click=None, problem=None)
image, description = registration_source_image("trial.mp4", result.registration_source)
```

Draws the QC image that [`workflow.save_maze_qc`](#save_maze_qc) saves, for
any path: the fit drawn on `image` (the image it was fitted on, rebuilt from
the video when `None`), with a header stating its status, score, supported
holes, review, source image and ring radius, the escape hole (green outline;
the clicked position as a magenta cross) if given, and `problem` in red if
given. `registration_source_image` rebuilds that source image from the frames
listed in the maze file and returns it with a description.

## Maze registration

`import maze_registration_core as reg_core`. The engine has no GUI dependency.

### Fitting an image

```python
template = reg_core.MazeTemplateConfig(num_holes=40, ring_radius=0.88, hole_radius=0.045)
options = reg_core.RegistrationOptions(min_goodness_of_fit=90.0)
background, frames_used = reg_core.estimate_background_image("trial.mp4", 25, method="median")
result = reg_core.auto_register_maze(background, template, options)
print(result.quality.status, result.quality.heuristic_score)
reg_core.save_registration_json("trial_maze.json", result, video_path="trial.mp4")
```

**`MazeTemplateConfig`** describes the maze, with the platform radius as 1:
`num_holes` (4–400), `ring_radius` (hole-ring radius), `hole_radius`,
`phase_radians`, `reference_slot` (which hole is number 0) and
`numbering_direction` (`"clockwise"` or `"counterclockwise"`).

**`RegistrationOptions`** controls the fit: `sensitivity` (0.25–3; higher
finds fainter edges and holes), `initial_diameter_px` and
`initial_orientation_deg` (optional hints), `optimize_template_radii` (fit the
ring and hole radii as well), `estimate_ring_radius` (read the ring radius from
the image; default `True`), `refine_local` (per-hole ellipses),
`min_goodness_of_fit` (score needed for acceptance, default 90),
`auto_fit_target` (score at which the search stops, default 95),
`hole_offset_tolerance` and `min_matching_holes_ratio` (the other two acceptance
checks, default 0.20 hole radii and 0.60) and the residual weights.

**`auto_register_maze(image, config=None, options=None, *, initial_homography=None, registration_source=None, progress=None, cancelled=None)`**
fits the maze to a BGR or grayscale image and returns a
`MazeRegistrationResult` with `homography_norm_to_image` (maze model to image),
`template`, `local_corrections` and `quality`. With `initial_homography`, the
fit refines that starting model instead of searching from scratch.

**`estimate_background_image(video_path, num_samples=25, *, method="median")`**
returns the background image and the frame numbers used: the pixelwise median
(or mean) of frames spaced evenly from the first to the last frame.

`registration_settings_from_project_config(config)` converts a project
settings dictionary into `(MazeTemplateConfig, RegistrationOptions,
use_background, background_samples)`.

### Quality report

`result.quality` is a `RegistrationQualityReport`:

| Field | Meaning |
| --- | --- |
| `status`, `accepted` | Fit status and whether it passed the automatic checks |
| `heuristic_score` | 0–100 screening score (not a measure of accuracy) |
| `supported_hole_count`, `supported_hole_fraction`, `weak_hole_ids` | Holes with and without image support |
| `matched_candidate_count`, `unmatched_candidate_count` | Detected holes matched and not matched to the model |
| `hole_center_median_error_px`, `hole_center_normalized_error` | Median offset of matched holes, in pixels and hole radii |
| `boundary_median_error_px`, `boundary_rmse_px`, `boundary_edge_coverage` | Rim fit to image edges |
| `estimated_tilt_degrees`, `foreshortening_ratio` | Camera tilt implied by the rim ellipse |
| `notes` | Reasons for the status |

`check_registration_approved(result)` raises `MazeRegistrationNotApproved` for
a fit that did not pass the automatic checks and was not approved by a person,
and otherwise returns notes for the analysis. `registration_summary(result)`
returns the `Maze_*` columns written to the indices.

### Saving, loading and editing

```python
result = reg_core.load_registration_json("trial_maze.json")
reg_core.save_registration_json(path, result, *, video_path=None, fps=None, frame_count=None)
table = reg_core.registration_to_dataframe(result, frame_count=None, *, frames=None,
                                           expected_holes=None, expected_size=None)
result = reg_core.refine_holes_locally(image, result, *, hole_ids=None)
result = reg_core.update_result_numbering(result, reference_slot=None, numbering_direction=None)
image = reg_core.render_annotated_image(image, result, view_mode="camera")   # "overhead", "diagnostic"
reg_core.save_annotated_image("check.png", image, result=result)
```

- `registration_to_dataframe` expands a fit into one row per frame and hole
  (`Cluster` 0 to N−1, plus `main_maze` for the rim) with `Center_X`,
  `Center_Y`, `Radius`, `Ellipse_radius_1`, `Ellipse_radius_2` and
  `Ellipse_angle` in video pixels. `expected_holes` and `expected_size` check
  the fit against the project.
- `refine_holes_locally` keeps the homography fixed. A full ellipse fit
  checks for shape and radius outliers in the maze plane. A
  subset of `hole_ids` refits just those openings independently. Inferred
  holes have `source="inferred_local"` and appear in `weak_hole_ids`.
- `update_result_numbering` changes which hole is number 0 and the numbering
  direction without changing the fit.
- The JSON format is described in
  [maze registration](maze_registration.md#the-maze-file).

## Analysis building blocks

For custom scripts, these are the steps `recognize_maze_and_process` runs. All
scoring functions expect maze-plane coordinates.

```python
import numpy as np
import barnes_maze as bm
import maze_plane
import maze_registration_core as reg_core
import workflow
from quality_checks import reject_poor_tracking
from tracking_files import load_tracking_data
from video_timing import load_video_timing

config = workflow.load_project_config(PROJECT_DIR)
timing = load_video_timing(video_path, config)
reg = reg_core.load_registration_json(workflow.project_maze_json(PROJECT_DIR, video_path))
reg_core.check_registration_approved(reg)

frames = np.arange(end_frame + 1)            # earlier frames give the speed filter its history
plane = maze_plane.maze_plane_from_registration(reg)
maze = maze_plane.plane_maze_dataframe(reg, plane, frames)
anterior = config["anterior_bodyparts"] or workflow.DEFAULT_ANTERIOR
posterior = config["posterior_bodyparts"] or workflow.DEFAULT_POSTERIOR
dlc, source = load_tracking_data(dlc_path, anterior + posterior, start_frame=start_frame,
                                 end_frame=end_frame, total_frames=total_frames)

escape = bm.match_escape_box_to_cluster(maze[maze.Frame == 0], plane.to_plane(escape_xy)[0],
                                        num_of_holes=config["num_of_holes"])
centroids = bm.dlc_to_centroids(
    maze_plane.rectify_keypoints(dlc, plane), anterior, posterior,
    start_frame, end_frame, maze_df=maze, timing=timing,
    maze_buffer_zone=config["maze_buffer_zone"],
    dlc_confidence_cutoff=config["dlc_confidence_cutoff"],
    keypoint_weighting=config["keypoint_weighting"],
    average_mouse_body_length=config["average_mouse_body_length"],
    body_length_per_second_threshold=config["body_length_per_second_threshold"],
    anatomical_coherence_body_lengths=config["anatomical_coherence_body_lengths"],
    centroid_reconstruction_seconds=config["centroid_reconstruction_seconds"],
    tracking_gap_warning_seconds=config["tracking_gap_warning_seconds"],
    tracking_check_fraction=config["tracking_check_fraction"],
)
reject_poor_tracking(                        # raises TrackingRejected beyond the project's limits
    centroids, start_frame, end_frame, timing=timing,
    max_gap_seconds=config["tracking_gap_rejection_seconds"],
    max_missing_orientation=config["max_missing_orientation"],
    tracking_check_fraction=config["tracking_check_fraction"],
)
merged = bm.merge_and_calculate_distances(
    maze, centroids, start_frame, end_frame, hotspot_radius=config["hotspot_radius"],
    critical_angle=config["critical_angle"],
    smoothing_window_seconds=config["smoothing_window_seconds"], timing=timing,
)
scored, indices, timeline = bm.calculate_indices(
    merged, escape, start_frame, end_frame, num_of_holes=config["num_of_holes"],
    min_visit_seconds=config["min_visit_seconds"], max_gap_seconds=config["max_gap_seconds"],
    max_trial_duration=config["max_trial_duration"],
    physical_maze_diameter=config["physical_maze_diameter"],
    trajectory_smoothing_seconds=config["trajectory_smoothing_seconds"],
    tracking_check_fraction=config["tracking_check_fraction"],
    timing=timing, return_event_timeline=True,
)
```

Here `dlc_path` is the video's tracking file and `total_frames` its frame count
(`timing.frame_count` in variable-rate mode). `start_frame`, `end_frame` and
`escape_xy` come from `video_config.csv`: replace an `end_frame` of 0 with the
last frame, and read `escape_xy` with
`ast.literal_eval(row["escape_box_coordinates"])`. Empty body-part lists in the configuration mean the
built-in groups `workflow.DEFAULT_ANTERIOR` and `workflow.DEFAULT_POSTERIOR`.

| Function | Purpose |
| --- | --- |
| `video_timing.load_video_timing(video_path, config=None)` | The project clock: presentation timestamps (variable mode) or frame / `video_fps`. Timestamps are cached on disk (`~/.cache/barnesinsight/timing`, or `BARNESINSIGHT_TIMING_CACHE_DIR`); `clear_timing_cache(clear_disk=True)` clears it |
| `tracking_files.load_tracking_data(path, bodyparts, *, start_frame, end_frame, total_frames)` | Reads a single-animal [tracking file](usage_reference.md#tracking-files) into one row per frame, with columns `part`, `part.1`, `part.2` for x, y and confidence. Also returns a dictionary that says how it was read. Files in DeepLabCut's layout go to `dlc_processing.load_dlc_data`, all others to movement |
| `maze_plane.maze_plane_from_registration(result)` | The maze plane: `to_plane(xy)`, `to_image(xy)` and `radius_px` (platform radius in maze-plane pixels) |
| `maze_plane.plane_maze_dataframe(result, plane, frames)` | Per-frame hole and rim geometry in the maze plane |
| `maze_plane.rectify_keypoints(dlc, plane)` | Maps every keypoint into the maze plane |
| `barnes_maze.match_escape_box_to_cluster(maze_df, xy, num_of_holes=None)` | Number of the hole nearest `xy`; warns when the click is far from every hole |
| `barnes_maze.dlc_to_centroids(...)` | Keypoint filters, likelihood weighting and single-centroid reconstruction; `keypoint_weighting` is `"double_sigmoid"` (default) or `"linear"`, and a `weight_function` of your own replaces both |
| `quality_checks.reject_poor_tracking(...)` | Raises `TrackingRejected` when a trial misses more tracking than the limits you pass; `None` turns a limit off |
| `barnes_maze.merge_and_calculate_distances(...)` | Body angle, distances and smoothed per-frame hole interactions |
| `barnes_maze.calculate_indices(...)` | Visit cleanup, exclusive assignment, errors, latency, visit times, first-hole angle, distance and speed; returns the scored table, the indices and, with `return_event_timeline=True`, the error timeline |
| `barnes_maze.format_table_for_export(table)` | Rounds a table as the CSV exports do |
| `maze_plane.table_to_image(table, image_template, plane)` | Maps a scored table's positions and geometry back to video pixels |

## Interactive windows

These open the same windows as the workflow functions, for one video:

```python
from widget import select_hole
from pyqt_player import mark_video_frames
from maze_registration import launch_batch_registration

xy = select_hole("trial.mp4", config=None)                        # (x, y); (None, None) if closed
bounds = mark_video_frames("trial.mp4", frame_rate=30, frame_rate_mode="variable")   # (start, end) or None
marked = mark_video_frames("trial.mp4", escaped=None, return_escaped=True)            # (start, end, escaped) or None
saved = launch_batch_registration(["trial1.mp4", "trial2.mp4"], config=None)        # saved maze files
```

The error annotator needs a fitted maze and the number of the escape hole:

```python
from error_annotator import annotate_visits
from maze_registration_core import load_registration_json

scores = annotate_visits("trial.mp4", load_registration_json("trial_maze.json"), escape_hole=7,
                         start_frame=50, end_frame=4200)      # counts and time to find; None if skipped
```

`select_hole`, `mark_video_frames` and `annotate_visits` raise
`project_config.LabelingAborted` when **Abort labeling** is clicked. Without
`frame_rate_mode`, both players read the timing settings from a
`project_config.yaml` beside the video. `max_trial_duration=` (seconds)
likewise overrides the limit used to tick **Mouse entered the escape box**
automatically.

## Command-line tools

| Command | Purpose |
| --- | --- |
| `python maze_registration.py [project folder or videos …] [--registration maze.json]` | Maze review window ([guide](maze_registration.md)) |
| `python barnes_perspective.py [video] [--calibration correction.json]` | Perspective correction and export ([guide](perspective.md)) |
| `python pyqt_player.py video` | Trial-marking player; prints the selected frames |
| `python error_annotator.py project` | Count errors by hand in every video of a project (`workflow.annotate_errors`) |
| `python widget.py video` | Escape-hole selection; prints the clicked position |
| `python install.py [--test] [--environment DIR]` | Create a virtual environment ([installation](installation.md)) |
| `python scripts/run_checks.py` | Run the test suite and save diagnostics in `test-results/` |
