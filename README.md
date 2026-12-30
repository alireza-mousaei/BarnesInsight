<p align="center">
  <img src="docs/BarnesInsight-Light.svg" alt="BarnesInsight" width="700">
</p>

## BarnesInsight

BarnesInsight scores Barnes maze trials from video and pose tracking by
[DeepLabCut](https://github.com/DeepLabCut/DeepLabCut) (DLC),
[SLEAP](https://sleap.ai) or
[other software](docs/usage_reference.md#tracking-files). For each trial it
reports how long the mouse took to find the escape hole, how many reference,
working and repetitive errors it made, and how far and how fast it moved. It
also writes frame-by-frame tables, review videos with the scored visits drawn on
them, trajectory figures, and a record of the settings and software used in
every run.

The maze is found automatically. BarnesInsight fits a geometric model of the
whole maze (the platform rim and every hole) to each video through a
perspective transformation, so overhead and angled (oblique) cameras both work.
Scoring then takes place in a rectified, top-down view of the maze floor, where
a pixel covers the same distance everywhere on the platform. Fits that look
uncertain are flagged and must be checked in a review window before they are
used.

Training and tracking are done separately. BarnesInsight has its own reader for
the CSV or H5 files that DLC produces, and uses
[movement](https://movement.neuroinformatics.dev) to read the files of other
tracking software.

## How it works

1. **Find the maze.** For each video, a background image (the median of 25
   frames spread over the recording) removes the moving mouse. A model of a
   circular maze with equally spaced holes is fitted to it and saved as
   `<video>_maze.json`, with a quality score.
2. **Track the body.** The tracked keypoints are mapped onto the maze floor.
   Unreliable points are discarded (low confidence, off the maze, far from the
   rest of the body, or moving implausibly fast), and the rest are averaged into
   a head-side (anterior) and a tail-side (posterior) body centroid.
3. **Score hole visits.** A frame counts as a visit to a hole when the anterior
   centroid is within a set distance of the hole and the body points towards
   it. Visits are cleaned in time: short gaps are bridged, very short visits
   are dropped, and each frame is assigned to at most one hole.
4. **Calculate measures** from the ordered visits and the body path.
5. **Review.** Annotated videos, trajectory figures with each error marked,
   per-run reports and an image of every maze fit let you check what was
   scored.

The [methods](METHODS.md) give every definition and default value.

## What you need

- Videos from a camera and maze that do not move during the recording, filmed
  from above or at an angle. The maze must be a circular platform with one
  ring of equally spaced holes.
- One tracking file per video, for a single animal, with the frame numbers of the
  original video: a CSV or H5 file from DLC, or a
  [supported file](docs/usage_reference.md#tracking-files) from other software.
- The number of holes in your maze and the body-part names your tracking model
  uses.
- Python 3.12 and FFmpeg.

## Install

With [Anaconda or Miniconda](https://docs.conda.io/), open a terminal in the
downloaded repository folder and run:

```sh
conda create -n barnesinsight -c conda-forge python=3.12 ffmpeg
conda activate barnesinsight
python -m pip install --only-binary=:all: -r requirements.txt
jupyter lab
```

The [installation guide](docs/installation.md) covers installation without
Conda, updating to a new version, supported platforms and running the tests.

## Analyze a project

Choose a project folder for one experiment, open
[Analysis_workflow.ipynb](Analysis_workflow.ipynb) in Jupyter Lab and run its
cells in order. The videos can be in the project folder itself or in other
folders. The notebook calls these steps:

```python
import workflow

PROJECT_DIR = "path/to/project"
VIDEO_FOLDERS = ["path/to/day1", "path/to/day2"]   # leave out if the videos are in PROJECT_DIR

workflow.init_project(PROJECT_DIR, video_folders=VIDEO_FOLDERS)  # 1. create the project files
workflow.select_escape_boxes(PROJECT_DIR)      # 2. click the escape hole in each video
workflow.mark_start_end(PROJECT_DIR)           # 3. mark each trial's first and last frame
workflow.detect_mazes(PROJECT_DIR)             # 4. fit the maze in every video
workflow.detect_mazes_gui(PROJECT_DIR)         #    review the fits; fix or approve flagged ones
workflow.run_project(PROJECT_DIR)              # 5. score every trial
workflow.annotate_processed_videos(PROJECT_DIR)  # 6. optional review videos
workflow.generate_trajectory_plots(PROJECT_DIR)  # 7. optional trajectory figures
```

1. **Create the project.** `init_project` writes `project_config.yaml` (analysis
   settings) and `video_config.csv` (one row per video for its trial frames,
   escape hole and tracking file). It lists the videos in `video_folders` (default:
   the project folder); add `recursive=True` to include subfolders. Every
   video needs its own file name, ignoring the extension and letter case,
   because all outputs are saved in the project folder under that name. Before
   analyzing, open `project_config.yaml` and set at least `num_of_holes`,
   `DLC_suffix`, the body-part lists and, to get results in centimetres,
   `physical_maze_diameter`. See [settings to check](#settings-to-check).
2. **Select the escape hole** by clicking it in a frame of each video.
3. **Mark trial start and end** in a frame-accurate player. **Mouse entered
   the escape box** is ticked for you when the marked trial is shorter than 90%
   of `max_trial_duration` (change this with `mouse_escaped_autocheck_fraction`);
   check it before clicking **Done** and correct it if needed. The answer is
   saved in an optional `escaped` column of `video_config.csv` and reported as
   `Escaped`. Projects without this column still work.

   > **Watch for:** if the mouse enters during the last 10% of the limit, you must check the box
   > yourself. Otherwise the trial is saved as not escaped.

   `run_project` warns about videos with neither a start nor an end marked and
   scores them from their first frame.
4. **Fit the maze.** `detect_mazes` processes up to two videos at a time and
   returns each fit's status and score in project order. Set `max_workers=1`
   to reduce memory use. Right after each fit it saves an image of the
   fit, drawn on the image it was fitted on, to `run_reports/maze_qc/`, so you
   can check a batch at a glance while it runs. Fits marked `good` or
   `acceptable_needs_review` are used directly. Any other fit must be opened in the review window
   (`detect_mazes_gui`), corrected with Auto Fit or the handles, and saved; a
   fit that still scores below the threshold (90 by default) must be explicitly
   approved when saving, or the analysis will refuse it. The score is not
   error-free: if the outline and every hole match the video, approve the fit
   and it is used as it is. Saving in the window also updates
   the fit's image. Fits you save in the window are never overwritten by later
   automatic runs. Steps 2–4 can run in any order. See
   [maze registration](docs/maze_registration.md).
5. **Score the trials.** Each video's tracking file is expected in the project
   folder, named `<video name><DLC_suffix>.csv` (or `.h5`, `.slp`, `.nwb` or
   `.json`), unless you give its path in the `dlc_file` column of
   `video_config.csv`. These settings apply to all tracking software, not only
   to DLC. `workflow.move_matching_dlc_files(PROJECT_DIR, DLC_DIR, config)` finds
   the matching CSV files in `DLC_DIR` and all its subfolders and moves them into
   the project folder (for other files add, for example, `file_type="h5"` or
   `file_type="slp"`).
   `run_project` then analyzes
   every video with its saved maze file; it does not fit mazes itself, so a
   video without `<video>_maze.json` fails with a reminder to run step 4. A
   video that fails is recorded with its error, and the others are still
   analyzed. A video file that cannot be found is skipped with a warning and
   noted in the run report.
6. **Make review videos** (`<video>_annotated.mp4`) showing the maze, the body
   centroids, scored visits and a running error count. Pass `whimsical=True`
   to `annotate_processed_videos` for [optional animations](docs/usage_reference.md#optional-animations)
   on errors and the first escape-hole visit.
7. **Draw trajectory figures** (`<video>_trajectory.png`, 300 dpi). Each
   reference error is marked on the path with a triangle, each working error
   with a cross and each repetitive error with a diamond, where its visit began.

If a step is interrupted or you add videos, run it again and answer **`r`**
(resume) to keep finished work; `y` redoes everything and `N` skips the step.
In code, pass `on_existing="resume"`.

## Results

All files are saved in the project folder, wherever the videos are stored.

| File | Contents |
| --- | --- |
| `all_indices.csv` | One row of measures per video, with the maze-fit status |
| `<video>_indices.csv` | The measures for one video |
| `<video>_merged.csv` | One row per frame and hole: maze geometry, body centroids, body angle, distances and visit flags |
| `<video>_event_timeline.csv` | Running reference, working and repetitive error counts per frame |
| `<video>_maze.json` | The fitted maze, its quality metrics and review status |
| `<video>_annotated.mp4` | Review video (optional) |
| `<video>_trajectory.png` | Trajectory figure (optional) |
| `parameter_screen/` | Your hand scores and the results of comparing the settings with them (optional) |
| `run_reports/run_*.json` and `.log` | Settings, inputs, software versions and outcome of each analysis or review-video run |
| `run_reports/maze_qc/<video>_maze_qc.png` | The current maze fit drawn on the image it was fitted on, with its status, score, review and the escape hole, saved after each fit |
| `run_reports/maze_backups/` | Timestamped backups of replaced `<video>_maze.json` files (created only when overwriting an existing fit) |

Main measures in `_indices.csv` and `all_indices.csv`:

| Measure | Definition |
| --- | --- |
| `Time_to_find_escape_box` | Seconds from trial start to the start of the first visit to the escape hole; `NaN` if it was never visited |
| `Time_to_enter_escape_box` | Seconds from the marked start to the marked end (capped at `max_trial_duration`). This is the entry latency only if you marked the end at entry |
| `Escaped` | `True` if you marked that the mouse entered the escape box, `False` if not, `NaN` if not recorded. With `Escaped` = `False`, `Time_to_enter_escape_box` is a censored time: the mouse had not entered by then |
| `Reference_error` | Number of different holes visited before the first escape-hole visit |
| `Working_error` | Non-consecutive revisits to an already visited hole before the first escape-hole visit (excludes repetitive errors) |
| `Repetitive_error` | Back-to-back visits to the same hole before the first escape-hole visit (excluded from working errors) |
| `Time_interacting_with_escape_box` | Total seconds spent visiting the escape hole during the trial |
| `Time_interacting_with_non_escape_holes` | Total seconds spent visiting all other holes during the trial |
| `First_hole_angle_deviation` | Angle in degrees (0–180) around the maze between the escape hole and the first hole visited; 0 if the first visit was to the escape hole |
| `Total_distance_traveled`, `Distance_traveled_before_escape`, `Average_speed` | Path of the body midpoint, in cm and cm/s when `physical_maze_diameter` is set, otherwise in maze-plane pixels |
| `Notes` | Data-quality notes, such as missing tracking or ambiguous visits |
| `Maze_registration_status`, `Maze_registration_score`, `Maze_user_approved` | How the maze fit was assessed and whether a person approved it |

If no escape-hole visit is detected, the error counts cover the whole trial.
Measures that cannot be calculated are written as `NaN`: the latency and the
first-hole angle when no such visit occurred, and the visit times when the
trial has no usable tracking.
`workflow.combine_all_indices_csv(PARENT_DIR)` pools the `all_indices.csv`
files of several projects into `master_indices.csv`.

## Settings to check

Every setting has a comment in `project_config.yaml`; the
[usage reference](docs/usage_reference.md#settings) lists them all. The file has
four sections: set the first for every project, adjust the second to your videos,
and leave the third alone unless something goes wrong. The fourth does not change
the scores. These are the main settings of the first two:

| Setting | Default | Check |
| --- | --- | --- |
| `num_of_holes` | 40 | Must match your maze; fits where few holes match are sent to review |
| `DLC_suffix` | `""` | Text between the video name and the ending (such as `.csv`) in your tracking file names; for DLC, your model suffix |
| `anterior_bodyparts`, `posterior_bodyparts` | snout, ears, thorax / hip, hind paws, tail base | Must use your tracking model's body-part names |
| `physical_maze_diameter` | not set | Platform diameter in cm, to report distances in cm |
| `frame_rate_mode` | `variable` | `variable` reads each frame's time from the video file; `constant` uses `video_fps` |
| `max_trial_duration` | 180 s | Longest trial analyzed |
| `hotspot_radius`, `critical_angle` | 15 px, 45° | How close to a hole, and how directly facing it, counts as a visit |
| `average_mouse_body_length` | 50 px | Used to reject implausible keypoints; set it for your video resolution |

Pixel settings are in maze-plane pixels. These equal video pixels for an
overhead camera, so they depend on resolution and zoom: check them whenever
your camera setup changes.

### Compare the settings with hand scores

Optionally, score some of your videos by hand and see which values of
`hotspot_radius`, `critical_angle`, `smoothing_window_seconds`,
`max_gap_seconds` and `min_visit_seconds` agree best with you:

1. `workflow.annotate_errors(PROJECT_DIR)` plays each video with the fitted maze
   drawn on it, at 0.1× to 4× speed. Click a hole at the start of each visit;
   the error is counted as reference, working or repetitive for you. You can
   also type existing counts into a CSV file.
2. [Parameter_screen.ipynb](Parameter_screen.ipynb) tests a range of values for
   each setting, alone and in every combination, against those counts.

> **This is an aid, not the deciding factor.** The screen can help you choose settings, but by no
> means should it decide them for you. Its only reference is human scoring, and human judgment
> can be biased and may not stay uniform even within one video.

See [tuning settings with hand scores](docs/usage_reference.md#tuning-settings-with-hand-scores).

## Documentation

- [Installation](docs/installation.md): setup without Conda, updating, platforms
  and tests.
- [Usage reference](docs/usage_reference.md): tracking files, all settings,
  output columns, resuming, warnings and reproducibility reports.
- [Function reference](docs/function_reference.md): the Python functions and
  command-line tools.
- [Maze registration](docs/maze_registration.md): the review window, fit
  quality and the fitting method.
- [Perspective correction](docs/perspective.md): optional tool for exporting
  rectified overhead videos and DLC files.
- [Methods](METHODS.md): methods text and parameter table for manuscripts.
- [Known limitations](REPOSITORY_REVIEW.md): open issues to consider when
  interpreting results.

## License

BarnesInsight is released under the [GNU General Public License v3.0](LICENSE).
It uses [movement](https://github.com/neuroinformatics-unit/movement), released
under the BSD 3-Clause License, to read tracking files from software other than
DLC.
