# Maze registration

BarnesInsight finds the maze in each video by fitting a geometric model of a
circular Barnes maze (the platform rim and a ring of equally spaced holes) to
the image through a perspective transformation (a homography). One fit is made
per video, because the camera and maze do not move, and it is saved in the
project folder as `<video name>_maze.json`. All analysis uses this file. Each
saved fit also gets a QC image, `run_reports/maze_qc/<video name>_maze_qc.png`,
showing the fit on the image it was fitted on.

This guide covers checking and correcting fits in the review window, what the
fit status means, the settings, how the fit works, and the maze file. The
engine is in [`maze_registration_core.py`](../maze_registration_core.py) and the
review window in [`maze_registration.py`](../maze_registration.py).

## Fit all videos, then review

```python
import workflow

summary = workflow.detect_mazes(PROJECT_DIR)      # fit every video, save <video>_maze.json and its QC image
summary[~summary["accepted"]]                     # fits that need attention
workflow.detect_mazes_gui(PROJECT_DIR)            # review, correct and approve
```

`detect_mazes` processes up to two videos concurrently. Pass `max_workers=1`
to fit one video at a time, or increase the limit if you have memory for
more background samples. The progress bar counts completed videos. The table
of statuses and scores follows the order in `video_config.csv`.

Each fit uses a background image (by default the median of 25 frames
spread over the recording). Right after each fit it saves the QC image in
`run_reports/maze_qc/`, so you can look through the fits while the batch is
still running (see [Maze QC images](usage_reference.md#maze-qc-images)). Every
video needs a maze file before `run_project`, which does not fit mazes itself.
The review window can also be started from a terminal:

```sh
python maze_registration.py "path/to/project"
python maze_registration.py "video1.mp4" "video2.mp4"
python maze_registration.py "video.mp4" --registration "video_maze.json"
```

Opened on a project folder, the window reads and saves the maze files in the
project folder and updates each video's QC image whenever you save a fit.
Opened on videos alone, it saves the maze file beside each video and makes no
QC image.

## Fit status

| Status | Used for analysis | Meaning |
| --- | --- | --- |
| `good` | Yes | Passed the automatic checks, with at least 70% of holes supported and at least 45% of the rim on image edges |
| `acceptable_needs_review` | Yes, with a note | Passed the automatic checks with weaker support; worth a look |
| `below_threshold_needs_review` | Only after approval | Failed an automatic check (below) |
| `poor` | Only after approval | Fit implausible: under 35% of holes supported (or under 50% with under 25% of the rim on edges), holes offset by nearly a hole radius, or a maze collapsed to a tiny size or far larger than the image |
| `invalid` | No | The transformation is not geometrically valid (for example, part of the platform behind the camera) |

A fit passes the automatic checks when all of these hold:

1. **Quality score** of at least `min_goodness_of_fit` (default 90). The score,
   from 0 to 100, is `100 × (0.55·s + 0.30·c + 0.15·(1 − min(1, e)))`: `s` is
   the share of holes with image support, `c` the share of the rim outline on
   an image edge, and `e` the median offset of the fitted holes from detected
   holes, in hole radii.
2. **Hole offset** (`hole_center_normalized_error`) of at most
   `hole_offset_tolerance` (default 0.20 hole radii).
   The window labels a fit that fails only this check "Holes Offset". It catches
   fits with every hole slightly beside the real one, which can still score
   high.
3. **Matched holes**: at least `min_matching_holes_ratio` (default 0.60, or 60%)
   of the model's holes match a detected hole (`matched_candidate_count`). The
   window labels a failure "Holes Unmatched". It catches a model with more holes
   than the maze, such as `num_of_holes: 40` on a 20-hole maze, where weak edges
   can pass as support for the extra holes.

These limits are set under `maze_registration:` in `project_config.yaml`. Each
maze file keeps the limits and the verdict from when it was fitted, so new limits
apply to new fits, and to a saved fit once you adjust it or fit it again in the
window. There, **Min fit score** starts from the saved fit's own value.

The score is for triage, not a measure of accuracy. Look at every fit at least
once, in the camera and overhead views.

## Using the review window

1. **Open** a project (**Open Project…**, which reads `video_config.csv` and
   the project settings) or videos (**Open Videos…**, `Ctrl+O`). Move between
   videos with **◀ ▶** or `Page Up`/`Page Down`. To jump directly, click the
   current number, type a video number and press Enter or click away.
   Existing maze files load automatically, and unsaved edits are kept while
   you move between videos.
2. **Background.** Set **Source** to **Estimated Background (Median)** and click
   **Generate Background** to fit without the mouse in view (**Samples**,
   default 25). The automatic batch always uses the background.
3. **Model.** Check **Holes (N)**, **Ring radius**, **Hole radius** (relative
   to the platform radius) and **Min fit score**. **Advanced Auto Fit Settings**
   holds **Sensitivity**, **Init diameter**, **Init orient**, **Optimize ring &
   hole radii globally** and **Read ring radius from each video** (on by
   default; Ring radius is then only the starting value and shows the value
   read from the video after a fit).
4. **Auto Fit Maze** runs the full fit in the background, with progress and a
   cancel option.
5. **Inspect.** **View** switches between **Split: Camera + Overhead**,
   **Camera View**, **Overhead Corrected View** and **Diagnostic View** (edges,
   rim proposal, detected hole candidates and the model). The quality panel
   lists the status, score and measured errors.
6. **Correct** if needed: drag the **A–D** handles (perspective) or **+**
   (position), or use **Rotate**, **Scale** and **Nudge**, then click **Re-fit
   From Handles** to optimize from there. **Restore Auto Fit** undoes handle
   edits; **Reset Circle** starts from a centred circle.
7. **Hole numbering.** Hole 0 is the hole nearest the right of the maze centre
   and numbers run clockwise in the image by default. Change **Direction**,
   **Hole 0 slot**, or click **Click Hole to Set Hole 0** and then the hole.
   This changes the numbers only, not the fit. Numbering does not affect which
   hole is the escape hole, which is matched by position.
8. **Hole ellipses.** **Fit All Hole Ellipses** fits each opening
   independently and [checks for shape and radius outliers](#how-the-hole-outlines-are-checked).
   **Fit Quality** lists any inferred holes.
   If the mouse obscures a hole in the median background, switch to a frame
   where the opening is clear and use **Click Hole to Refit**. Running **Fit All
   Hole Ellipses** again keeps manual refits. **Clear Hole Ellipses** removes
   all local corrections. **Auto-fit hole ellipses after Auto Fit** runs this
   step with each new global fit when enabled.
9. **Save to Detections** (`Ctrl+S`) saves the current video. **Save all
   detections** (`Ctrl+Shift+S`) next to the unsaved count at the bottom right
   saves only the **Unsaved** videos in this session. Both write
   `<video>_maze.json` and, in a project, replace each video's QC image.
   You can keep reviewing while they save. New edits stay **Unsaved**.
   Wait for saving to finish before closing or opening another session.
   If you close the window or open other videos with unsaved edits, it asks
   whether to **Save** or **Discard** them. After saving, it closes only if
   every edit was saved.
10. When a fit has a low score or failed another automatic check, the window
    tells you before saving it. The score is not error-free, so if the outline
    and every hole match the video, choose **Approve for Analysis**: the fit is
    then used as it is. Choose **Save Without Approval** to come back
    to it later (`run_project` refuses it until approved). The status at the
    top right turns blue once you have approved a fit. **Cancel** skips
    the named video. Failed JSON writes leave edits unsaved. Any later edit
    clears approval. Automatic detection keeps these files unless you pass
    `replace_reviewed_maze=True`.

**More Exports & JSON** has **Load JSON…**, **Save JSON As…**, **Annotated
PNG…**, **Overhead PNG…**, **Overhead Video…** and **Transform DLC…**. Other
keys include `Space` to play or pause, `←`/`→` to step a frame,
`F` to fit the views, `Esc` to leave a click mode and `F1` for help. Use the
mouse wheel to zoom.

To check a fit over a whole video, render the maze on every frame:

```python
from annotate_video import annotate_video_with_detections
annotate_video_with_detections("trial.mp4", "trial_maze.json")   # writes trial_detections.mp4
```

## Settings

The `maze_registration:` block of `project_config.yaml` (all settings are
listed in the [usage reference](usage_reference.md#maze-registration)).

- **`num_of_holes`** (top level) must match the maze.
- **`hole_radius`** (0.045) and **`ring_radius`** (0.88) describe the maze
  relative to the platform radius. With `estimate_ring_radius: true` (the
  default) the ring radius is read from each video, within 0.08 of
  `ring_radius`; set it to `false` to use `ring_radius` as given. Measure your
  maze if fits are consistently poor: ring radius = distance from the maze
  centre to the hole centres ÷ platform radius; hole radius = hole radius ÷
  platform radius.
- **`sensitivity`** (1.0): raise it for low-contrast holes, lower it for
  cluttered backgrounds.
- **`initial_diameter_px`**, **`initial_orientation_deg`**: hints for unusual
  framing, such as a maze much smaller than the image.
- **`refine_local`** (default `true` in new projects) enables the hole ellipse
  fit and outlier check after the main fit.
- **`min_goodness_of_fit`** (90): lowering it accepts more fits automatically
  but does not override the hole-offset and matched-hole checks, and does not
  shorten the search.
- **`auto_fit_target`** (95): Auto Fit keeps searching until it reaches this
  score, or `min_goodness_of_fit` if that is higher. Lowering it ends the search
  sooner, with possibly worse fits. Raising it makes the search longer for
  videos that cannot reach it.
- **`hole_offset_tolerance`** (0.20) and **`min_matching_holes_ratio`** (0.60):
  the limits of the hole-offset and matched-hole checks above. In 236 real frames,
  correct fits stayed at or below 0.15 hole radii and fits visibly beside the
  holes were at 0.26 or above, so be careful above 0.20. A ratio of 0.50 or less
  can accept a 40-hole model on a 20-hole maze.
- **`optimize_template_radii`**: fits ring and hole radii freely. Usually not
  needed; prefer `estimate_ring_radius`.
- **`use_background`**, **`background_method`**, **`background_samples`**:
  the background image.

## How the fit works

The model is a platform of radius 1 with N holes of radius `hole_radius` on a
ring of radius `ring_radius`. It is mapped into the image by
`H = A_K(cx, cy, k1, k2, k12) · B(ux, uy) · R(φ)`: `A_K` is an upper-triangular
affine map that describes the rim ellipse, `B` a perspective "boost" bounded so
the whole platform stays in front of the camera, and `R` an in-plane rotation,
8 parameters in total. Edge and hole-evidence maps are computed at up to 800 px
on the longer side.

- **Stage A, rim proposals.** Up to four candidate rim ellipses from
  contrast-normalized edges, segmentation contours, edge-arc ellipse fits and
  Hough circles.
- **Stage B, hole candidates.** For each proposal the image is resampled into
  a 512 × 512 disk that undoes the ellipse, and holes are detected from
  dark-blob, ring-gradient and Hough-circle cues, so not every hole has to be
  visible.
- **Stage C, joint fit.** A grid of tilt and rotation hypotheses is screened,
  and the best are refined with `scipy.optimize.least_squares` (soft-L1 loss)
  against the rim edges, one-to-one matched hole candidates (Hungarian
  assignment), hole-outline edges, a hole-darkness map and weak regularizers.
  Every fit is also restarted from the detected holes alone: the tilt that puts
  them on a circle is found, they are numbered in order around it (counting
  missing holes across wider gaps), and the homography is fitted to them with
  RANSAC. This rescues fits where the rim was found on the wrong edge, such as
  the bottom of the platform's visible side. If the score is below `auto_fit_target` (95, or
  `min_goodness_of_fit` if that is higher), the search widens step by step
  (refreshed candidates, escapes from local minima, more rim proposals, a
  second sensitivity) and stops once that score is reached.
- **Stage E, hole-ring refit.** The homography is refitted to the detected
  hole centres alone (three rounds of nearest-hole matching, RANSAC and least
  squares on the inliers; at least 60% of the holes must agree). The rim is
  then found around this fit on the full-resolution image: along 360 rays, the
  strongest brightness edge within ±1.5% of the rim radius, skipping rays where
  the rim is hidden. The median rim position gives the video's ring radius, and
  the fit is rescaled so the rim is at radius 1. The estimate is used only when
  the rim is found on at least 25% of the rays, its position varies by at most
  1.2% of the radius (interquartile range), and it is within 0.08 of
  `ring_radius`; otherwise `ring_radius` is kept. The refit replaces the stage-C
  fit unless it ranks more than 0.5 points lower or would lose acceptance. Any
  ring radius read from the video is noted in the maze file.
- **Stage D, hole ellipses (optional).** The fitter holds the homography
  fixed and fits a bounded ellipse (centre shift, two radii, angle) to each
  opening, masking the platform rim. A full fit then checks for shape and
  radius outliers in the maze plane, as described below.

Stage E exists because mazes differ in where the holes sit relative to the
rim, and a fixed ring radius that is slightly wrong makes stage C settle
between the rim and the holes, leaving the holes a few pixels off. On a thick
platform seen at an angle, the visible outer edge is not exactly the circle the
holes lie on; stage E keeps the holes on the measured holes and centres the rim
on that edge, so the drawn rim can sit 1–3 px inside or outside it in places.

**Checks on real recordings.** On median backgrounds from 372 videos of three
maze setups (720p and 1080p, overhead and oblique), no wrong fit was accepted
automatically, and accepted fits had a median hole-centre error of 0.5–1.1 px
(largest 2.1 px) against independently located hole openings. Hole-ring radii
of 0.870, 0.871 and 0.884 were read on the three setups. These checks do not
replace looking at your own fits.

### How the hole outlines are checked

A mouse that stays near an opening can appear in the median background and
pull the ellipse onto its body. This can stretch one axis and shrink the other,
leaving the area close to normal. The fitter checks for this pattern as well as
extreme radii. It preserves independent choices of inner and outer rims.

- **Measure outlines in the maze plane.** The inverse homography removes the
  effect of camera angle. At least five automatic fits covering at least half
  the ring are required. Manual corrections are excluded.
- **Check for stretching.** The long radius must exceed 1.35 times the ring
  median and the aspect ratio (long radius divided by short radius) must
  exceed 1.5 times its median. Both checks must also pass against each of
  two nearby holes. Ordinarily these are the immediate neighbours. If one
  has no fit, the fitter uses the two consecutive holes on the clear side.
- **Check for extreme radii.** A single semi-axis differing by a factor
  greater than 1.5, or a geometric mean radius differing by a factor greater
  than 1.35, also qualifies. This rule requires the same radius to disagree
  with the ring median and both immediate neighbours.
- **Require reliable evidence.** Each difference above must also exceed
  4.5 times the scaled median absolute deviation (1.4826 × MAD) of the
  corresponding log measurement. The two neighbours must have direct fits
  with similar centre offsets, shapes and radii. The fitter averages their
  local corrections in the maze plane and projects the estimate into the
  camera image. A missing fit stays on the global projection. Inferred
  ellipses never contribute to another estimate.

Inferred ellipses are used for scoring and count as weak holes in the fit
quality checks. Review them on a clear frame, particularly at the escape hole.
The checks on 372 recordings above predate this step.

## The maze file

`<video>_maze.json` (schema `barnesinsight-maze-registration`, version 1)
holds:

| Key | Contents |
| --- | --- |
| `toolkit_version`, `created_utc`, `coordinate_conventions` | Provenance; image coordinates are pixel centres with the origin at the top left, x right and y down |
| `video` | Path, width, height, orientation (`upright`, with any rotation metadata applied) and reported frame count and fps |
| `registration_source` | How the fit was made (background or frame, frames sampled) and review state: `user_reviewed`, `manually_adjusted`, `user_approved`, `approved_utc`, `approved_status`, `approved_heuristic_score`, `replaced_json_backup` |
| `template` | `num_holes`, `ring_radius`, `hole_radius`, `phase_radians` |
| `numbering` | `reference_slot`, `direction` and the formula from slot to hole number |
| `homography_norm_to_image`, `homography_image_to_norm` | The fit, mapping model coordinates (platform radius 1) to image pixels and back |
| `projected_outer_boundary`, `projected_holes` | The rim and every hole in the image: centre, ellipse radii and angle, outline points, and whether the image supports the hole |
| `local_corrections` | Stage D ellipses by physical slot. `source` is `auto_local`, `manual_local` or `inferred_local` for an estimated outline. |
| `quality` | `measured_metrics` (errors, support, tilt) and `heuristic_assessment` (score, status, accepted, notes) |
| `algorithm_parameters` | Options used for the fit |

Load it with `maze_registration_core.load_registration_json` (see the
[function reference](function_reference.md#maze-registration)).

## Limitations

- **Lens distortion.** One homography cannot model barrel or pincushion
  distortion across the whole image; use hole ellipses (stage D) when holes
  near the edge of the image are visibly off.
- **Very oblique views or a mostly hidden rim.** Beyond about 55–60° of tilt,
  or when most of the rim is hidden or blends into the background, the rim
  proposals can miss. Place the handles roughly on the maze and use **Re-fit
  From Handles**.
- **Ring-like clutter.** If most holes are hidden while circular objects
  surround the platform, the rotation can slip by a hole. Check the numbering.
- **Height above the floor.** The homography maps the floor plane only. Walls,
  the camera mount and the mouse's body keep a parallax offset in overhead
  exports and rectified coordinates.
