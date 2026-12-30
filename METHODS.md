# Methods for manuscripts using BarnesInsight

This document gives methods text and a parameter table that can be adapted for
a manuscript. It describes the project workflow (`workflow.run_project`) of
BarnesInsight 1.0.2 with the settings in
[`default_project_config.yaml`](default_project_config.yaml).

Replace the **[bracketed]** fields with your study's details and check every
value against the run report of your analysis (`run_reports/run_*.json`), which
records the settings, inputs and software versions actually used. Delete
sentences that describe options you did not use. The
[last section](#information-the-software-cannot-supply) lists what the
software cannot supply.

## Methods text

### Video recording and pose estimation

Trials were recorded with a stationary **[camera model and lens]** mounted
**[above the maze / at an angle of approximately X° from vertical]** at
**[resolution]** pixels and **[frame rate]** frames/s. The maze was a circular
platform of **[diameter]** cm with **[N]** equally spaced holes. Mouse body
parts were tracked with **[DeepLabCut, SLEAP or other software]** **[version]**
(**[network, number of labelled frames, training iterations, train/test
error]**). Pose files kept the original video frame numbers. **[If the run report
names movement as their reader: They were read with movement [version]
(Sirmpilatze et al., https://doi.org/10.5281/zenodo.12755724).]**

### Trial timing

The first and last frame of each trial were marked manually in a frame-accurate
video player, defined as **[e.g. release of the mouse onto the maze]** and
**[e.g. entry into the escape box]**. Frame ranges included both endpoints, and
analysis stopped at the last frame within **[180]** s of the start. When
marking the end, the observer recorded whether the mouse had entered the escape
box; the software proposed entry for trials marked shorter than **[90]**% of this
limit, and the observer confirmed or corrected it. The time of
each frame was its presentation timestamp in the video file, relative to the
first frame **[or: frame number divided by X frames/s]**. All durations below
(smoothing windows, minimum visit duration, gap limits, latencies and speeds)
use this clock.

### Maze registration

The maze was located automatically in each video by fitting a geometric model
of the maze to the image. The model was a platform of radius 1 with **[40]**
holes of radius **[0.045]** equally spaced on a concentric ring. It was mapped
into the image by a planar homography `H = A·B·R` with 8 degrees of freedom:
an affine map `A` (5 parameters, describing the rim ellipse), a bounded
perspective term `B` (2 parameters, limited so that the whole platform stays in
front of the camera) and an in-plane rotation `R` (1 parameter). Because the
camera and maze did not move, one fit was used for the whole video. Fits were
made on a background image, the pixelwise median of **[25]** frames evenly
spaced from the first to the last frame, to suppress the moving mouse.

Fitting proceeded in stages. (A) Up to four candidate rim ellipses were found
from contrast-normalized edges, intensity-segmentation contours and Hough
circles. (B) For each candidate, the image was resampled into an
affine-rectified disk, and hole candidates were detected from dark-blob,
ring-gradient and Hough-circle cues. (C) A grid of perspective-tilt and rotation
hypotheses was screened and the best were refined by robust least squares
(soft-L1 loss). The residuals were the distance of the projected rim to image
edges, the offset of projected hole centres from one-to-one matched hole
candidates (Hungarian assignment), the distance of projected hole outlines to
image edges, a hole-darkness term at each projected centre, and weak
regularizers. Each fit was also restarted from the detected holes alone: the
tilt that places the candidates on a circle was estimated, the holes were
numbered in order around that circle, and a homography was fitted to them with
RANSAC; the better-scoring result was kept. If the quality score (below) was
under **[95]**, the search was widened (refreshed candidates, escapes from local
minima, further rim proposals and a second detection sensitivity) until this
score was reached or the options were exhausted.
(E) Finally, the homography was refitted to the detected hole centres alone
(RANSAC, then least squares on the inliers; at least 60% of the holes had to
agree). The rim was then located around this fit on the full-resolution image
as the strongest brightness edge along each of 360 rays, within ±1.5% of the
rim radius, and its median position gave the hole-ring radius of that video.
This estimate replaced the configured ring radius of **[0.88]** only when the rim
was found on at least 25% of the rays, its position varied by no more than 1.2%
of the rim radius (interquartile range), and it lay within 0.08 of the
configured radius **[omit if `estimate_ring_radius` was false]**. The refit replaced the stage-C
fit unless it ranked more than 0.5 points lower on the quality score or lost
automatic acceptance.
**[If used, (D) each opening was refined as a bounded five-parameter ellipse
with the homography fixed. Fitted outlines were compared in the maze plane
to account for perspective. We estimated shape or radius outliers from the
mean local correction of two agreeing adjacent holes. For a stretched opening
beside a missing fit, both measurements came from the unobstructed side.
Estimated outlines were marked as inferred, excluded from image
support and candidate matching, and used in the geometry for scoring.]**

Fit quality was scored from 0 to 100 as
`100 × (0.55·s + 0.30·c + 0.15·(1 − min(1, e)))`, where `s` is the fraction of
holes supported by the image (a matched candidate within 1.25 hole radii, or
edge and darkness evidence along the predicted outline), `c` is the fraction of
the projected rim within 3% of the rim's minor semi-axis (clipped to 3–8 px) of
an image edge, and `e` is the median offset of matched hole centres in hole
radii. Holes were matched to candidates one to one
within 2.2 hole radii. A fit was accepted automatically when it scored at least
**[90]**, its median hole offset was at most **[0.20]** hole radii, and at least
**[60]**% of the model's holes matched a detected hole. Every other fit was inspected in
the registration window and corrected or explicitly approved before analysis;
unapproved fits were not analysed. **[Report how many fits were accepted
automatically, corrected, or approved after inspection, and how fits were
checked visually, e.g. on the QC image saved for each fit
(`run_reports/maze_qc/`).]**

Holes were numbered from the hole nearest the horizontal axis to the right of
the maze centre in the image, proceeding **[clockwise]** **[or describe a
manually assigned hole 0]**. The escape hole was the hole nearest the
position clicked on a video frame.

### Maze-plane coordinates

All measurements were made in a rectified, top-down view of the maze floor
(the maze plane), obtained from the fitted homography. Maze-plane coordinates
are the model's coordinates rotated to match the image at the maze centre,
scaled so that the platform radius equals the geometric mean of the semi-axes
of the rim ellipse in the video, and centred on the maze centre. In this plane
the platform and holes are circles and a pixel covers the same distance
everywhere; for an overhead camera, maze-plane coordinates equal image pixels.
Pose keypoints were mapped into the maze plane before filtering. Distances were
converted to centimetres with a single factor, the platform diameter
(**[diameter]** cm) divided by the platform diameter in maze-plane pixels
**[or: distances are reported in maze-plane pixels]**. The homography rectifies
the floor only, so body parts above the floor keep a parallax offset that grows
with camera tilt and body height.

### Pose filtering and body centroids

Keypoints were rejected, in this order, when (i) their likelihood **[or: the
confidence score of the tracking software]** was below
**[0.20]** or a coordinate was missing; (ii) they lay outside the platform
enlarged by **[10]**% of its radius; (iii) on frames with at least three
remaining keypoints, they lay more than **[1.5]** body lengths from the median
position of those keypoints; or (iv) the movement from that keypoint's last
accepted position implied a speed above **[10]** body lengths/s. One body
length was **[50]** maze-plane pixels. Frames before the trial start provided
the speed history.

The anterior centroid was the weighted mean of the accepted **[snout, left
ear, right ear and thorax]** keypoints and the posterior centroid that of the
**[hip, left and right hind paws and tail base]**. Each keypoint was weighted
by its likelihood `p` as `w(p) = (f(p) − f(0)) / (f(1) − f(0))`, with
`f(p) = 0.30·σ(9(p − 0.35)) + 0.70·σ(50(p − 0.75))`, `σ` the logistic function,
and `w = 0` for `p < 0.20` **[or, with `keypoint_weighting: linear`, as
`w(p) = p`]**. When only one centroid was missing on a frame, it
was reconstructed from the other using the anterior-to-posterior vector of the
nearest frame within **[2]** s on which both were observed (the earlier frame on
ties); reconstructed centroids were never used for further reconstruction.
Frames on which both centroids were missing remained missing.

**[If you set limits for missing tracking: Trials were excluded when, within the
middle [95]% of the trial and after reconstruction, both centroids were missing
for more than [X] s in a row, or more than [Y]% of frames lacked one or both
centroids. Report how many trials were excluded in each group.]**

### Hole visits

On each frame, the distance from the anterior centroid to each hole centre and
the body angle (between the posterior-to-anterior vector and the
posterior-to-hole-centre vector) were calculated. A frame was a candidate visit
to a hole when this distance was at most the hole radius plus **[15]**
maze-plane pixels (**[X]** cm) and the body angle was below **[45]**°. Each
hole's binary trace was smoothed with a centred moving average over
**[0.4]** s, and frames with a mean of at least 0.5 were kept. Within the
trial, gaps of at most **[0.4]** s between visit frames to the same hole were
then filled, and visits shorter than **[0.4]** s were removed. When several
holes remained active on one frame, the hole with the smallest body angle was
kept, then the one with the shortest anterior distance; exact ties left the
frame unassigned. Visits shortened below the minimum duration by this step were
removed. Two visits to the same hole were rejoined when no hole was assigned
between them and that hole had been active on every frame in between before the
overlaps were resolved. The remaining runs of frames were the visits, ordered by
onset.

### Behavioral measures

Escape latency was the time from trial start to the onset of the first visit to
the escape hole (missing if none occurred). Trial duration was the time from the
start to the end frame, capped as above; it equals the latency to enter the
escape box only when the end frame was marked at entry. Trials in which the
observer recorded no entry, or in which the duration cap fell before the marked
entry, were marked as not escaped, and their trial duration is a censored entry
latency. Reference errors were
the number of different holes visited before the first escape-hole visit;
working errors were non-consecutive revisits to an already visited hole before
that visit (excluding consecutive revisits); and repetitive errors were
consecutive visits to the same hole, counted separately from working errors.
When the escape hole was never visited, all visits in the trial
were counted. Time spent at the escape hole and time spent at the other holes
were the summed durations of all visits to the escape hole, and to any other
hole, over the whole trial, each frame lasting until the next frame's
timestamp; they were missing when no trial frame had both centroids. The
first-hole angle deviation was the angle around the maze centre between the
first hole visited and the escape hole, measured along the shorter arc
(360°/**[N]** per hole position, 0–180°; 0 when the escape hole was visited
first, missing when no hole was visited). Distance travelled was the summed straight-line distance between
consecutive frames on which both centroids were available, using the midpoint
of the two centroids and bridging frames without tracking. Distance before
escape was calculated the same way up to the onset of the first escape-hole
visit. Average speed was total distance divided by the time between the first
and last such frames. **[If used: positions were first smoothed with a
Savitzky–Golay filter of order 2 over X s, or local quadratic regression for
variable frame intervals, without smoothing across tracking gaps.]**

### Software

Analyses used BarnesInsight **[version or commit; repository or archive DOI]**
with Python **[version]**, NumPy, SciPy, pandas, OpenCV and PyAV
**[versions, from the run report; add movement if it read the pose files]**.
Each analysis run saved a report of the effective settings, input files and their
hashes, software versions and the outcome for each video.

## Table 1. Default parameters

Values are the defaults of `default_project_config.yaml` and the registration
engine. Settings named in the first column can be changed in
`project_config.yaml`; the others are fixed in the code. Report the values you
used.

| Stage | Parameter | Default | Notes |
| --- | --- | ---: | --- |
| Timing | `frame_rate_mode` | variable | `variable`: per-frame presentation timestamps; `constant`: frame / `video_fps` |
| Timing | `video_fps` | 30 | frames/s, constant mode only |
| Timing | `max_trial_duration` | 180 | s after the start frame |
| Timing | `mouse_escaped_autocheck_fraction` | 0.9 | fraction of `max_trial_duration`; escape entry is proposed for shorter trials |
| Registration | `num_of_holes` | 40 | holes in the model |
| Registration | `ring_radius` | 0.88 | hole-ring radius / platform radius; starting value when estimated |
| Registration | `hole_radius` | 0.045 | hole radius / platform radius |
| Registration | `estimate_ring_radius` | true | read the ring radius from each video (stage E) |
| Registration | `use_background`, `background_method`, `background_samples` | true, median, 25 | background image for fitting |
| Registration | `sensitivity` | 1.0 | edge and hole detection sensitivity (0.25–3) |
| Registration | `optimize_template_radii` | false | also fit both radii freely |
| Registration | `initial_diameter_px`, `initial_orientation_deg` | not set | optional starting hints |
| Registration | `min_goodness_of_fit` | 90 | quality score needed for automatic acceptance |
| Registration | `auto_fit_target` | 95 | quality score at which the search stops (`min_goodness_of_fit`, if higher) |
| Registration | `hole_offset_tolerance` | 0.20 | hole radii; largest median offset for automatic acceptance |
| Registration | `min_matching_holes_ratio` | 0.60 | fraction of model holes matched, for automatic acceptance |
| Registration | Ring-radius estimate limits | 25%, 1.2%, 0.08 | minimum rays with rim found; maximum rim spread; maximum change |
| Registration | `refine_local` | true | per-hole ellipse refinement (stage D) |
| Pose filtering | `dlc_confidence_cutoff` | 0.20 | minimum likelihood, inclusive |
| Pose filtering | `maze_buffer_zone` | 0.10 | fraction of the platform radius added outside the rim |
| Pose filtering | `average_mouse_body_length` | 50 | maze-plane pixels |
| Pose filtering | `anatomical_coherence_body_lengths` | 1.5 | body lengths from the per-frame median keypoint |
| Pose filtering | `body_length_per_second_threshold` | 10 | body lengths/s (500 maze-plane pixels/s) |
| Centroids | `keypoint_weighting` | double_sigmoid | `double_sigmoid`: see text, zero below 0.20; `linear`: weight = likelihood |
| Centroids | `centroid_reconstruction_seconds` | 2 | s on either side; 0 disables |
| Tracking checks | `tracking_check_fraction` | 0.95 | middle fraction of the trial's frames that is checked |
| Tracking checks | `tracking_gap_warning_seconds` | 2 | s without either centroid that give a warning |
| Tracking checks | `tracking_gap_rejection_seconds` | not set | s without either centroid beyond which a trial is not scored |
| Tracking checks | `max_missing_orientation` | not set | fraction of checked frames without both centroids beyond which a trial is not scored |
| Visits | `hotspot_radius` | 15 | maze-plane pixels added to the hole radius |
| Visits | `critical_angle` | 45 | degrees |
| Visits | `smoothing_window_seconds` | 0.4 | s, centred; threshold 0.5 |
| Visits | `max_gap_seconds` | 0.4 | s, longest gap filled |
| Visits | `min_visit_seconds` | 0.4 | s, shortest visit kept |
| Distance | `trajectory_smoothing_seconds` | 0 | s; 0 disables smoothing |
| Distance | `physical_maze_diameter` | not set | cm; when not set, distances stay in maze-plane pixels |

## Notes for accurate reporting

- **Tracking software.** The default confidence cutoff and keypoint weighting were
  chosen for DeepLabCut's likelihood. If you used other software, report how you
  checked these settings, and track all groups with the same software and model.
- **Pixel settings depend on the camera.** `hotspot_radius` and
  `average_mouse_body_length` are in maze-plane pixels, which equal video
  pixels for an overhead camera. Their physical size changes with resolution
  and zoom, so report them in centimetres (pixels × platform diameter in cm /
  platform diameter in maze-plane pixels, recorded as `cm_per_maze_plane_px` in
  the run report) and keep them consistent across setups.
- **Missing tracking.** Frames without usable pose count as no visit, and
  distance bridges gaps between usable positions. `Notes` reports the share of
  trial frames with both centroids available after reconstruction, which is not
  the share observed directly. Report how much tracking was missing and any
  exclusions. If you exclude trials with `tracking_gap_rejection_seconds` or
  `max_missing_orientation`, set the limits before seeing the results and use the
  same ones for all groups.
- **Entry latency.** `Time_to_enter_escape_box` is the trial duration. It
  measures entry only if the end frame was marked at entry and the trial was
  not cut by `max_trial_duration`; `Escaped` records the observer's judgement
  of entry and is `False` when the cap fell first. Entry is not detected from
  tracking. Analyse entry latency with `Escaped` as the event indicator (for
  example, survival analysis) rather than averaging censored times. `Escaped`
  is missing for trials marked without the escape-box checkbox.
- **Registration checks.** The quality score is a screening aid, not a measure
  of accuracy. Report how fits were checked, and whether any were corrected or
  approved by hand (`Maze_registration_status`, `Maze_user_approved` and
  `Maze_manually_adjusted` in `all_indices.csv`).
- **Warnings.** The analysis notes, but does not exclude, trials in which both
  centroids are missing for more than `tracking_gap_warning_seconds` in a row or
  some frames lack a centroid pair (both within the middle 95% of the trial, set
  by `tracking_check_fraction`), trials without a marked start or end, frames
  with ambiguous hole assignment, and escape-hole clicks farther than
  `max(2 × hole radius, ½ × closest hole spacing)` from the nearest hole.
- **Precision.** Calculations use 64-bit floating point. Exported tables are
  rounded to 2 decimal places for geometry, positions, angles, distances and
  speeds, 1 decimal place for latencies and visit times, and 5 decimal places
  for timestamps. Measures that cannot be calculated are written as `NaN`.

## Information the software cannot supply

The final paper must also report:

- animals (strain, sex, age, source, housing), group allocation, sample size
  and ethical approval;
- maze dimensions, hole number and spacing, escape box, distal cues, lighting,
  aversive stimuli, cleaning, and the habituation and training schedule;
- camera, lens, mounting position, resolution, codec and frame rate;
- the pose-tracking software and model, labelled frames, training and
  evaluation, and pose quality control;
- the BarnesInsight version, configuration, calibration and any manual
  corrections to maze fits; and
- blinding, exclusion criteria, handling of missing data and the statistical
  analysis.
