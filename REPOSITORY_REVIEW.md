# Known limitations

Updated 2026-12-30. Open issues to keep in mind when interpreting results. Usage
is described in the [README](README.md) and [docs](docs/usage_reference.md), and
definitions in [METHODS.md](METHODS.md).

## Interpreting results

### Missing tracking changes what the measures mean

Frames without a usable anterior centroid count as "no visit" before smoothing
and gap filling. Distance connects the surviving positions across gaps, and
average speed includes the time spent in those gaps. Reconstructed and directly
observed centroids are not distinguished in the exported tables, and a
consistent but wrong pose can pass the confidence filters and seed the speed
filter.

What exists: trials without any usable centroid pair are refused; `Notes`
reports the share of frames in the middle 95% of the trial with a centroid pair
after reconstruction; and a warning, also saved in `Notes`, flags gaps of more
than 2 s with both centroids missing in that part. Projects can refuse trials
with `tracking_gap_rejection_seconds` and `max_missing_orientation`, but both are
off by default because no limits have been validated. Reconstructed positions
count as tracked in all of these, so their share still needs an agreed
quality-control rule, as do uncertain visits and the inclusion criteria for
distance and speed.

### Confidence scores of other tracking software

The defaults of `dlc_confidence_cutoff` (0.20) and `keypoint_weighting`
(`double_sigmoid`) were chosen for DeepLabCut's likelihood. Scores of other
software are used as they are, but the same number need not mean the same
certainty, so these defaults may keep too many of its keypoints or too few. Check
the centroids in review videos before relying on the scores, and use one tracking
software, one model and the same settings for all groups of a study.

Reading SLEAP, NWB and COCO files is covered by synthetic tests: the same tracking
gives the same results in every format. The SLEAP reader was also tried on sample
files published with SLEAP. No format other than DeepLabCut's has been tested yet
on real Barnes maze recordings.

### Escape entry is the observer's judgement

`Time_to_enter_escape_box` is the time from the marked start to the marked end,
capped at `max_trial_duration`. Whether the mouse entered the escape box is not
detected from tracking: a mouse waiting at the hole and one that has just gone
in look almost the same. It is recorded by the person marking the trial, with
the **Mouse entered the escape box** checkbox, and reported as `Escaped`. The
checkbox is ticked automatically when the marked trial is shorter than 90% of
`max_trial_duration` (`mouse_escaped_autocheck_fraction`). That is a guess from
the trial's length, so confirm it: untick it for a trial that ended early without
entry.

> **Watch for:** if the mouse enters during the last 10% of the limit, you must check the box
> yourself. Otherwise the trial is saved as not escaped.

Use `Escaped` as the event indicator when treating the latency as censored. Two
cases remain to watch: `Escaped` is `NaN` for trials marked before this option
existed (fill the `escaped` column of `video_config.csv` by hand, or re-mark),
and a trial capped before its marked end reports `Escaped` = `False`, with a
note, because the entry lies outside the scored time.

### Body parts above the floor and pixel settings

The maze plane rectifies the floor only. Keypoints on the mouse's body sit
above the floor, so on oblique cameras they keep a parallax offset that grows
with tilt and body height. `hotspot_radius` and `average_mouse_body_length` are
in maze-plane pixels, which equal video pixels for an overhead camera: their
physical size changes with resolution and zoom, so projects mixing camera
setups should check them for each setup or convert them from centimetres.

### Validation against manual scoring

Maze registration was checked on median backgrounds from 372 videos of three
setups (see [maze registration](docs/maze_registration.md#how-the-fit-works)),
and the analysis is covered by synthetic tests. Hole visits, errors and
latencies have not yet been compared with manual scoring on a labelled set of
real recordings. `workflow.annotate_errors` and `Parameter_screen.ipynb` let you
make that comparison for your own videos. A small set of representative,
hand-scored videos should be kept and re-checked whenever scoring code changes,
including variable-rate videos and strongly oblique cameras.

Hand scores are not a ground truth either: people differ, and one person's
judgment can be biased or drift within a video. Settings tuned to them can copy
those habits. The parameter screen is therefore an aid for choosing settings and
should not decide them on its own. Its automated tests use simulated videos only.

## Software

### Speed and memory

Stationary maze geometry and scoreboard layouts are cached across frames, so
rendering a 2-minute 1080p review video is dominated by video decoding, overlay
blending, and H.264 encoding rather than redrawing maze geometry every frame.
`_merged.csv` has `frames × (holes + 1)` rows, about 16 MB for a 2-minute trial
with 40 holes, because the fixed maze geometry is repeated on every frame.
Maze geometry is expanded for every frame from 0 to the trial end, because
frames before the trial give the speed filter its history. `detect_mazes`
processes up to two videos concurrently by default (`max_workers=2`; pass
`max_workers=1` to reduce memory use).

### Stopping batch steps

Long tasks in the registration and perspective windows—including saving
detections (`Save to Detections` and `Save all detections`)—run in the
background and can be cancelled where applicable. The notebook steps
(`detect_mazes`, `run_project`, `annotate_processed_videos`) can only be
stopped by interrupting the kernel (`detect_mazes` cancels queued and in-flight
worker tasks cleanly); running the step again with resume then finishes the
remaining videos.

### Older outputs have limited provenance

New analyses record their settings, input fingerprints, code hashes and
outputs, and each `run_project` call saves a run report. Outputs made before
these records existed are checked for consistency before reuse, but their
original settings cannot be recovered; the run report marks them
`original_parameters_unknown`. Re-run them when their settings are uncertain.
Video files are fingerprinted by path, size and modification time; pose and
maze files are also hashed. Reports are not data archives or environment locks,
and a project-wide run is not a single transaction: after an interrupted run,
resume it before combining results.

### Reserved settings

`escape_box_detection_mode` and `escape_box_marker_names` are kept for a
planned option to locate the escape box from a DLC landmark. They have no
effect yet; the escape hole is selected by hand.
