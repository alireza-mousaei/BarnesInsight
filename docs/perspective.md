# Barnes Maze Perspective

A standalone PyQt6 editor for correcting the perspective of a stationary-camera
Barnes maze recording. It provides a live original/corrected preview, draggable
control points, a video frame slider, and optional video and DeepLabCut CSV
exports. Existing DLC tracking can be reused.

You do not need this tool to analyze recordings filmed at an angle. The
analysis workflow fits the maze with a perspective model and scores every trial
in a rectified view of the maze floor automatically (see
[maze registration](maze_registration.md) and
[the maze plane](usage_reference.md#the-maze-plane)). Use this editor when you
want corrected videos or DLC files for other purposes, or for a maze layout the
automatic fit does not support.

## Install and run

Use Python 3.12. In the Python environment where you want to run it:

```bash
python -m pip install --only-binary=:all: -r requirements.txt
python barnes_perspective.py "path/to/video.mp4"
```

Or run `python barnes_perspective.py` and select **Open video** in the window.

The shared BarnesInsight requirements provide the GUI, data dependencies,
and `av` (PyAV) for MP4 export. See the [installation guide](installation.md). A
DeepLabCut installation is not required. The requirements install headless OpenCV.
The editor also works with other OpenCV distributions, but install only one in a
given environment.

## Choose how to mark the maze

| Mode | Mark on the original | Adjust on the corrected view | Best use |
| --- | --- | --- | --- |
| **Hole landmarks** | Four identifiable hole centers with known positions in the ring | Ring radius, orientation, output dimensions, numbering direction | A single ring of equally spaced holes |
| **Free perspective** | Four source control points | The four matching destination points | Manual perspective adjustment or a different maze layout |

### Hole landmarks

1. Open a video and select a clear reference frame with the frame slider. The
   controls use zero-based video frame numbers.
2. Enter the number of holes, initially **40**.
3. Choose four widely separated holes. On a 40-hole ring, holes **1, 11, 21, 31**
   are spaced by quarter turns. Hole numbering here is one-based; you can choose
   any physical hole as hole 1 and count around the maze. If you already have
   established hole IDs, use those instead.
4. Click **Click A → B → C → D**, then click the centers of your four selected
   holes in the **original** view. Alternatively, drag the colored handles or
   type their original pixel coordinates in the table.
   To reposition the entire selection, drag its central **+** marker in the
   original view. All four points move by the same offset, preserving the
   ring's shape and orientation. The group stops at the image boundaries.
5. Enter the corresponding hole number in each row of the table. Keep the
   selected points in cyclic order around the maze. By default, output numbering
   increases clockwise from the top; select counterclockwise numbering if needed.
6. Inspect the predicted positions of **all** the other holes in the original
   view. They should follow the visible holes. Refine your clicks if they do not.
   The corrected preview should show a circular ring with even hole spacing.
7. Adjust output size, hole-ring radius, and output rotation as desired. The
   radius is a percentage of the shorter output dimension, not a physical unit.
8. Select **Save correction**. Save a corrected PNG if you want a reference
   image. The overlays are excluded from exported images.

Actual known quarter-turn holes are better landmarks than the apparent top,
right, bottom and left extrema of the outer ellipse. Those extrema are not
generally projections of four equally spaced physical points.

The predicted holes are geometric guides, **not independent detections**. Four
landmarks determine the transformation exactly, so alignment at the selected
four points does not by itself validate the rest of the maze. Check other holes
around the entire ring. This mode assumes one planar, equally spaced ring; use
free perspective if that assumption does not describe your maze.

### Free perspective

Select **Free perspective**. The initial source controls are the four image
corners, in perimeter order: top-left, top-right, bottom-right, bottom-left.
Move the controls on the original and/or corrected view. Each letter is a matched
pair: original A will appear at corrected A, and similarly for B, C and D.

Moving destination points outside the output canvas is allowed, which lets you
stretch the image and crop its edges. Zoom out to reach them. Crossed,
duplicate, concave, and nearly collinear controls disable export until corrected.
Switching editing modes resets the points, so save a correction first if you
want to keep it.

## Navigate

- Mouse wheel: zoom the view under the pointer.
- Drag the image background: pan. Drag a colored handle: move that control point.
- Drag the central **+** marker in the original view: translate all four source
  controls together in either editing mode. The marker remains the same visible
  size when zooming, and is hidden during sequential landmark placement.
- **Fit both views**: reset both views to fit their canvases.
- Frame slider or frame-number box: choose a reference/check frame.
- Left/right arrow keys: step one frame; Space: play/pause, when not editing a
  numeric field.
- Escape: cancel sequential landmark placement.

Preview playback uses the reported average frame rate and may run slower if
rendering takes longer than the frame interval. The transformation is fixed
throughout the recording; scrubbing does not recalibrate it.

## Open the next video with the current correction

Opening another video in the same editor window retains the current source
selection, editing mode, destination points, output dimensions, hole numbers,
ring radius, rotation, numbering direction and guide settings. For matching
source dimensions, the transformation stays exactly the same. If dimensions
change, source landmarks scale proportionally using pixel-center coordinates;
the output canvas and destination layout stay as configured.

The new video starts at frame zero. Check the landmarks against it and drag the
central **+** or individual handles as needed. **Reset** starts a fresh selection;
opening a new file does not. A new editor session starts with the normal defaults;
save/load a correction JSON to retain a correction between sessions.

## Outputs and reuse

### Correction JSON

The saved JSON includes:

- `H`: 3×3 mapping from **original video pixels to corrected pixels**.
- `H_inverse`: mapping in the other direction.
- `source_points`, `destination_points`, and `[width, height]` in `output_size`.
- Hole-layout settings, source dimensions, and the reference frame.

Coordinates use pixel centers, an origin at the top-left, x increasing rightward,
and y downward. Output coordinates and distances remain in pixels until you
calibrate a physical dimension. Load a saved correction with the toolbar or:

```bash
python barnes_perspective.py "another_video.mp4" --calibration "correction.json"
```

Reuse it only when the camera **and maze** have the same position, orientation,
framing, and video dimensions. Matching dimensions are checked automatically;
matching camera/maze placement still needs a visual check. Videos with
rotation metadata, such as phone recordings, are shown, corrected and exported
upright, in the orientation DeepLabCut tracks them. A correction made for such
a video before version 1.0.1 is refused; make it again.

### Existing DLC CSV

Select **Transform DLC CSV**, choose the original CSV or H5 corresponding to this video,
and save under a new name. The original is preserved. Only files in DeepLabCut's
layout can be transformed. With other tracking software, such as SLEAP, track the
corrected video instead.

The suggested filename is **video base name + `_corrected` + `DLC_suffix` +
`.csv`**, using `DLC_suffix` from the repository's `default_project_config.yaml`.
For `trial.mp4` and `DLC_suffix: "_DLC"`, this is `trial_corrected_DLC.csv`.
The suffix is appended exactly as configured, including any leading underscore.
The save dialog starts beside the selected original CSV; you can choose another
filename or directory. The original CSV's basename does not determine this name.
The output is always CSV. H5 input uses PyTables, included in the shared requirements;
a CSV with the same input basename takes precedence over H5, including when
an H5 path is selected. An invalid preferred CSV is reported without falling
back to H5.

- Standard three-row DLC headers and four-row multi-animal headers are supported.
- Every matching x/y pair is transformed, including multiple scorers or animals.
- Frame rows, index, and likelihood values are retained; no confidence filtering
  or clipping to the canvas is performed.
- Missing/nonfinite coordinates remain missing; a point on the projective
  horizon also becomes a pair of NaNs.
- CSV files do not contain reliable source video dimensions, so you must select
  the tracking file produced from the same original video coordinate system.

Use the corrected coordinates together with the **corrected maze geometry**.
Transform individual bodypart detections before calculating weighted centroids,
angles, speeds, or distances. A projective transformation and averaging do not
generally commute. Apply the correction only once.

You can use the matrix directly in an existing pipeline:

```python
import json
import cv2
import numpy as np

with open("correction.json", encoding="utf-8") as f:
    correction = json.load(f)

H = np.asarray(correction["H"], dtype=float)
width, height = correction["output_size"]
corrected_background = cv2.warpPerspective(background, H, (width, height))

# For finite individual keypoint coordinates, with shape (N, 2):
points = np.asarray(original_xy, dtype=np.float64).reshape(-1, 1, 2)
corrected_xy = cv2.perspectiveTransform(points, H).reshape(-1, 2)
```

### Corrected video

**Export video** produces an H.264 MP4 without guide overlays. The **Export
settings** panel controls quality (default 14), spatial interpolation (default
Cubic; Linear and Lanczos4 are also available) and encoder speed (default Fast).
Lower quality-number settings request higher quality and larger files; the
achieved quality depends on the encoder. Corrected PNG export uses the selected
spatial interpolation too; the interactive preview uses Linear for speed.

The exporter tries NVIDIA `h264_nvenc` encoding when it can initialize the GPU,
otherwise it uses CPU `libx264`. The quality value is CQ for NVENC and CRF for
libx264. Inverse-warp maps are precomputed and reused for every frame through
OpenCV `remap`; GPU acceleration applies to encoding, not that spatial warp.
It exports the first video stream and **omits audio and other streams**.
Use even output dimensions for H.264 export.

The exporter retains decoded frame order/count and relative presentation
timestamps, including variable frame intervals. It shifts the first frame's
timestamp to zero and does not insert or drop frames to force a constant frame
rate. Files with missing or non-increasing frame timestamps are rejected rather
than silently assigned artificial timing. Source frames must have the dimensions
used for calibration. Final files are replaced only after successful export;
cancellation removes partial output.

For a custom pipeline that can detect holes on a reference image and transform
coordinates, exporting an entire video is optional. The existing BarnesInsight
analysis workflow still reads its maze geometry from the video: follow the
project workflow below when using it. If you rerun DLC on an exported video,
inspect tracking quality on the new images before relying on the results.

## Use with an existing BarnesInsight project

This editor is a companion tool. Loading its JSON does not automatically alter
`project_config.yaml`, `video_config.csv`, or analysis outputs.

1. Save the correction and export the corrected video.
2. Use **Transform DLC CSV** to transform the corresponding original tracking
   file. You do not need to rerun DeepLabCut.
3. Put the corrected video and corrected CSV in a separate project, preserving
   the originals. For a configured `DLC_suffix: "_DLC"`, a matching example pair is
   `trial_corrected.mp4` and `trial_corrected_DLC.csv`. Alternatively, give the
   corrected CSV's path in the `dlc_file` column of `video_config.csv`.
4. Reuse original start/end frame numbers if desired: export preserves frame
   order/count. Select the escape hole again in the corrected view; saved escape
   coordinates from the original image are in a different coordinate system.
5. Recheck `average_mouse_body_length`, `hotspot_radius` and the other pixel
   settings for the corrected resolution. Regenerate maze detections,
   centroids, and analysis results from the corrected pair.
6. For a variable-rate source, keep `frame_rate_mode: variable` so the workflow
   uses the corrected video's retained presentation timestamps.

The CSV converter understands standard single- and multi-animal DLC headers;
the existing single-animal analysis workflow retains its own input requirements.

## Practical limits

The correction describes the flat maze surface. It cannot reconstruct hidden
detail, remove height-related parallax from elevated bodyparts, or correct lens
distortion. Manual landmark accuracy limits geometric accuracy. Keep the
original recordings and tracking results so that you can revise the correction.

The application was checked with synthetic perspective-distorted maze imagery,
three-/four-row DLC CSVs, calibration save/load, GUI point placement, and
variable-frame-rate video export. Test its alignment on representative frames
from your recordings before using a correction throughout a dataset.
