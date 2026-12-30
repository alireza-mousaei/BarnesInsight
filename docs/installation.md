# Installation and platform checks

Use Python **3.12**. The same pinned `requirements.txt` works on Windows
x64, Ubuntu x64, and macOS 14 or newer on Apple silicon or Intel; pip selects
the platform's wheel. Intel Macs are not part of the
[test matrix](#github-actions). Other Python versions and architectures are not
covered by this setup. Run commands from the downloaded repository folder.

## With Anaconda or Miniconda

This installs Python and the FFmpeg command-line tools in one environment:

```sh
conda create -n barnesinsight -c conda-forge python=3.12 ffmpeg
conda activate barnesinsight
python -m pip install --only-binary=:all: -r requirements.txt
jupyter lab
```

Open `Analysis_workflow.ipynb` in Jupyter Lab. The tracking software itself is
separate: this environment reads existing
[tracking files](usage_reference.md#tracking-files) without DeepLabCut or SLEAP.

## Updating BarnesInsight

After downloading a new version, install its requirements again, in the
environment that Jupyter uses and from the new folder:

```sh
python -m pip install --only-binary=:all: -r requirements.txt
```

If you use `install.py` instead of Conda, run it again in the new folder. Then
restart any open notebook kernel, or it keeps using the old code.

**From version 1.0.1 or earlier**, remove `opencv-python` before you install the
requirements (`install.py` does this for you):

```sh
python -m pip uninstall -y opencv-python
```

`opencv-python-headless` replaces it, because movement needs that package. It is
the same version of OpenCV without its own windows, which BarnesInsight does not
use. Both packages install the same files, so removing `opencv-python` later would
break the new one.

Install the same pinned versions on every computer you use. Other versions can
stop a step with an error or change results slightly: OpenCV 5, for example, can
move a maze fit by a fraction of a pixel. Fit all mazes of a study with one
version.

An update does not change your projects. Your settings, selections and maze files
are kept. The next `run_project` with resume scores every video again, because
results record the toolkit version.

## Without Conda

Install Python 3.12 and FFmpeg first. FFmpeg's `ffmpeg` and `ffprobe`
must both be on `PATH`; PyAV's bundled libraries do not supply these commands.

| System | FFmpeg installation |
| --- | --- |
| Windows | `winget install --id Gyan.FFmpeg --exact`, then reopen the terminal |
| macOS with Homebrew | `brew install ffmpeg` |
| Ubuntu 24.04 | `sudo apt-get update` then `sudo apt-get install ffmpeg libegl1 libopengl0 libxkbcommon-x11-0 libxcb-cursor0 libpulse0 libasound2t64` |

Check `ffmpeg -version` and `ffprobe -version`. If using another installation
method, ensure both commands are available in the terminal used below.

On Windows, in PowerShell:

```powershell
py -3.12 install.py
.\.venv\Scripts\python.exe -m jupyterlab
```

On macOS or Linux:

```sh
python3.12 install.py
.venv/bin/python -m jupyterlab
```

`install.py` creates `.venv` beside the script, installs the shared requirements
using wheels, and checks dependency consistency. It can be rerun to complete an
interrupted installation.
It refuses to reuse an ordinary directory or an environment with a different
Python minor version. `--environment /path/to/environment` chooses another
location. Installing Python packages does not change project data or settings.

On Apple silicon, use native arm64 Python or Conda; an Intel Python launched
under Rosetta installs Intel wheels. The CI matrix checks native arm64 macOS.
Desktop Ubuntu needs the libraries in the table for Qt/OpenCV; the offscreen
setting used by CI is not needed when opening the GUI normally.

## Tests

The default environment includes H5 support, the notebook, GUIs, and PyAV
(perspective export, H.264 review videos and exact frame previews). To install
the test requirements and run every check:

```sh
python3.12 install.py --test
.venv/bin/python scripts/run_checks.py
```

On Windows use `py -3.12 install.py --test` and
`.\.venv\Scripts\python.exe scripts/run_checks.py` instead. In an already active
Conda environment, install `requirements-dev.txt` with pip and run
`python scripts/run_checks.py` directly.

The test runner uses Qt's offscreen mode and creates `test-results/` with the
test log, a JSON summary, Python/platform details, the complete resolved package
list, and FFmpeg/ffprobe versions. Failed tests or skipped features fail the CI
check. Passing headless tests does not replace reviewing playback and exported
annotations on representative experimental videos.

## GitHub Actions

`.github/workflows/ci.yml` runs on pull requests, pushes to `main`, and manual
dispatch from the Actions tab. If GitHub Actions are turned off for the
repository, run `scripts/run_checks.py` on each platform instead. Its matrix is:

| Runner | Architecture | Python |
| --- | --- | --- |
| `ubuntu-24.04` | x64 | 3.12 |
| `windows-2022` | x64 | 3.12 |
| `macos-15` | Apple silicon arm64 | 3.12 |

GitHub's [runner reference](https://docs.github.com/en/actions/reference/runners/github-hosted-runners)
describes these labels. CI installs FFmpeg/system libraries, calls the same
installer, runs every test including PyAV, and uploads diagnostics
even when tests fail. Results are kept for 14 days. Matrix failures do not
cancel other platforms; a newer run replaces an older run on the same branch.

## Updating dependencies

Maintain direct dependency pins in `requirements.txt` and the PyAV pin in
`requirements-perspective.txt`; `requirements-dev.txt` installs the same
runtime set for CI. These files are shared across platforms; validate
major-version upgrades (such as pandas 3) across the full CI matrix before
updating pins.

movement depends on `opencv-python-headless`. Pin that package, not
`opencv-python`: both install the `cv2` module, and pip would install them side by
side.

Change pins in a branch and require the complete CI matrix to pass before
merging. Direct pins do not lock transitive dependencies or system FFmpeg;
archive the resolved package inventory and platform/tool versions from the
test artifacts or analysis run reports when preserving an analysis environment.
