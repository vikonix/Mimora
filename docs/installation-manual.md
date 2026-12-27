# Manual installation

This file carries the from-source install, the pipx and pip installs of the
published package, and the platform-specific steps behind them. It is the last
of four ways to install Mimora, and the one to read when you want to run each
command yourself, or to fix one piece of a setup that the others left
incomplete:

1. **Quick install** (recommended) - see [Quick
   install](../README.md#quick-install-recommended) in README.
2. **From PyPI** - with uv, see [Install from
   PyPI](../README.md#install-from-pypi) in README; with pipx or pip, see
   [pipx and pip](#pipx-and-pip) below.
3. **From a clone with `install.py`** - the same steps as here, automated and
   logged; see [Installation from a clone](installation-from-clone.md).
4. **By hand** - this file.

The sections below are independent of each other. The Python dependencies are
the first one; everything after it is a native piece that pip cannot supply
(espeak-ng, tkinter, PortAudio), a platform quirk (emoji fonts, the CUDA build of
PyTorch), or a component that is downloaded rather than installed (the
llama-server binary, the GGUF chat model). The last two arrive on the first
start of the app as well, which is why they are steps and not requirements.

Hardware stays in README, under [Requirements](../README.md#requirements), and
the Python version under [Install from PyPI](../README.md#install-from-pypi). The
model list is in [Technical details](technical-details.md#models).

---

## pipx and pip

The published package, installed with another tool than uv (the uv way is in
[Install from PyPI](../README.md#install-from-pypi) in README). On Linux the
system packages listed there are needed in the same way.

**[pipx](https://pipx.pypa.io/stable/installation/)** gives the same result as
uv except for the CUDA build of PyTorch: an index cannot be named in a published
package's metadata, so on Windows with an NVIDIA card the CUDA build is a second
command.

```powershell
pipx install --python 3.12 mimora
pipx runpip mimora install "torch<2.16" --index-url https://download.pytorch.org/whl/cu128 --force-reinstall
```

**pip** works too, into a virtual environment of Python 3.11 or 3.12:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux

pip install mimora
mimora
```

pipx and pip stop at 3.12 for now. The speech synthesizer (kokoro and misaki,
up to 0.9.4) declares `requires-python <3.13`; pip respects that bound and
finds no version for 3.13 or 3.14. uv ignores the upper bound of a dependency,
which is why the uv installs can use 3.14. A clone is the exception: there pip
gets `--ignore-requires-python` (see [Python dependencies](#python-dependencies)).

Upgrade and uninstall with pipx:

```bash
pipx upgrade mimora
pipx uninstall mimora
```

---

## Options of the install scripts

`install.ps1`, `install-macos.sh` and `install-linux.sh` (the [quick
install](../README.md#quick-install-recommended)) read two environment
variables:

- `MIMORA_VERSION` - install this exact version, for example `1.3.0`, or a
  pre-release that a plain install does not take. After an exact version,
  `uv tool upgrade mimora` does not upgrade: run the script again, with the new
  version in the variable, or without it for the newest normal version.
  The newest script is written for the newest version. For an older version,
  take the script from the release of that version:
  `https://github.com/vikonix/Mimora/releases/download/v<version>/`.
  A pre-release has no release of its own: use the scripts of the newest
  release.
- `MIMORA_NO_SHORTCUT` - any value: no Start menu shortcut (Windows), no
  `~/Applications/Mimora.app` (macOS) and no application menu entry (Linux).

The variable has to reach the script, not the download command:

```powershell
# Windows (PowerShell)
$env:MIMORA_VERSION = "1.3.0"
irm https://github.com/vikonix/Mimora/releases/latest/download/install.ps1 | iex
```

```bash
# macOS (on Linux: wget -qO- instead of curl -LsSf, and install-linux.sh)
curl -LsSf https://github.com/vikonix/Mimora/releases/latest/download/install-macos.sh | MIMORA_VERSION=1.3.0 sh
```

The Windows Setup file takes no options: it always installs its own version.

`install.sh` in a release only prints the command for your platform. It stays
so that the old one-line command does not fail without a message.

When Mimora is already installed, the scripts first install the new version
with the same options into a temporary folder next to the uv tools folder
(`<uv tool dir>-mimora-trial`). They replace the installed Mimora only when
that works. When uv makes the environment again (for example for another
Python), it deletes the old one before the new one is complete, so without this
check a failed update could leave no Mimora at all. The check fills the uv
cache, so the real installation after it downloads nothing again. The check
and the messages of uv go to `logs/install.log` in the
[data directory](technical-details.md#where-mimora-keeps-your-files). An
interrupted check leaves its folder; the next run deletes it. A first
installation has no check. When an installation fails, see
[Troubleshooting](troubleshooting.md#if-the-installation-fails).

---

## Python dependencies

```bash
# 1. Clone
git clone https://github.com/vikonix/Mimora.git Mimora
cd Mimora

# 2. All dependencies in one step
#    The list lives in [project.dependencies] in pyproject.toml and covers both
#    pronunciation engines. No separate per-engine install is needed.
#
#    Editable (-e), because this is a clone: a plain `pip install .` would copy
#    the code into site-packages, leaving a second copy that your edits do not
#    reach. Editable also keeps Mimora in "source tree" mode, so config/, models/
#    and logs/ stay in the project directory rather than moving to the OS
#    user-data directory (see mimora/paths.py).
pip install -e .
```

On Python 3.13 and 3.14, add `--ignore-requires-python`:
`pip install -e . --ignore-requires-python`. The speech synthesizer (kokoro and
misaki, up to 0.9.4) declares `requires-python <3.13`, and without the flag pip
stops with `resolution-too-deep`. `install.py` adds the flag itself. The bound
is older than the packages: they work on 3.14, which is how the uv installs use
them there (see [pipx and pip](#pipx-and-pip)).

The offline translator (NLLB-200) needs no extra step - its dependencies
(`transformers`, `sentencepiece`) are in that same list.

On Windows with an NVIDIA card, add the CUDA build of `torch` afterwards (see
[GPU support](#gpu-support)): PyPI's `torch` is CPU-only there. On
Linux PyPI already serves a CUDA build, and macOS has no CUDA at all.

## espeak-ng (no separate install needed)

Both pronunciation engines phonemize the target text with **espeak-ng**, through
`phonemizer`. It arrives with the dependencies: the `espeakng-loader` wheel
carries the espeak-ng shared library and its data, and Mimora registers both
with `phonemizer` before the first phonemization. Nothing to install by hand,
and nothing to put on `PATH`.

To see which one your environment will use:

```bash
python -m pronunciation.common.espeak
```

Run it **with the virtual environment activated**, or call the interpreter by
path (`.venv\Scripts\python.exe -m ...`). It answers for the interpreter that
runs it, so a bare `python` outside the environment reports on a different
Python than the one that runs Mimora. `install.py` reports the same thing in
its espeak-ng step and is immune to this, because it invokes its own
interpreter explicitly.

Note also that `phonemizer` loads a shared **library**, not the `espeak-ng`
executable, so `espeak-ng --version` answering on the command line says nothing
about whether Mimora can use it.

**A system espeak-ng is still a valid setup** - it is the fallback when the
wheel is missing, which is how a standalone install of `pronunciation/phoneme/`
or `pronunciation/acoustic/` can work:

- **macOS** - `brew install espeak-ng`
- **Linux** - `sudo apt-get install espeak-ng`
- **Windows** - download and run the installer from the [espeak-ng releases](https://github.com/espeak-ng/espeak-ng/releases), then set **both** of these environment variables. One is not enough: `phonemizer`'s own search looks for `espeak-ng.dll` while the installer writes `libespeak-ng.dll`, and the data directory is never found beside the library, because `phonemizer` copies the DLL to a temporary directory before loading it.

  ```
  PHONEMIZER_ESPEAK_LIBRARY   = C:\Program Files\eSpeak NG\libespeak-ng.dll
  PHONEMIZER_ESPEAK_DATA_PATH = C:\Program Files\eSpeak NG\espeak-ng-data
  ```

Switching espeak-ng versions is not free: the scoring calibration was fitted
against the transcription of the bundled build, which is why `espeakng-loader`
is pinned to a minor in `pyproject.toml`.

## Tk on Linux (tkinter)

`tkinter` is not a package on PyPI. It is a standard-library module that exists
only if the interpreter was built against Tcl/Tk, and Debian and Ubuntu ship
that part separately, so a system Python without it fails at `import tkinter`
no matter how many pip requirements succeed:

```bash
sudo apt-get install python3-tk        # Debian / Ubuntu
sudo dnf install python3-tkinter       # Fedora
sudo pacman -S tk                      # Arch
```

The package installs into the base interpreter's stdlib, which every virtual
environment built from it sees directly (a venv isolates `site-packages`, not
the stdlib), so the module becomes importable at once: nothing to reinstall and
no environment to recreate.

Which machines need it: `install-linux.sh` and the Linux command in README ask
uv for the system Python (`--python-preference system`), so they need the
package above. The Python build that uv downloads (python-build-standalone)
carries Tcl/Tk inside, but its Tk has no Xft (see [Emoji icons on
Linux](#emoji-icons-on-linux-mic-button-shows-a-blank-box)).
`--managed-python` forces that build and needs no root, but the text is not
smoothed, and it does not help with PortAudio below.

On macOS the python.org installer bundles Tcl/Tk and Homebrew Python does not;
there the package is `python-tk@<version>`, matching the interpreter in use.

## Audio on Linux (PortAudio)

`sounddevice` is a wrapper around the native **PortAudio** library. Its Windows
and macOS wheels ship that library inside; its Linux wheels do not, so without
the system package every import fails with
`OSError: PortAudio library not found` - including the one in
`mimora/detect_hardware.py`, which is why `install.py` checks for it up front:

```bash
sudo apt-get install libportaudio2     # Debian / Ubuntu
sudo dnf install portaudio             # Fedora
```

If the library is installed but the app finds **no audio devices** (the
installer prints `0 input / 0 output`), the usual cause is the backend rather
than the library: Debian and Ubuntu up to 24.04 build PortAudio with the ALSA
backend only, while WSL and most desktop setups route audio through PulseAudio.
Check it with

```bash
ldd "$(ldconfig -p | grep -m1 portaudio | awk '{print $NF}')" | grep pulse
```

An empty answer means no PulseAudio backend. Two known ways out: install
`libasound2-plugins` and point ALSA's default device at pulse
(`pcm.!default pulse` in `~/.asoundrc`), or rebuild PortAudio from source with
`./configure --with-pulseaudio`.

Ubuntu 26.04 builds PortAudio with the PulseAudio backend. There the opposite
can happen: with no sound server running (a server, a container, a WSL without
WSLg), PortAudio does not start at all, and the import of `sounddevice` fails
with `PulseAudio_Initialize: Can't connect to server`. A desktop always runs a
server (PipeWire or PulseAudio), so this concerns machines without one.

## Emoji icons on Linux (mic button shows a blank box)

The mic/record button (`mimora/ui.py` `draw_mic_button`) draws its state icons
(`🎤` `🔴` `🔊` `⌛` `⚡`) as text on the Tk canvas, using the platform font
(`mimora/ui_theme.py`, `"DejaVu Sans"` on Linux). DejaVu Sans covers `⚡`/`⌛`
(older BMP symbols) but not `🎤`/`🔴`/`🔊` (astral-plane emoji), so on a fresh
Linux install those three render as a blank/tofu box instead of the icon -
it can look like the mic and speaker icons are simply missing.

Fix: install a **monochrome** emoji font so Tk can render the glyphs as normal
vector outlines (Tk canvas text cannot render color/bitmap emoji fonts like
`fonts-noto-color-emoji`, which is the one `apt` installs by default):

```bash
sudo apt install fonts-symbola   # in Ubuntu's universe repo; enable it first if missing:
                                  # sudo add-apt-repository universe && sudo apt update
fc-cache -f -v
```

Then restart Mimora.

This works only with a Tk that uses Xft, which is the Tk of a system Python
with `python3-tk`. The Python build that uv downloads (python-build-standalone)
has a Tk without Xft: it sees only the fonts of the X server, so the icons stay
blank with the font installed, and the text is not smoothed.
`install-linux.sh` and the Linux command in README ask for the system Python
for that reason; uv uses its own build only when the system has no Python 3.12
to 3.14.

## GPU support

Whether you need this step depends on your platform. PyPI serves **CPU-only**
`torch` on Windows and macOS and a **CUDA-enabled** build on Linux, and macOS has
no CUDA at all - so this section is about **Windows with an NVIDIA card**, which
is the one combination that gets a CPU wheel it did not want. Mimora says so at
startup if it happens: the app still works, Wav2Vec2 and speech synthesis are
just several times slower.

- **PyTorch** - install a CUDA build (other CUDA versions: see [pytorch.org](https://pytorch.org/get-started/locally/)):
  ```powershell
  python -m pip install "torch<2.16" --index-url https://download.pytorch.org/whl/cu128 --force-reinstall
  ```

  With **uv** this is one flag instead - it reads the installed driver and picks
  the matching PyTorch index itself, falling back to CPU when there is no GPU:
  ```powershell
  uv tool install mimora --python 3.14 --torch-backend auto
  # or, equivalently:
  # UV_TORCH_BACKEND=auto uv tool install mimora --python 3.14
  ```
  Needs uv 0.9.20 or newer. There is no equivalent for `pipx`: an index cannot be
  named in a published package's metadata, so a pipx install gets the CPU wheel
  and the manual step above.

  **Do not add this flag on Linux or macOS.** PyPI's `torch` is already a CUDA
  build on Linux, so the flag changes nothing you wanted; what it does change is
  the index every other package in the resolution is taken from, and the result
  is not even stable between runs. macOS has no CUDA at all.

  `--python` is not optional. A tool environment "will ignore non-global
  Python version requests like `.python-version` files and the `requires-python`
  value" ([uv docs](https://docs.astral.sh/uv/concepts/tools/#python-versions)),
  so without the flag uv installs into whatever interpreter it finds first. On a
  machine where that is newer than 3.14 the resolution refuses, because the
  package declares `requires-python = ">=3.11,<3.15"`. uv downloads that version
  itself if there is none.
- **The LLM** needs no pip package at all: it runs in the official llama.cpp
  binary, and the fetcher below picks the GPU build for your platform
  automatically - CUDA on Windows, Vulkan on Linux, where llama.cpp publishes
  no CUDA binaries at all (see the next section).

## Get the llama-server binary

The `python -m mimora...` commands in this section and the next are for a clone,
run in its virtual environment. In an installed Mimora, `python` on PATH cannot
import Mimora: use the Python of the installation, which Mimora names in its
messages (see [Models](technical-details.md#models)).

The default LLM backend runs the official **llama.cpp** server as a subprocess.
`install.py` installs it, and the app offers to fetch it on the first start; to
do it separately, or to change the build:

```bash
python -m mimora.llama_server_fetch
```

This downloads a pinned llama.cpp release into `bin/llama/`, verifies the
checksum of every asset, and then confirms that the binary really runs on the
GPU backend it advertises - a CUDA build with missing runtime DLLs otherwise
falls back to the CPU **silently** and just runs about three times slower.
`--list` shows the available builds, `--variant` picks one explicitly, and
`--dry-run` prints the plan without downloading. If you already manage your own
`llama-server`, put it on `PATH` or name it in `settings.json`
(`"llama_server_path"`) instead.

Builds are pinned for **Windows x64** (CUDA, falling back to CPU when the
driver is too old), **Linux x64** (Vulkan, falling back to CPU) and **macOS**
(Metal on Apple Silicon, CPU-only on Intel - llama.cpp builds its Intel asset
with Metal switched off).

The macOS builds come with the release's own limits, and neither can be worked
around from here. Both carry a minimum macOS version stamped into the binary at
build time, read out of the current pin and checked **before** anything is
downloaded: **13.3 (Ventura)** for the Intel build (llama.cpp sets that
deployment target explicitly) and **26.0 (Tahoe)** for the Apple Silicon one
(llama.cpp sets none, so the build inherits the macOS of the runner it was
compiled on). A Mac below its build's minimum is told so and left alone - the
installer records it as a manual step and moves on, rather than failing.

The Intel build has a second limit that no header states and nothing can check
in advance: it is compiled for the CPU of llama.cpp's CI runner, so an older
Intel Mac stops with an illegal instruction the first time the binary runs.

In either case the way out is the same: build llama.cpp on the machine and name
the result in `"llama_server_path"`, or switch `"llm_backend"` to `lm-studio`.

The Linux fallback is worth a word. llama.cpp ships no CUDA binary for Linux,
so the GPU build there is the Vulkan one, and whether it can see the GPU cannot
be known before downloading it - it needs a Vulkan loader (`libvulkan1`), an
ICD manifest published by the driver, and a device reachable through both.
Under WSL2 the NVIDIA driver publishes no Vulkan ICD at all, so the check comes
back empty. The fetcher therefore tries Vulkan, verifies it with
`--list-devices`, and installs the CPU build instead when no device appears,
saying so in the log. If you fix the Vulkan side later, `--force` re-runs the
whole selection.

Both Linux builds also need the GNU OpenMP library, `libgomp.so.1`. A desktop
system usually has it; a minimal one (WSL, a container, a server) does not, and
the binary then stops before it prints anything but the loader's
`error while loading shared libraries: libgomp.so.1`. The fetcher reports that
message together with the package to install:

```bash
sudo apt install libgomp1     # Debian / Ubuntu
sudo dnf install libgomp      # Fedora
```

## Get a GGUF model

`install.py` already downloads `llama-3.2-3b-instruct-q4_k_m.gguf` into `models/`,
the first-run window offers the same download, and `python -m mimora.gguf_fetch`
does it on its own (`--list` shows the target path and whether the file is there).
To use a different model instead, download a small instruct model (for example
`Llama-3.2-3B-Instruct-Q4_K_M.gguf`) and name the file in `config/settings.json`
as `"external_model_path"` (see `config/settings.example.json`). Without the
key, Mimora uses the downloaded `models/llama-3.2-3b-instruct-q4_k_m.gguf`.
