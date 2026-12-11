- This release builds on 1.10.3. Please read that release note first if you're coming directly to 1.10.4 from 1.10.2 or earlier.
- If you're coming from 1.9.x or earlier: do not upgrade. Do a complete, fresh install.

如果您使用的是 1.9.x 或更早版本，请勿执行升级；而应进行全新的完整安装。


---
New in this release
(with special thanks to steve1316, and 2TimesMeta)

- Added Cohere Transcribe 2 and Transcribe 2 Nano to the cohere GGUF pipeline
- Added a Japanese anime and game-speech model to the qwen3-asr GGUF pipeline
- Added OpenCode as an AI translation provider (#529, 2TimesMeta)
- Added option to save the settings and speech data of GGUF and ChronosJAV passes



Enhancements

- Updated CrispASR, which runs the GGUF pipelines, to 0.8.58 (from 0.8.55)
- Hid the harmless Hugging Face "unauthenticated requests" warning (#530)
- Translation instructions name the chosen source language (#508, steve1316)
- Dropping a folder on AI SRT Translate adds its .srt files (#506, steve1316)
- AI SRT Translate lists its retry and rate-limit settings (#508, steve1316)


Fixed Issues


- Fixed drag and drop of files and folders into the GUI (#506, steve1316)
- Fixed non-Japanese subtitles translated "from Japanese" (#508, steve1316)


Improvements and Changed defaults


- Mac: fidelity's console note says it is very slow and to use a GGUF pipeline
- Mac: installer, GUI and guides no longer call the GGUF pipelines untested (#515)




---

Key points

- **New ASR models in the GGUF pipelines (Ensemble Mode tab).** The cohere pipeline's model menu adds Cohere Transcribe 2 and Cohere Transcribe 2 Nano, Cohere's general models for 14 languages, Japanese among them (not Japanese fine-tunes), each as a q8_0 file and a full-size f16 file: about 2.9 GB and 4.4 GB of GPU memory for Transcribe 2, about 1.1 GB for Nano. The qwen3-asr pipeline's model menu adds Qwen3-ASR 1.7B JA Anime-Galgame (q8_0, about 3.6 GB of GPU memory), jaykwok's fine-tune of Qwen3-ASR on Japanese game (galgame) speech; it is the model ChronosJAV offers as "JA Anime-Galgame 1.7B", here run by CrispASR. The default models are unchanged. We have not measured these models on JAV in these pipelines: your feedback will guide us.
- **CrispASR 0.8.58.** The upgrade installs it. The new Cohere models need it: an upgrade with `--wheel-only` keeps CrispASR 0.8.55, which cannot open them.
- **Mac with Apple silicon: use the GGUF pipelines, not fidelity.** All nine GGUF pipelines ran on a user's Mac with 1.10.3, on a 10-minute clip (#515); qwen3-asr took about ten times as long as the others there. fidelity is very slow on a Mac: on a 10-minute clip it was still running after almost an hour. Choose a GGUF pipeline as pass 1 in the Ensemble Mode tab.
- **New option to save metadata.** Tick "Save metadata" in the Transcription Adv. Options tab (on the command line `--save-metadata`). Each GGUF or ChronosJAV pass of an Ensemble run then saves its settings, scenes and speech segments as `<name>.<language>.pass<N>.metadata.json` beside its subtitle file. Off by default. Only Ensemble runs save it, and only from GGUF and ChronosJAV passes; when no pass of a run can save it, the run says so.
- **AI translation:** OpenCode as a new provider (#529, 2TimesMeta). The translation after a transcription is now told the language of its subtitles: a run in Korean, Chinese or English, or with Direct to English, no longer tells the translator "from Japanese". In the AI SRT Translate tab, the translation instructions name the source language you choose instead of Japanese (#508, steve1316).
- **Drag and drop works in the GUI** (#506, steve1316). The transcription tabs take video and audio files and folders; the AI SRT Translate tab takes .srt files, and from a folder the .srt files directly inside it. A folder with a dot in its name is taken as a folder. Anything else is left out, with a note in the console.
- **Not fixed yet:** the timing-model crash of #498; MOSS's 30-second pieces; translation ending with exit status 0 when subtitles were left untranslated. See [Limits](#limits-and-known-issues-in-1104).

To keep 1.10.3's behaviour:
- The Hugging Face "unauthenticated requests" warning on the console: tick Debug logging in the Transcription Adv. Options tab (on the command line `--debug`).



---

## Which pipeline for which computer

You choose your kind of computer once, when you install WhisperJAV.

| Your computer | What uses the graphics card |
|---|---|
| NVIDIA graphics card | Every pipeline. |
| AMD or Intel graphics card, or an older NVIDIA card (Windows) | The GGUF pipelines (Ensemble tab, Pipeline menu groups "GGUF via crispasr" and "Experimental, open to feedback"), through Vulkan. Experimental, not yet tested. The other pipelines run on the processor, several times slower. |
| Mac with Apple silicon | The GGUF pipelines (use these, as pass 1 in the Ensemble Mode tab; all nine ran on a user's Mac with 1.10.3) and transformers ask for the Apple GPU; fidelity asks for it too but is very slow on a Mac. balanced, fast, faster and ChronosJAV's ASR model run on the processor. |
| No graphics card | None: every pipeline runs on the processor, several times slower than on a graphics card. |

## Installation

### Before you start

- **Do not install or upgrade with `pip install -U whisperjav`.** On Windows it replaces your GPU build of PyTorch with a CPU-only one. Use the upgrade tool, the installer or the install scripts below.
- Your settings and downloaded models are kept in every case below; they are stored outside the install folder.
- Keep the internet connection on during the whole upgrade or installation. The first run of each GGUF pipeline downloads its model at the start of the run (up to about 4.7 GB for the default files; Cohere-CrispASR and Qwen3-ASR-CrispASR also fetch the 232 MB aligner). **Users in China:** the upgrade and the installers download from GitHub, PyPI, download.pytorch.org and Hugging Face; keep your VPN on throughout.

| Your computer | Method |
|---|---|
| Windows with 1.10.3 installed by the installer | **Upgrade from 1.10.3** (below) |
| Windows 11 64-bit, (Intel or AMD processor), new install | **Windows installer** (recommended) |
| Mac with Apple silicon (M1 or newer), macOS 14 or newer | macOS from source |
| Linux with glibc 2.35 or newer (Ubuntu 22.04, Debian 12, Fedora 36 or newer) | Linux from source |
| Windows, if you prefer a source install | Windows from source |

### Upgrading from 1.10.3

**Windows installer installs:** the GUI's update notice brings you to this page; the upgrade itself runs in Command Prompt.
1. Close WhisperJAV (every window of it).
2. Open Command Prompt (press Start, type `cmd`, press Enter) and run:
   ```
   "%LOCALAPPDATA%\WhisperJAV\python.exe" -m whisperjav.upgrade
   ```
   If you installed into another folder, put that folder in place of `%LOCALAPPDATA%\WhisperJAV`, here and in step 4.
3. When it asks `Continue? [y/N]:`, type `y` and press Enter. It installs 1.10.4 with its tested package versions, CrispASR 0.8.58 included, and keeps the accelerator of your install. It does not change FFmpeg, the Start menu or the uninstaller. It replaces the desktop shortcut "WhisperJAV v1.10.3" with "WhisperJAV v1.10.4".
4. When it says "Upgrade complete!", check the version: `"%LOCALAPPDATA%\WhisperJAV\Scripts\whisperjav.exe" --version` prints `WhisperJAV 1.10.4`.

**Coming from 1.10.2 or 1.10.1:** the same command works, but it runs your version's upgrade tool, which removes the desktop shortcuts named "WhisperJAV v…" of other installs too. Do not start it with `Scripts\whisperjav-upgrade.exe`: on an install on another drive than Windows' temporary folder (normally drive C:), that tool stops halfway and WhisperJAV no longer starts.

**If WhisperJAV no longer starts after an upgrade:** uninstall it (`Uninstall-WhisperJAV.exe` in the install folder, or Windows **Settings > Apps**), then install 1.10.4 with the Windows installer (below). Your settings and downloaded models stay.

Adding `--wheel-only` to the command in step 2 updates WhisperJAV alone and keeps CrispASR 0.8.55; it ends with "Hot-patch complete!". With CrispASR 0.8.55, Cohere Transcribe 2 and Nano do not open.

**Source installs:** go to the `WhisperJAV` folder and activate the same environment as at install (for `--local` on Windows, run `.venv\Scripts\activate` first). Then run `git fetch --tags`, then `git checkout v1.10.4`, then the install script again as at install (on Windows with `--local`). It offers your install's accelerator as the default. Do not use `whisperjav-upgrade` on a source install: in that folder it runs `git pull`, which fails on a clone of a release.

### Coming from 1.9.x

1.10 needs Python 3.13, so `whisperjav-upgrade` cannot take a 1.9.x install to it. Install 1.10.4 fresh with the method for your computer below.
- **Windows installer:** you can install into the same folder. The installer offers to replace the old version and removes everything in that folder first; your settings and downloaded models stay.
- **Source installs:** first rename or delete your 1.9.x `WhisperJAV` folder and your 1.9.x environment (`~/venvs/whisperjav` on macOS, `~/.venv/whisperjav` on Linux).

### Windows installer (recommended)

1. Download `WhisperJAV-1.10.4-Windows-x86_64.exe` from the [Releases page](https://github.com/meizhong986/WhisperJAV/releases/latest).
2. Run it and follow the steps. It brings its own Python and FFmpeg and installs every package WhisperJAV needs; you do not need to install Python yourself.
3. **What the install is made for:** a supported NVIDIA GPU (GTX 16 / RTX 20 or newer, driver 580 or newer) is used automatically. Otherwise a window asks you to choose: AMD, Intel or older NVIDIA card (these use the GPU through Vulkan), your own PyTorch, or CPU only. With no NVIDIA card, CPU only is installed after 20 seconds without an answer. With an NVIDIA card that 1.10 cannot use, the window names the reason and waits.
4. Wait until the installer says it has finished; the last step installs the packages and can take several minutes.
5. Start WhisperJAV from the desktop shortcut "WhisperJAV v1.10.4", or from WhisperJAV in the Start menu.
6. Check the install (see [Check your install](#check-your-install)).

To change what the install is made for later, run the installer again into the same folder.

### macOS (Apple silicon, macOS 14 or newer)

1. Install Xcode Command Line Tools: open Terminal and run `xcode-select --install`.
2. Install Homebrew from [brew.sh](https://brew.sh) (one command, shown on its home page). When it finishes, run the lines it prints under "Next steps" so that the `brew` command is found.
3. In Terminal, run these lines one by one:
   ```
   brew install python@3.13 ffmpeg portaudio git
   python3.13 -m venv ~/venvs/whisperjav
   source ~/venvs/whisperjav/bin/activate
   git clone --branch v1.10.4 https://github.com/meizhong986/WhisperJAV.git
   cd WhisperJAV
   chmod +x installer/install_mac.sh
   ./installer/install_mac.sh
   ```
   Git prints a note about "detached HEAD"; that is expected.
4. The install is made for the Apple GPU (Metal). To start the GUI, double-click `WhisperJAV.command` in the `WhisperJAV` folder.
5. Check the install (see [Check your install](#check-your-install)); in a new Terminal, run `source ~/venvs/whisperjav/bin/activate` first.

More detail: [macOS guide](https://meizhong986.github.io/WhisperJAV/guides/installation_mac_apple_silicon/).

### Linux (glibc 2.35 or newer)

1. Install Python 3.13 with `venv`, FFmpeg, Git and the system packages listed in the [Linux guide](https://meizhong986.github.io/WhisperJAV/guides/installation_linux/) (among them libc++1 and libc++abi1, for TEN VAD; the install script warns if they are missing). For the NVIDIA GPU, NVIDIA driver 570 or newer.
2. In a terminal, run these lines one by one:
   ```
   python3.13 -m venv ~/.venv/whisperjav
   source ~/.venv/whisperjav/bin/activate
   git clone --branch v1.10.4 https://github.com/meizhong986/WhisperJAV.git
   cd WhisperJAV
   chmod +x installer/install_linux.sh
   ./installer/install_linux.sh
   ```
   Git prints a note about "detached HEAD"; that is expected.
3. With a supported NVIDIA GPU the install is made for it. Otherwise the installer asks: 1 = your own PyTorch (it must already be installed in this environment, for example ROCm for an AMD card; otherwise it stops and installs nothing), 2 = CPU only, 3 = stop.
4. For the GUI, add a window backend in the same terminal: `pip install "pywebview[qt]"` (see the Linux guide, "GUI backend").
5. Start WhisperJAV with `./WhisperJAV.sh` in the `WhisperJAV` folder, or `whisperjav-gui` with the environment active.
6. Check the install (see [Check your install](#check-your-install)).

### Windows from source

1. Install Python 3.13 from [python.org](https://www.python.org/downloads/) and tick **Add python.exe to PATH**. Install Git, FFmpeg (on your PATH), the Visual C++ Redistributable and WebView2 as the [Windows Python guide](https://meizhong986.github.io/WhisperJAV/guides/installation_windows_python/) shows.
2. Open Command Prompt (press Start, type `cmd`, press Enter) and run these lines one by one:
   ```
   python --version
   git clone --branch v1.10.4 https://github.com/meizhong986/WhisperJAV.git
   cd WhisperJAV
   installer\install_windows.bat --local
   ```
   The first line must print Python 3.13.x. Git then prints a note about "detached HEAD"; that is expected. `--local` installs everything into a `.venv` folder inside `WhisperJAV`. To choose the accelerator in advance, add it, for example `--local --accelerator vulkan`; your own PyTorch cannot be chosen this way.
3. Start WhisperJAV by double-clicking `WhisperJAV.bat` in the `WhisperJAV` folder.
4. Check the install (see [Check your install](#check-your-install)), running `.venv\Scripts\activate` in the `WhisperJAV` folder first.

### Check your install

On Windows (installer), open Command Prompt and run:
```
cd /d "%LOCALAPPDATA%\WhisperJAV"
Scripts\whisperjav.exe --version
Scripts\whisperjav.exe --check
```
(Use the folder you installed into if you changed it.) For a source install, run `whisperjav --version` and `whisperjav --check` with its environment active.

The first command prints `WhisperJAV 1.10.4`. The second command:
- names the install's accelerator and where each part runs;
- lists the models of the GGUF pipelines and the CrispASR aligners and timing model as downloaded or not downloaded;
- says whether TEN VAD loads;
- names WhisperJAV's version, where PyTorch is loaded from, and whether the download addresses answer.

When you report a problem, include this output.

## Credits

- **Pull requests in this release — thank you:**
  - **steve1316:** #506, drag and drop of files and folders into the GUI; #508, AI translation told the subtitles' language.
  - **2TimesMeta:** #529, OpenCode as an AI translation provider.
- CrispASR runs the GGUF pipelines, the CrispASR speech enhancers and speech segmenters, and ChronosJAV's aligner and timing model. It is developed at [CrispStrobe/CrispASR](https://github.com/CrispStrobe/CrispASR); 1.10.4 uses its version 0.8.58.
- Cohere-CrispASR runs [efwkjn](https://huggingface.co/efwkjn)'s Japanese fine-tunes of Cohere's ASR model: cohere-asr-ja-v0.1 (its default; GGUF files by [TransWithAI](https://huggingface.co/TransWithAI)) and cohere-asr-ja (GGUF files by [CKHO](https://huggingface.co/CKHO)), and Cohere's Transcribe 2 and Transcribe 2 Nano ([CohereLabs](https://huggingface.co/CohereLabs); GGUF files by [cstr](https://huggingface.co/cstr)). efwkjn's whisper-ja-anime is offered in the transformers pipeline.
- Qwen3-ASR-CrispASR's anime and game-speech model is [jaykwok](https://huggingface.co/jaykwok)'s Qwen3-ASR-1.7B-JA-Anime-Galgame (GGUF file by [cstr](https://huggingface.co/cstr)).
- PySubtrans, which runs the AI translation, is developed at [machinewrapped/llm-subtrans](https://github.com/machinewrapped/llm-subtrans).
- The reports behind this release:
  - #515: francetoastVN tested 1.10.3 on an Apple silicon Mac: the nine GGUF pipelines and fidelity.
  - #530: ptrewwert-create reported the Hugging Face warning.


---

## Limits and known issues in 1.10.4

**Known faults**
- Translation: subtitles the model did not translate are left out of the translated file. The run names them and ends with TRANSLATION INCOMPLETE, but its exit status is still 0.
- Timing model, when chosen: a very short stretch of speech can still stop the process (the crash of #498). We have not seen it in our tests. With "Finish each file" only that file is lost.
- The upgrade tool's rollback (`--rollback`) does not work on installs made with the Windows installer; since 1.10.3 the tool no longer offers it there.
- `Scripts\whisperjav-upgrade.exe` of 1.10.0, 1.10.1 and 1.10.2 breaks an install on another drive than Windows' temporary folder (normally C:): WhisperJAV then no longer starts. Upgrade with `"%LOCALAPPDATA%\WhisperJAV\python.exe" -m whisperjav.upgrade` instead.
- TV and streaming recordings (MPEG-TS, HLS): FFmpeg removes a time jump of more than 10 seconds, so subtitles after the jump can come too early. The audio check says so in the console.
- GGUF pipelines: a lone はい or うん, which the clean-up removes as a subtitle of its own, can show as one line of a two-line subtitle.
- MOSS removes every subtitle made only of ああ, あっ, うん or えっ, real ones too.
- DVD files (.vob): each VOB file of a film gets its own subtitle file, timed from that file's start. The menu VOBs in a DVD folder are transcribed too. Of several audio tracks, the one with the most channels is used.
- fast, faster and the decoupled pipeline do not report a damaged audio track in the run summary.
- An upgrade does not remove packages a release no longer uses. An install upgraded from 1.10.1 still holds the five that 1.10.2 dropped (bs-roformer-infer, rotary-embedding-torch, beartype, ml-collections, absl-py).
- XXL Faster Whisper as pass 1 crashed once when closing, on one of our test files.
- Closing the GUI window while a run is still starting: if the start takes longer than 30 seconds, that run goes on. End it in Task Manager.
- A run refused because another run uses its working folder is refused only after its start-of-run checks and model downloads.
- If a run's main process is ended from outside (for example in Task Manager) and one of its worker processes goes on, a new run can start in the same working folder.
- The Kaggle notebook is not maintained. It installs version 1.9.2.

**Experimental or not yet tested**
- The GGUF pipelines are experimental (early release). They run as Ensemble passes only, for Japanese only.
- Cohere Transcribe 2, Cohere Transcribe 2 Nano and the qwen3-asr pipeline's JA Anime-Galgame model have not been measured on JAV as these pipelines run them.
- CrispASR 0.8.58 has been run in the project only with an NVIDIA GPU (CUDA); its Vulkan, CPU and Mac builds have not been run.
- Save metadata: only the GGUF and ChronosJAV passes of an Ensemble run save it.
- Mac: fidelity is very slow (on a user's Mac, a 10-minute clip was still running after almost an hour). Nobody in the project has run 1.10.4 on a Mac or a Linux PC; a user ran the nine GGUF pipelines and fidelity of 1.10.3 on an Apple silicon Mac (#515). ChronosJAV's CrispASR aligner and timing model have not yet been tested on a Mac.
- GPU through Vulkan and your own PyTorch are experimental and untested on AMD and Intel cards. Intel GPUs are not used through PyTorch. On Linux, the GGUF pipelines run on the CPU for AMD and Intel GPUs. ChronosJAV's aligner and timing model have not been tried through Vulkan.
- MOSS: its audio is decoded in pieces of at most 30 seconds, cut at quiet points. Decoding whole stretches instead has not yet been measured enough to choose it.
- Sortformer and pyannote 3.0 are experimental and use the same settings at every sensitivity. Sortformer runs where the install's CrispASR runs (on an NVIDIA install the GPU), also with `--device cpu`; pyannote 3.0 runs on the CPU. `whisperjav --check` does not list their models, nor those of the CrispASR speech enhancers.
- Mel-Band-RoFormer is fast on an NVIDIA GPU and very slow on the processor.
- The GGUF pipelines need folder names in plain Western letters. When your user folder has Chinese, Japanese or Korean characters, WhisperJAV links or copies the model to a plain-named folder.
- The GGUF pipelines, the CrispASR speech enhancers and speech segmenters, and the CrispASR aligner and timing model need a processor with AVX2 (Intel since 2013, AMD since 2015). For the speech enhancers and speech segmenters this is not checked before the run starts.
- `--device cpu` does not keep the CrispASR aligner and timing model on the CPU when CrispASR's build uses a GPU.
