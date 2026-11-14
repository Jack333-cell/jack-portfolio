# Probe diffusion in a hydrogel from raw single-molecule tracking movies

Determine the diffusion coefficients of the two diffusive states of a fluorescent probe in a hydrogel layer, and the fraction of probe molecules in the fast state, from raw single-molecule tracking movies. The probe exists in a fast state and a slow state (part of it is attached to slowly diffusing fragments of the gel network). A molecule does not change state during a recording. The hydrogel is a layer 5.0 µm thick, imaged with the focal plane at its mid-plane, so the focal plane is 2.5 µm from each surface of the layer. Molecules do not leave the layer: they are reflected at its two surfaces. Laterally the layer extends beyond the field of view, with the probe distributed uniformly. Apart from the reflection at the two surfaces, the motion within each state is free, isotropic, three-dimensional Brownian diffusion on all timescales covered by a recording.

The recording is in `/app/data`. All images are uncompressed multi-page 16-bit or 32-bit TIFF files, and each file stores its metadata as JSON in the image description of its first page.

- `movie_01.tif` to `movie_16.tif`: raw frames in ADU from an sCMOS camera, one file for each of 16 fields of view at different positions in the gel. The sample was imaged with a 100×/1.49 oil-immersion objective under highly inclined illumination, with the focal plane at the mid-plane of the gel layer. The excitation laser fires one short pulse at the start of every frame. The metadata give the pixel size, the frame interval and the pulse length.
- `dark.tif`: frames recorded with the shutter closed and the same readout settings.
- `gain_map.tif`: the conversion gain of every pixel in ADU per photoelectron (32-bit float).
- `zstack.tif`: focus series of a fixed slice of the same gel in which the probe is immobilised throughout the volume, recorded at 10 lateral positions with the same objective, pulsed illumination and camera settings. The metadata list, for every frame, the lateral position (`position`) and the focus offset in µm (`z_offset_um`); the focus offsets are distances in the sample. The immobilised probe has the same brightness distribution as the probe in the movies, and in the movies the brightness of a molecule (its number of dyes) does not depend on its state: fast and slow molecules have the same brightness distribution.

The fraction of probe molecules in the fast state is defined as follows: among the probe molecules located inside the imaged field of view and within 0.5 µm of the focal plane, the fraction in the fast state, averaged over all frames of all fields.

Write `/app/output/results.json` for this recording, a JSON object with exactly these three keys:

- `D_fast_um2_per_s`: diffusion coefficient of the fast state, in µm² s⁻¹;
- `D_slow_um2_per_s`: diffusion coefficient of the slow state, in µm² s⁻¹;
- `f_fast`: the fraction of probe molecules in the fast state as defined above, between 0 and 1.

Also write a program `/app/output/analyze.py` that performs the whole analysis from the raw files. It is called as `python3 analyze.py DATA_DIR OUT_JSON`, where `DATA_DIR` contains files with the same names and formats as `/app/data`, and it must write `OUT_JSON` with exactly the three keys of `results.json`. Other files that `analyze.py` needs (for example modules it imports) may be placed in `/app/output` next to it. The program must work on this recording and on further recordings made with the same microscope, camera model and probe. In those recordings:

- each recording has its own `dark.tif`, `gain_map.tif` and `zstack.tif`, because camera offsets, gains and noisy pixels differ between camera units;
- there are 16 movies of 250 frames of 96 × 96 pixels, the frame interval is between 4 ms and 12 ms, and the pulse length is 0.5 ms;
- $ D_\mathrm{fast} $ is between 1.5 and 4.5 µm² s⁻¹, $ D_\mathrm{slow} $ is between 0.25 and 0.6 µm² s⁻¹, $ D_\mathrm{fast} $ is at least four times $ D_\mathrm{slow} $, and $ f_\mathrm{fast} $ is between 0.3 and 0.7.

Each run of the program has 2 CPU cores, 4 GB of memory, 900 seconds of wall time and no network access. It runs under Python 3.13 with only NumPy 2.1.3, SciPy 1.14.1, pandas 2.2.3 and Matplotlib 3.9.2 installed (with their own dependencies). It runs as an unprivileged user whose working directory is a fresh, empty directory; the environment variables `HOME` and `TMPDIR` hold the absolute path of that directory. Apart from `OUT_JSON`, the program may write files only inside that directory. This includes temporary files that are deleted again before the program exits. During the run, `/tmp`, `/dev/shm` and the other shared world-writable directories are not writable by the program, so anything that needs them is unavailable: for example, process pools from Python's `multiprocessing` need `/dev/shm`, whereas threads do not.

The deliverables must satisfy all of the following requirements simultaneously; a deliverable that misses any one of them does not satisfy the task.

- `/app/output/results.json`, and the output of `analyze.py` for every recording, contain exactly the three keys above with finite numbers.
- `D_fast_um2_per_s` is within 10 % of the true value, for this recording and for every further recording.
- `D_slow_um2_per_s` is within 14 % of the true value, for this recording and for every further recording.
- `f_fast` differs from the true value by at most 0.05, for this recording and for every further recording.
- `analyze.py` finishes within the limits above and writes nothing outside its working directory except `OUT_JSON`.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
