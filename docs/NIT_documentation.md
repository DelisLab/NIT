# NIT (Network-Information Toolbox) documentation

## Overview

NIT is a toolbox for rapid task decomposition and clustering of any biological or physiological time series recorded on several channels: EMG, EEG, MEG, LFP, ECG, kinematics and other signals. It splits the task information the channels carry into information-theoretic functional networks, extracts the components shared across participants, and clusters participants on them against a clinical measure. It is the software of the paper *A network information toolbox for rapid task decomposition and clustering of physiological timeseries*, and it implements the Network-Information Framework and the Network-Information Cluster Framework (NICF), first developed for muscle networks, as a standalone Windows application with a Python API.

The app walks through five steps, one page each:

1. **Data**: load each participant’s signals and task parameters, and set the trial structure.
2. **Preprocessing**: build the features (envelope, frequency-band amplitude and phase, or the signals as loaded) and align trials.
3. **Application**: estimate one channel × channel network per feature combination and task parameter, with partial information decomposition (PID), the task-irrelevant conditional mutual information (CMI), or both. Then sparsify the networks, find their ranks by community detection and factorise them into components.
4. **Results**: view the spatial and temporal components, activation coefficients and each participant’s networks, and export them.
5. **Clustering**: select features against the clinical measure (PID-based mRMR), build kernel networks of participants, divide them with Leiden clustering and compare the clinical measure between clusters.

What each step computes:

| Quantity | Meaning | Estimator |
| --- | --- | --- |
| R (redundancy) | task information both channels carry | neural PID (CCS redundancy), Williams–Beer lattice |
| UY, UZ (unique) | task information only one channel carries | neural PID |
| S (synergy) | task information available only from both together | neural PID |
| CMI | coupling between two channels that the task does not explain, I(x; y given task) | Gaussian-copula CMI (Ince et al., 2017), for a continuous or a discrete task parameter |

Networks can be **spatial** (samples pooled over time, with one network per participant or one per trial) or **space-by-time** (one network per pair of time points, estimated across trials). Nothing is saved automatically: each page exports its own results, and NIT can be resumed from any exported stage.

## Installation and launching

**Standalone app (Windows).** Copy the whole `NIT` folder (about 300 MB) and run `NIT.exe`. No Python is needed. Keep the folder together: the exe loads its libraries from the `_internal` folder beside it.

**From source.** With a recent Python (the app is built and tested with Python 3.14; NumPy 2 or later is required):

```
pip install -r requirements.txt
python app.py
```

**Building the app.** Build from a clean virtual environment; PyInstaller refuses environments that hold the obsolete `pathlib` backport.

```
python -m venv .venv-build
.venv-build\Scripts\pip install -r requirements.txt
.venv-build\Scripts\python -m PyInstaller --noconfirm --clean nit_toolbox.spec
```

The result is `dist\NIT\NIT.exe`.

**Self-test.** `NIT.exe --selftest` runs a headless end-to-end check (neural PID, spatial and band pipelines, link consensus, clustering, GUI construction in both themes, app icon) and writes `selftest.log` beside the exe. The last line reads `SELFTEST PASSED` when all is well.

**Crash log.** The app writes `nit_crash.log` beside the exe (or in `%TEMP%\NIT` if that folder is read-only). It records each start and normal close, errors, and where the app was if its window stopped responding for more than 30 seconds.

**Interface.** The left sidebar lists the five steps; a tick marks a finished step. The log and a progress panel sit at the bottom, with **Cancel** for a running step. Day and Night themes switch at the top right (or View > Theme). **Reset view** on each page restores its panel sizes, scroll position, tabs and plot zoom without touching settings or results. Hovering over any option shows a short description.

## Quick start with the demo cohort

The demo runs the whole workflow in a few minutes on synthetic data: 12 participants, 6 channels, 20 trials of 400 samples at 1 kHz, a continuous task parameter (Force) and 2 hidden groups that a clinical score follows.

1. **File > Load demo cohort.** NIT writes the demo files to a `nit_demo` folder in the temp directory and loads them. The log lists each participant and says the task parameter Force is continuous.
2. **Preprocessing:** keep the defaults (envelope, 20 Hz low-pass) and click **Run preprocessing**.
3. **Application:** keep *Spatial* and *PID only*, then click **Run functional network analysis**. The estimate under the options gives the number of PID evaluations before you start.
4. **Results:** pick a model (R, UYZ, S) to see its spatial components and the activation coefficients per participant.
5. **Clustering:** the demo clinical measure is loaded for you. Click **Run clustering**; the clusters, the certainty bar, the dendrogram and the clinical-measure comparison between clusters appear on the page.

To try your own data, start again on the Data page; **File > Reset to start…** (Ctrl+Shift+N) clears everything first.

## Step 1: Data

Each participant is one time-series file plus, optionally, one task file. Add them with **Add time-series files…** and **Add task files…** (or **Set task file for selected…**), set the sampling rate and trial structure, then click **Load and validate all files**. For `.mat` and `.npz` files NIT asks which variable to read.

| File | Layout | Formats |
| --- | --- | --- |
| Time series | rows = samples, columns = channels; trials stacked vertically, or a 3-D array \[time × channels × trials\] | .csv (header optional), .mat (v5 or v7.3), .npy, .npz |
| Task parameters | one column per parameter; rows per sample (same rows as the signals), per trial (repeated over the trial’s samples) or 3-D \[time × parameters × trials\] | same as above |

**Trial structure** splits a stacked file into trials:

| Option | Value |
| --- | --- |
| Single continuous recording | none |
| Number of equal trials | the number of trials |
| Trial length (samples) | samples per trial |
| Trial-ID column (index, 0-based) | the column holding each row’s trial ID; that column is not a channel |
| 3-D array \[time × channels × trials\] | none |

**Task columns** limits the task parameters used: `all`, or 0-based indices such as `0,2`.

### Discrete and continuous task parameters

When the files are loaded, NIT checks every task parameter over all participants together:

- **2 to 10 distinct values: discrete.** The values are recoded to 0, 1, …, N−1 in ascending order (for example 2, 5, 11 become 0, 1, 2), as the discrete CMI estimator needs. The CMI then conditions on the categories.
- **More than 10 values (or a single value): continuous.** The CMI uses `gccmi_ccc` and 'gccmi_ccd'.

The log states the result for each parameter, with the categories and their codes, and the Application page marks discrete parameters in its task list. The PID uses the copula-normalised task, which depends only on the order of the values, so the recoding does not change PID results. Exported preprocessed task files keep the original values.

After loading, the page previews the first trial of the selected participant: its channels and task parameters.

## Step 2: Preprocessing

Preprocessing turns each channel into one or more features; every feature of every channel becomes a network node. Choose one **signal representation**, the trial alignment and the channels to include, then click **Run preprocessing**.

### Signal representation

| Representation | What it does | Features per channel |
| --- | --- | --- |
| **Envelope** | full-wave amplitude rectification, then a zero-phase Butterworth low-pass (default 20 Hz, order 4); optional downsampling | 1 amplitude |
| **Frequency bands** | 4th-order zero-phase band-pass per band, then amplitude and/or phase per band | up to 2 per band |
| **Use signals as loaded** | no filtering, for data that are already preprocessed | 1 per column |

**Envelope options.** The full-wave amplitude is the rectified signal |x| (default), the Hilbert amplitude |hilbert(x)|, or none (the raw signal is low-passed).

**Frequency bands.** The default bands are δ 0.1–4, θ 4–8, α 8–12, β 12–30, low-γ 30–60 and high-γ 60–80 Hz; each can be edited, removed, or ticked for amplitude and phase. **Add full wave** adds a band with Low = High = 0: the signal without band-pass, treated like any band. Bands above the Nyquist frequency are skipped with a warning.

- **Amplitude:** the Hilbert amplitude |z| of the band waveform (default), or the rectified band waveform |x\_band|.
- **Phase:** always from the Hilbert transform z of the unrectified band waveform, as z/|z| = \[cos φ, sin φ\]. By default cos φ and sin φ form **one 2-variable phase source**; untick *Combine cos φ and sin φ* to use them as two scalar features.
- **Filter:** a Butterworth band-pass (default), or a high-pass followed by a low-pass.

Signals are never rectified before a band-pass or Hilbert transform: only the full wave or a band-specific waveform is rectified.

### Trial alignment

- **Peak-normalise amplitude features** per channel, across trials.
- **Time-normalise trials** to a common number of points (cubic spline). Space-by-time analysis needs this.
- **Integrate in bins** of a number of samples (trapezoidal rule), after time normalisation.

Task parameters follow the signals: continuous ones are interpolated by the same spline and averaged within bins. Discrete ones take the nearest sample and the most frequent code in each bin, so categories are never blended.

### Export

**Export preprocessed data…** saves every participant’s features and task parameters in the input’s own format and layout, named `<input name>_processed.<ext>`, plus `nit_preprocessed.json`, `.npz` and `_settings.json` so NIT can reload them without the raw files.

## Step 3: Application (functional network extraction)

The Application step builds one channel × channel network per feature combination, task parameter and quantity, for every participant, then optionally reduces them to a few components shared by all participants. Set the options below, check the count of evaluations with Preview networks, and click **Run functional network analysis**.

### Model

- **Spatial:** by default, one network per participant: each pair of channels is estimated over all samples, with the trials pooled. Trials may have different lengths. Tick **One network per trial** to estimate a separate network from each trial's own samples instead (for example one per gait cycle). Dimensionality reduction is then applied across all networks of all trials, recordings, task parameters and feature combinations together, so every trial shares the same modules and has its own activation coefficients (rows recording × trial). Each estimate rests on fewer samples, and there are many more networks to threshold and factorise. Space-by-time networks are estimated across trials, so this option applies to the spatial model only.
- **Space-by-time:** each pair of channels is estimated across trials, for every pair of time points (t1 ≤ t2), with the task taken at t2. Trials must be time-normalised. This gives spatial networks per time pair and temporal (T × T) networks per channel pair.

### Network nodes and feature combinations

Nodes are channels. Feature *a* of channel *i* is paired with feature *b* of channel *j*, in four amplitude/phase combinations between bands bi ≤ bj (low to high frequency):

| Combination | Network | Neural PID size |
| --- | --- | --- |
| amplitude–amplitude | undirected, symmetric; pairs i &lt; j | \[1 1 1\] |
| phase–phase | undirected, symmetric | \[2 2 1\] (2-D phase) |
| amplitude–phase | undirected, symmetric; pair i &lt; j = amplitude of i with phase of j | \[1 2 1\] |
| phase–amplitude | undirected, symmetric; pair i &lt; j = phase of i with amplitude of j | \[2 1 1\] |

With split phase, every pair is \[1 1 1\]. Within one band, amplitude–phase and phase–amplitude hold the two node orders of the same features, so both are kept when both are selected.

- **Include combinations between different frequency bands** (on by default).
- **Include within-channel interactions:** fills the diagonal A\[i, i\] with two different features of the same channel. It is available only with several bands or amplitude–phase combinations. A signal is never coupled with itself, so within one band these are amplitude–phase or phase–amplitude interactions only; a module made only of within-channel interactions has an activation of exactly 0 in a network of one signal (e.g. Beta-Phase), and feature selection leaves it out.
- **Features to include** and **Task parameters** select what enters. One set of networks is built per task parameter; discrete ones are marked “(discrete, N categories)”.

All networks are undirected, amplitude–phase and phase–amplitude included: an edge measures shared, unique or synergistic task information between two channels (or their task-irrelevant coupling), with no direction of influence. Every network is symmetric and is stored as its vectorised lower triangle (one value per channel pair), with the diagonal concatenated at the bottom when within-channel interactions are included; all networks of an analysis share these edges so they can be factorised together, and the components are symmetric too. When two different features are paired, the value of pair i &lt; j couples feature a of channel i with feature b of channel j; the other node order is the network with the features swapped (amplitude–phase and phase–amplitude). With envelope data (one amplitude feature per channel) only amplitude–amplitude networks exist, and the combination section is switched off.

### Analysis and model ranks

**Analysis** chooses what is estimated for every edge:

- **PID only:** the task information the two channels carry, split into redundancy (R), unique information (UY, UZ) and synergy (S) [by the neural PID estimators](https://github.com/Davidoreilly12/neural-PID).
- **CMI only:** the task-irrelevant coupling I(x; y given task) in bits, with the Gaussian-copula estimator (Ince et al., 2017), conditioned on a continuous task parameter or on each category of a discrete one.
- **PID and CMI:** both, run together.

**Extract** ticks the quantities to compute (R, UYZ and S for PID; CMI), and for each the **Spatial rank** and **Temporal rank** (space-by-time only) are *auto* (from community detection) or set by hand. UY and UZ enter factorisation together as UYZ.

### Community detection and dimensionality reduction

- **Network community detection** finds each model’s rank by consensus clustering of the participants’ networks.
- **Dimensionality reduction** extracts the components and each participant’s activation coefficients, which the Clustering step uses. Ticking it also ticks community detection.
- With both off, the networks are only estimated and sparsified, to be viewed or exported. Without community detection, every extracted model needs a manual rank.
- **Use the computed networks (run only these steps)** reruns community detection and dimensionality reduction on networks already computed or reloaded, without the data.
- **Cancelling:** once the networks are computed, cancelling (or an error in) community detection or dimensionality reduction keeps them. Export them from Results, or rerun only the remaining steps with *Use the computed networks*.
- **Preview networks** shows the networks the current settings would build and the number of PID and CMI evaluations.

### Order of operations

1. Estimate every edge: PID atoms (no significance masking) and/or CMI.
2. Sparsify each network by modified percolation thresholding. For space-by-time, spatial and temporal networks are thresholded separately, then the space-time heuristic zeroes any interaction that is zero in either view.
3. Find ranks by consensus community detection on the sparsified, unnormalised networks. Spatial: link-community consensus, then Leiden on the summed co-membership. Space-by-time: link consensus on the spatial multiplex (rank N), Louvain consensus on the temporal multiplex (rank P).
4. Normalise PID atoms by the joint mutual information of the same edge. CMI stays in bits.
5. Set NaN and infinite values to 0.
6. Factorise: OPNMF for spatial models; sNM3F with orthogonality for space-by-time (P temporal, N spatial).

### How the CMI is computed

The CMI uses the Gaussian-copula estimators of Ince et al. (2017): for a continuous task parameter it conditions on the task directly; for a discrete one it estimates the mutual information within each category and weights each by its share of samples. To save time, each signal is copula-normalised once beforehand rather than for every pair; the values equal the standard estimators exactly. Each category of a discrete task needs a few more samples than source variables; NIT stops with a message naming the parameter otherwise. If more than 10% of a variable’s values repeat, the log says so.

## Step 4: Results

The Results page shows one quantity at a time, chosen under **Interaction type** (R, UYZ, S or CMI), in four tabs:

| Tab | Shows |
| --- | --- |
| Spatial modules | one channel × channel adjacency matrix per extracted spatial component; UYZ is shown as its UY and UZ parts; the diagonal holds within-channel interactions when included |
| Temporal modules | space-by-time only: one T × T matrix per temporal component; the diagonal is same-time-point coupling |
| Activation coefficients | a heatmap of every participant’s coefficients per task parameter and network |
| High-dimensional networks | each participant’s networks before dimensionality reduction, per task parameter and network; space-by-time can show the mean over all time pairs or all channel pairs |

Every plot has:

- **Enlarge** (or a double-click): opens the figure in a large window to zoom, pan and read at full size. **Shrink**, Esc or another double-click returns.
- **Save figure…**: PNG, SVG or PDF.
- **Colours** (matrix figures): the colour scheme of the matrices (Viridis, Magma, Greys and others), with **Reverse**. Saved figures use the chosen scheme.

Saved and exported figures always have a light background, whichever theme is on screen. The consensus co-membership matrices are not plotted; they are in the export.

**Export results…** writes the components, activation coefficients, networks, metadata, settings and figures (see Output files). It asks which versions of the high-dimensional networks to save: sparsified and/or not sparsified, and unnormalised (bits) and/or normalised by the joint MI (PID only).

## Step 5: Clustering

The Clustering step groups participants based on a subset of selected network activations that optimally explain a clinical measure: it selects features against that measure, builds kernel networks of participants from them, divides the participants by Leiden clustering, and compares the measure between the clusters.

### Inputs

- **Features:** the activation coefficients from the Application step (default), shaped by **Rows**: tick the dimensions that run along the rows (participant, trial, task, band of channel i, band of channel j, combination, module); the others are flattened into the columns, named by their labels joined with `|`. Columns of different models sit side by side, and cells never estimated are left out. With several rows per participant, each participant's clinical value is repeated on its rows (matched by ID, or one value per participant in order). Or a **feature file** of participants × features.
- **Clinical measure (required):** a table with one row per participant (.csv, .tsv, .txt, Excel .xlsx/.xlsm, .mat, .npy, .npz). Pick the **Sheet** (Excel) and **Variable**. It must differ from the task parameters. Old .xls workbooks must be saved as .xlsx or .csv first.
- **Match rows to participants by ID column:** finds each participant’s row by a code in the chosen column, in any order; NIT proposes the best-matching column. A code matches a participant whose name is or contains it (`P01-T2_L` matches `rec_P01-T2_L`; `7` matches `S7`). Unticked, rows are taken in participant order.
- **Several rows per participant:** the mean, the median, or only if all rows agree.
- **Clinical measure is discrete:** a categorical measure must have exactly 2 categories. Code a measure with more categories as separate 0/1 variables and analyse them one at a time.

Participants with no row or a missing value are named, and clustering does not run.

### Options

| Option | Default | Effect |
| --- | --- | --- |
| Null quantile for pairwise PID atoms | 0.95 | an atom counts when its permutation p-value is below 1 − the quantile |
| Permutations for the null | 100 | the smallest p-value is 1/(N+1), so the quantile must be below 1 − 1/(N+1) |
| z-score features before the kernel | off | standardises features before the RBF kernel |
| Divisive clustering | Recursive | divide across all levels, or the first level only |
| Maximum depth | 8 | levels of division at most |
| Minimum cluster size to divide | 3 | smaller clusters are not divided further |

### Method

1. **PID-mRMR feature selection** (sequential floating backward selection): relevance and redundancy from pairwise PID atoms between features and the clinical measure, with permutation nulls on fixed points, so the selection has no random seed.
2. **Kernel networks:** an RBF kernel layer (γ = 2) for every pair of selected features, including self-pairs; each layer is symmetrised, its diagonal removed, and percolation thresholded.
3. **Leiden divisive clustering** on the layers, with **cluster-affiliation certainty** (a softmax of intra- and inter-cluster co-membership) at every split.
4. **Cluster comparison** of the clinical measure: Mann–Whitney U for two clusters, Kruskal–Wallis for more.

When only clustering settings change, **Run clustering** reuses the earlier feature selection and reruns only the clustering.

### Outputs on the page

- a relevance chart with the selected features highlighted;
- the block-ordered aggregated co-membership matrix, with a certainty bar above it (hover shows each participant’s certainty);
- a top-down dendrogram;
- the clinical measure by cluster with the test result, at the first level or the final leaves (**Level**).

**Export clustering results…** writes the tables, arrays, metadata, settings and the four figures.

## Settings, reloading and resuming

Every export writes a `*_settings.json` file with all settings that produced it, captured when the step ran: participant files, sampling rate, trial structure and task columns; preprocessing settings and channels; functional-network settings (combinations, features, task parameters, ranks, seed, factorisation limits); and clustering settings with the feature source and the clinical file, sheet, column and ID column. Sections that do not apply are `null`.

- **File > Save settings…** (Ctrl+S) writes the settings shown on every page, in the same format.
- **File > Load settings…** (Ctrl+O) reads either kind of file into the pages. A dialog offers the participant list in the file (leave it unticked to reuse the settings on a new cohort) and any processed data found beside it, or in a folder chosen with **Choose folder…**. Loading settings reruns nothing.
- **File > Reset to start…** (Ctrl+Shift+N) clears all data and results and restores every page’s starting settings; the theme and window size are kept.

NIT resumes from whichever stage was exported, when that stage’s files sit together in one folder:

| Stage reloaded | Required files | Written by | What you can do next |
| --- | --- | --- | --- |
| Raw data | the participant files | (your data) | tick *Load the participant data now*, then run preprocessing |
| Preprocessed signals | `nit_preprocessed.npz`, `nit_preprocessed.json`, `nit_preprocessed_settings.json` | Preprocessing > Export preprocessed data | run the Application step |
| High-dimensional networks and components | `nit_pid.npz`, `nit_pid_metadata.json`, `nit_pid_settings.json` | Results > Export results | rerun community detection and/or dimensionality reduction (*Use the computed networks*), or go to Clustering |
| Clustering results | `nicf.npz`, `nicf_metadata.json`, `nicf_settings.json` | Clustering > Export clustering results | view them again, or rerun clustering |

`nit_pid_unsparsified.npz`, also written by Results > Export results, adds the estimates before thresholding. Without it, reloaded results cannot show or export them, and space-by-time community detection cannot run on reloaded networks (set the ranks by hand and run dimensionality reduction only).

## Output files

Nothing is saved automatically; each export asks for a folder.

| File | Written by | Contents |
| --- | --- | --- |
| `<input name>_processed.<ext>` | Preprocessing export | each participant’s features and task parameters, in the input’s format and layout; feature columns are named channel, then feature (2-D phase as \_cos and \_sin); discrete task parameters keep their original values |
| `nit_preprocessed.json` | Preprocessing export | columns, trial lengths, settings, nodes, task names and the categories of discrete task parameters |
| `nit_preprocessed.npz` | Preprocessing export | the features and task parameters for reloading (discrete ones as codes 0 … N−1) |
| `nit_pid.mat` / `nit_pid.npz` | Results export | inputs, factors, component networks, VAF and rank per model; activation features; each participant’s joint MI and thresholded networks |
| CSV tables | Results export | per model: components (W, or temporal Wi and spatial Wb) and activations (H: one row per participant, task parameter and network, one column per component); activation\_features (participants × features; with one network per trial, a row per recording and trial) |
| `nit_components.mat` / `.npz` | Results export | W and H of every model as tensors. Spatial: `<Q>_W` \[channel × channel × module\], symmetric with within-channel interactions on the diagonal (UYZ adds a last axis UY/UZ); `<Q>_H` \[participant × task × band of channel i × band of channel j × combination × module\]. Space-by-time: `<Q>_Wb` \[channel × channel × spatial module\], `<Q>_Wi` \[time × time × temporal module\], `<Q>_H` \[participant × task × bands × combination × temporal module × spatial module\]. With one network per trial, `<Q>_H` has a trial axis after the participant axis. Band and combination axes appear only when there is more than one; cells not estimated, and trials a recording does not have, are NaN. Axis names and labels are in the files and in `nit_components_metadata.json` |
| `nit_networks.mat` / `.npz` | Results export | the networks before dimensionality reduction, arrays `<Q>_<view>[_unsparsified][_normalised]` |
| `nit_networks_edges.csv` | Results export | one row per non-zero edge, with its stage and scale |
| `nit_networks_metadata.json` | Results export | axis order and labels of the network arrays |
| `nit_pid_metadata.json` | Results export | participants, tasks, channels, networks, layers, edges, ranks, run log, toolbox version |
| `nit_pid_unsparsified.npz` | Results export | the estimates before thresholding |
| figures (PNG 300 dpi, SVG) | Results export | components, networks and activations of the selected model |
| `nicf.mat` / `nicf.npz` | Clustering export | selected features and their order, relevance, kernel layers and their feature pairs, cluster labels (first level and final), certainty, the cluster tree, the co-membership matrix |
| CSV tables | Clustering export | clusters (clinical value, clusters and certainty per participant), features (relevance, selected, order), cluster comparisons (first level and final) |
| `nicf_metadata.json` | Clustering export | participants, features, selected features in order, kernel layers, cluster counts, depth, toolbox version |
| figures (PNG, SVG) | Clustering export | the four clustering figures |
| `*_settings.json` | every export | the settings that produced the result |

Network array shapes: spatial `<Q>_networks` is \[participants × tasks × networks × channels × channels\]; space-by-time has `<Q>_spatial_networks` \[… × time pairs × channels × channels\] and `<Q>_temporal_networks` \[… × edges × T × T\]. Q is R, UY, UZ, S or CMI. The co-membership matrices of community detection are saved as `<Q>_consensus_comembership`.

## Python API

Everything the app does can be scripted from the `nit_toolbox` package, without the GUI. The example below runs the whole workflow.

```python
from nit_toolbox.io.loaders import Participant, TrialSpec, classify_tasks, load_clinical
from nit_toolbox.preprocessing.signals import PreprocessConfig, preprocess
from nit_toolbox.pipelines.common import PIDConfig
from nit_toolbox.pipelines.run import run_pipeline
from nit_toolbox.nicf.run import NICFConfig, run_nicf
from nit_toolbox.export import export_pipeline, export_nicf

names = ["P01", "P02", "P03"]
parts = [Participant(n, f"signals_{n}.csv", f"task_{n}.csv",
                     trial_spec=TrialSpec("id_column", 4)).load() for n in names]
classify_tasks(parts)          # 2-10 distinct values: discrete, recoded 0..N-1

cfg = PreprocessConfig(fs=1000.0, mode="envelope", lp_cutoff=20.0, downsample_fs=100.0)
fsets = [preprocess(p.emg_trials, p.task_trials, p.channel_names, p.task_names, cfg,
                    task_categories=p.task_categories) for p in parts]

res = run_pipeline(fsets, names, PIDConfig(domain="spatial", models=("R", "S", "UYZ", "CMI")), log=print)
export_pipeline(res, "out/pid_export")

F, feature_names = res.activation_features()
clinical = load_clinical("clinical.csv", column=0)   # 0-based numeric column, rows in participant order
nres = run_nicf(F, feature_names, names, clinical, NICFConfig(), log=print)
export_nicf(nres, "out/nicf_export")
```

Call `classify_tasks` on all participants together before preprocessing, as the Data page does; without it every task parameter is treated as continuous.

| Object | Main fields (defaults) |
| --- | --- |
| `PreprocessConfig` | `fs` (1000), `mode` (envelope, bands or none), `rectify`, `envelope_amplitude` (rectified or hilbert), `lp_cutoff` (20), `filter_order` (4), `bands`, `band_amplitude` (hilbert or rectified), `band_filter` (bandpass or hp\_lp), `phase_2d` (True), `downsample_fs`, `peak_normalise`, `time_normalise`, `bin_step` |
| `PIDConfig` | `domain` (spatial or spacetime), `per_trial` (False; spatial only), `pair_types` (amp-amp), `cross_band` (True), `within_channel` (False), `features`, `task_columns`, `models`, `community_detection` (True), `factorise` (True), `rank_override`, `seed` (42), `st_spatial_consensus` (link or louvain), `snm3f_reps`, `matlab_compat` (False) |
| `NICFConfig` | `p_value` (0.95), `n_null` (100), `n_eff` (participants), `discrete` (False), `standardise` (False), `recursive` (True), `max_depth` (8), `min_size` (3), `seed` (42) |

`run_pipeline` returns a `PipelineResult` with one `ModelResult` per quantity in `res.models` (rank, components, activations, VAF, consensus co-membership). `run_components` reruns community detection and factorisation on an existing result. `nit_toolbox.reload` reads any exported stage back.

With `PIDConfig(per_trial=True)`, `res.participants` holds one entry per trial (`recording|trial1`, …), and `res.recordings` and `res.trial_of` map them back. To choose the row dimensions of the feature matrix, as **Rows** does on the Clustering page:

```python
from nit_toolbox.nicf.shape import available_axes, shape_features

print(available_axes(res))     # e.g. ['participant', 'trial', 'task', 'module']
F, feature_names, row_names, row_participants = shape_features(res, ["participant", "trial"])
```

The clinical measure then needs one value per row of `F`; `row_participants` gives the participant of each row.

## Notes, limitations and troubleshooting

### Methodological notes

- **Neural PID** replaces the Monte Carlo exact Gaussian PID. The estimators are those of the [neural-PID repository](https://github.com/Davidoreilly12/neural-PID), one trained network per source-size combination. It runs in NumPy and agrees with the exact PID to within 0.0004 bits for R and 0.003–0.008 bits for U1, U2 and S on \[1 1 1\] (mean absolute error over 60 random matrices), and within 0.0005–0.0022 bits per atom on the larger sizes.
- **Percolation thresholding** finds the same thresholds as the original percolation analysis, by a bisection that tests connectivity against the network’s bottleneck edge. Thresholds are bit-identical and about 150 times faster.
- **Ties in copula normalisation:** variables with fewer than 90% unique values share their average rank in the PID and mRMR, so results do not depend on row order. The CMI keeps the standard estimator, which orders tied values by position.
- **Space-by-time CMI** takes the task at t2 for pairs of different time points, as the PID does.
- **mRMR** uses the PID criterion U + S − R with atom-specific permutation nulls. The null costs about 10 s per 1,000 feature pairs.
- **Louvain and Leiden** are stochastic; the seed (42 by default) is saved with the settings.

### Common messages

| Message or symptom | Cause | What to do |
| --- | --- | --- |
| “Space-time analysis needs equal-length trials” | trials differ in length | tick *Time-normalise trials* on the Preprocessing page |
| “Trial … has … samples; one network per trial needs at least 50 samples” | a trial is too short to be estimated on its own | untick *One network per trial*, or use longer trials |
| “… has N categories here; K of them have fewer than M samples” | a discrete task category is too small for the CMI within it | use more trials, fewer variables per node, or leave that task parameter out |
| “Participants differ in which task parameters are discrete” | participants were classified separately (scripts) | call `classify_tasks` on all participants together |
| “This discrete clinical measure has k categories; it must have exactly 2” | multi-category clinical measure | code it as separate 0/1 variables |
| participants named as having no row or a missing value | clinical table does not match the participant list | tick *Match rows to participants by ID column*, or fix the table |
| the null quantile is refused | too few permutations for the quantile | raise *Permutations for the null* so that 1/(N+1) &lt; 1 − quantile |
| a long run must stop | — | **Cancel** stops the running step; nothing already exported is affected, and networks that are already computed are kept |

## References

- *Rapid task decomposition and clustering of physiological timeseries: The Network-Information Toolbox (NIT).* Manuscript in preparation.
- Ó’Reilly D, Delis I. A network information theoretic framework to characterise muscle synergies in space and time. *Journal of Neural Engineering*. 2022;19(1):016031.
- O’Reilly D, Delis I. Dissecting muscle synergies in the task space. *eLife*. 2024;12:RP87651.
- O’Reilly D, Shaw W, Hilt P, de Castro Aguiar R, Astill SL, Delis I. Quantifying the diverse contributions of hierarchical muscle interactions to motor function. *iScience*. 2025;28(1):111613.
- O’Reilly D, Delis I. A network-information cluster framework for targeted identification of motor function biomarkers. *Network Neuroscience*. 2026;10(4):1099–1123.
- Ince RAA, Giordano BL, Kayser C, Rousselet GA, Gross J, Schyns PG. A statistical framework for neuroimaging data analysis based on mutual information estimated via a Gaussian copula. *Human Brain Mapping*. 2017;38(3):1541–1573.
- Neural PID estimators: [github.com/Davidoreilly12/neural-PID](https://github.com/Davidoreilly12/neural-PID).
