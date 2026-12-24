# NIT: Network-Information Toolbox

NIT is a standalone, low code toolbox for rapid task decomposition and clustering of physiological time series.

It is the software of the paper *Rapid task decomposition and clustering of physiological time series: The Network-Information Toolbox* (manuscript in preparation).

## What it does

NIT takes each participant's multichannel recordings and task parameters and works through five steps:

1. **Data**: load the signals and task parameters and set the trial structure. Task parameters with 2 to 10 distinct values are treated as discrete; any other parameter is treated as continuous.
2. **Preprocessing**: build the features (envelope, frequency-band amplitude and phase, or the signals as loaded) and align the trials.
3. **Application**: build undirected channel × channel networks for every participant.
   - **Partial information decomposition (PID)** splits the task information each pair of channels carries into redundant, unique and synergistic information, using [neural PID estimators](https://github.com/Davidoreilly12/neural-PID).
   - The **conditional mutual information (CMI)** measures the coupling between the channels that the task does not explain.
   - The networks are sparsified, their ranks are found by community detection, and they are factorised into spatial (and temporal) components shared across participants.
4. **Results**: view and export the components, each participant's activation coefficients and the networks.
5. **Clustering**: select the network activations that best explain a clinical measure (PID-based mRMR), cluster participants based on them, and compare clinical scores between clusters.

Everything runs in a desktop app with a point-and-click interface. A Python API is also available.

## Download and setup

### Windows app (no Python needed)

The app is a self-contained Windows program, so Python does not need to be installed. Download it from the [NIT v1.0.0 release page](https://github.com/DelisLab/NIT/releases/tag/v1.0.0).

1. Download `NIT-v1.0.0-windows.zip` from the [NIT v1.0.0 release page](https://github.com/DelisLab/NIT/releases/tag/v1.0.0).
2. Unzip it to any folder, for example `C:\NIT`. Keep the whole `NIT` folder together (about 300 MB): `NIT.exe` loads its libraries from the `_internal` folder beside it.
3. Double-click `NIT.exe`. If Windows SmartScreen warns about an unrecognised app, click **More info**, then **Run anyway**.
4. Optional: check the installation by running the self-test from a terminal in the `NIT` folder:

   ```
   NIT.exe --selftest
   ```

   This writes `selftest.log` beside the exe. Its last line reads `SELFTEST PASSED` when everything works.

To try the toolbox on synthetic data, choose **File > Load demo cohort** and follow the five steps.

### From source

With Python 3.14 or another recent version (NumPy 2 or later):

```
git clone https://github.com/DelisLab/NIT.git
cd NIT
pip install -r requirements.txt
python app.py
```

## Documentation

The full user guide is in [docs/NIT_documentation.md](docs/NIT_documentation.md). It covers:

- each step and its options;
- the file formats NIT reads and writes;
- saving settings and resuming from exported stages;
- the Python API;
- troubleshooting.

## Citation

If you use NIT, please cite the toolbox paper (manuscript in preparation) and the framework papers listed in the [References](docs/NIT_documentation.md#references) section of the documentation.

## Licence

NIT is free software, released under the [GNU General Public License v3.0](LICENSE). It includes the Gaussian-copula estimators of [gcmi](https://github.com/robince/gcmi) (Ince et al., 2017), also under the GPL v3.0.
