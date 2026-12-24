"""Hover descriptions for every option and section of the GUI.

Keys
  "attr"            a widget stored on the page as ``self.attr``
  "attr.key"        an item of a dict of widgets (``self.attr[key]``); "attr.*" for every item
  "group:Title"     a section (QGroupBox) by its title
  "button:Text"     a push button by its text
  "label:Text"      a plain label by its text
  "tab:Title"       a tab of a QTabWidget by its title
Labels of form rows get the description of their field.
"""
from __future__ import annotations

from PySide6.QtWidgets import QAbstractButton, QFormLayout, QGroupBox, QLabel, QTabWidget, QWidget

TIPS = {
    # ------------------------------------------------------------------ Data
    "data": {
        "group:Acquisition and trial structure": "How the files are read and split into trials.",
        "fs": "Sampling rate of the time series.",
        "trial_mode": "How each recording is split into trials.",
        "trial_value": "Number of trials, trial length (samples) or trial-ID column (from 0).",
        "task_cols": "Task columns to use, counted from 0. Empty = all.",
        "load_btn": "Read all files and check that they match.",
        "button:Add time-series files…": "One file per participant: rows = samples, columns = channels "
                                         "(.csv, .mat, .npy, .npz).",
        "button:Add task files…": "One file per participant, in the same order: one column per task parameter, "
                                  "rows per sample or per trial.",
        "button:Set task file for selected…": "Choose the task file for the selected participants.",
        "button:Remove selected": "Remove the selected participants from the list.",
        "button:Clear": "Empty the list.",
        "button:Load demo cohort": "Load a small simulated cohort.",
        "table": "Participants. Select a row to preview its signals; names can be edited.",
    },
    # ------------------------------------------------------------------ Preprocessing
    "pre": {
        "group:Signal representation": "Features extracted from each channel.",
        "mode_env": "One amplitude feature per channel.",
        "mode_bands": "Amplitude and/or phase in each frequency band.",
        "mode_none": "No filtering; each channel is one amplitude feature.",
        "group:Envelope options": "How the envelope is extracted.",
        "lp": "Low-pass cut-off.",
        "order": "Butterworth order (applied forward and backward).",
        "env_amp": "Amplitude taken before the low-pass.",
        "ds": "New sampling rate after the low-pass.",
        "group:Frequency bands (4th-order zero-phase Butterworth)": "Bands and the features taken from each.",
        "phase2d": "On: cos φ and sin φ form one 2-variable source. Off: two separate features.",
        "band_amp": "How amplitude is taken from each band-passed signal.",
        "band_filter": "Filter design for each band.",
        "bands": "Tick Amplitude and/or Phase for each band. Low = High = 0 is the full wave.",
        "button:Add band": "Add a band.",
        "button:Add full wave": "Add the full wave (no band-pass).",
        "button:Remove band": "Remove the selected bands.",
        "button:Paper defaults": "Restore the published bands.",
        "group:Trial alignment (required for space-time analysis)": "Gives all trials the same length.",
        "tn": "Points per trial (cubic spline).",
        "bin": "Bin size in samples.",
        "peak": "Divide each channel by its peak across trials.",
        "group:Channels to include": "Channels that become network nodes.",
        "channels": "Tick the channels to include.",
        "prev_part": "Participant in the preview.",
        "prev_chan": "Channel in the preview.",
        "run_btn": "Preprocess every participant.",
        "export_btn": "Save the preprocessed data in the input format, named <input>_processed.",
    },
    # ------------------------------------------------------------------ Application
    "pid": {
        "group:Model": "Spatial or space-by-time networks.",
        "spatial": "One network per participant over all samples, with the trials pooled.",
        "per_trial": "One network per trial from its own samples (e.g. per gait cycle); factorised across all trials.",
        "spacetime": "Networks across trials for every pair of time points. Needs equal-length trials.",
        "group:Network nodes and feature combinations": "Which channel features are coupled. Needs frequency bands "
                                                        "(Preprocessing).",
        "pt.amp-amp": "Amplitude with amplitude.",
        "pt.phase-phase": "Phase with phase.",
        "pt.amp-phase": "Amplitude of channel i with phase of channel j (undirected; one value per pair).",
        "pt.phase-amp": "Phase of channel i with amplitude of channel j (undirected; one value per pair).",
        "cross_band": "Also couple different bands, e.g. alpha with beta.",
        "within": "Couple different features of the same channel. Needs several bands or amplitude-phase "
                  "combinations.",
        "features": "Features to build networks from.",
        "group:Task parameters": "One set of networks per task parameter.",
        "tasks": "Task parameters to analyse. 2-10 distinct values: discrete (CMI gccmi_ccd); else gccmi_ccc.",
        "group:Community detection and dimensionality reduction": "Steps run after the networks are sparsified.",
        "do_cd": "Finds the number of components (ranks).",
        "do_dr": "Extracts components and the activation coefficients used by the clustering.",
        "group:Analysis and model ranks": "What is computed, and how many components to extract.",
        "measure": "PID: task-related. CMI: task-irrelevant.",
        "model_cb.R": "Task information shared by both channels.",
        "model_cb.S": "Task information available only from both channels together.",
        "model_cb.UYZ": "Task information carried by one channel only.",
        "model_cb.CMI": "Coupling that the task does not explain.",
        "rank_s.*": "Number of spatial components. auto = chosen by community detection.",
        "rank_t.*": "Number of temporal components (space-by-time only). auto = chosen by community detection.",
        "est_btn": "List the networks and the number of estimates without running.",
        "run_btn": "Run the analysis.",
    },
    # ------------------------------------------------------------------ Results
    "res": {
        "model": "Interaction type shown.",
        "button:Export results…": "Save results, networks, settings and figures.",
        "l_part": "Participant shown.",
        "l_task": "Task parameter shown.",
        "l_net": "Feature combination shown.",
        "l_atom": "Quantity shown.",
        "l_kind": "Processing stage, or spatial / temporal view.",
        "l_pick": "One time pair or channel pair, or the mean.",
        "tab:Spatial modules": "Spatial components (channel x channel).",
        "tab:Temporal modules": "Temporal components (time x time).",
        "tab:Activation coefficients": "Strength of each component per participant and task.",
        "tab:High-dimensional networks": "Networks before dimensionality reduction.",
    },
    # ------------------------------------------------------------------ NICF
    "nicf": {
        "group:Features": "Features for clustering. Rows: dimensions along the rows; the rest become columns.",
        "src_pid": "Use the activation coefficients from step 3.",
        "src_file": "Use a file: one row per participant, one column per feature.",
        "button:Browse…": "Choose the feature file.",
        "group:Clinical measure (required; distinct from the task parameters)":
            "Guides feature selection and is compared between clusters.",
        "clin_btn": "Load a table of clinical variables (.csv, .xlsx, ...), one row per participant.",
        "clin_sheet": "Excel sheet holding the variables.",
        "clin_col": "Column to use as the clinical measure.",
        "match_id": "Find each participant's row by its code, in any order. Unticked: row 1 is the first "
                    "participant, and so on.",
        "id_col": "Column of participant codes. A code matches a name that is or contains it.",
        "combine": "For a participant on several rows (trials, strides): average them, take the median, or stop.",
        "discrete": "Tick for a two-category measure.",
        "group:mRMR feature selection": "Keeps features that are informative about the clinical measure and not "
                                        "redundant.",
        "pcut": "Pairwise information counts only above this null quantile.",
        "nperm": "Null samples per feature pair. The smallest p-value is 1/(N+1); more is slower but finer.",
        "group:Kernel network and clustering": "Participant similarity networks, divided with Leiden.",
        "standard": "Put features on the same scale.",
        "mode": "Keep dividing the clusters, or divide once.",
        "depth": "Maximum number of divisions.",
        "minsize": "Smaller clusters are not divided.",
        "run_btn": "Select features and cluster the participants.",
        "button:Export clustering results…": "Save results, settings and figures.",
        "t_feat": "Relevance and selection order of every feature.",
        "t_stat": "Two clusters: Mann-Whitney U. More than two: Kruskal-Wallis.",
        "t_clu": "Cluster and certainty of every participant.",
        "cm_level": "Division shown.",
        "stat_level": "Cluster level compared.",
        "tab:Feature selection": "Relevance of every feature.",
        "tab:Co-membership + certainty": "How consistently participants cluster together.",
        "tab:Dendrogram": "Tree of the divisions.",
        "tab:Cluster comparison": "The clinical measure compared between clusters.",
        "tab:Cluster table": "Cluster and certainty of every participant.",
    },
}


def _widgets(page, key):
    if "." in key:
        attr, item = key.split(".", 1)
        d = getattr(page, attr, None)
        if not isinstance(d, dict):
            return []
        return list(d.values()) if item == "*" else [d[item]] if item in d else []
    w = getattr(page, key, None)
    return [w] if isinstance(w, QWidget) else []


def apply_tips(page, tips):
    """Set the hover description of every listed widget; returns keys that matched nothing."""
    unused = []
    for key, text in tips.items():
        kind, _, name = key.partition(":") if ":" in key else ("attr", "", key)
        hit = False
        if kind == "attr":
            for w in _widgets(page, name):
                w.setToolTip(text)
                hit = True
        elif kind == "group":
            for w in page.findChildren(QGroupBox):
                if w.title() == name:
                    w.setToolTip(text)
                    hit = True
        elif kind == "button":
            for w in page.findChildren(QAbstractButton):
                if w.text() == name:
                    w.setToolTip(text)
                    hit = True
        elif kind == "label":
            for w in page.findChildren(QLabel):
                if w.text() == name:
                    w.setToolTip(text)
                    hit = True
        elif kind == "tab":
            tws = page.findChildren(QTabWidget) + ([page] if isinstance(page, QTabWidget) else [])
            for tw in tws:
                for i in range(tw.count()):
                    if tw.tabText(i) == name:
                        tw.setTabToolTip(i, text)
                        hit = True
        if not hit:
            unused.append(key)
    # form-row labels describe their field
    for form in page.findChildren(QFormLayout):
        for r in range(form.rowCount()):
            lab = form.itemAt(r, QFormLayout.LabelRole)
            fld = form.itemAt(r, QFormLayout.FieldRole)
            if lab and fld and lab.widget() and fld.widget() and fld.widget().toolTip():
                lab.widget().setToolTip(fld.widget().toolTip())
    return unused
