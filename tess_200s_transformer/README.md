# TESS 200 s Planet Transformer

A transformer that reads TESS light curves and scores how likely each one is to contain a
transiting exoplanet. It adapts the model of
[Salinas et al. (2025)](https://arxiv.org/abs/2502.07542), which was trained on 30-minute TESS
data from Sectors 1-26, to the newer **200-second** full-frame-image data from **Sectors 56-81**,
used at full resolution (no binning).

Train: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Connor-Codess/MlClub_PlanetFinders/blob/tess-200s-transformer/tess_200s_transformer/colab_train.ipynb)

Search for new candidates: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Connor-Codess/MlClub_PlanetFinders/blob/tess-200s-transformer/tess_200s_transformer/colab_search.ipynb)

**Contents**
1. [The idea in one minute](#the-idea-in-one-minute)
2. [Quick start](#quick-start)
3. [The data](#the-data)
4. [The model](#the-model)
5. [Training](#training)
6. [Evaluation](#evaluation)
7. [Searching for new planets](#searching-for-new-planets)
8. [What we changed from the paper](#what-we-changed-from-the-paper)
9. [Repository layout](#repository-layout)
10. [Recreating everything from scratch](#recreating-everything-from-scratch)
11. [Known limitations](#known-limitations)
12. [References](#references)

---

## The idea in one minute

TESS photographs most of the sky every 200 seconds for about 27 days at a time (one "sector").
For each star, that gives a **light curve**: its brightness over time. When a planet passes in front
of its star, the star dims slightly for an hour or a few hours, then recovers. That dip is a
**transit**, and it repeats every orbit.

The hard part is that other things also make stars dim:

- **Eclipsing binaries (EBs):** two stars orbiting each other and blocking each other's light. Their
  eclipses can look like planet transits, especially when the binary is faint and blended with a
  brighter neighbor.
- **Instrument effects:** scattered light, pointing jitter, and spacecraft events.
- **Stellar variability:** spots, pulsations and flares.

So the model gets three time series per light curve, not just brightness:

| Series | What it is | Why it helps |
|---|---|---|
| **Flux** | The star's corrected brightness (PDCSAP) | Shows the dip itself |
| **Centroid** | How far the star's measured position shifts from its usual spot | If the "dip" comes from a neighboring star, the measured position moves during the dip. A real planet barely moves it. |
| **Background** | The sky brightness around the star | Scattered light and other systematics show up here, so the model can tell a real dip from an instrument effect |

The model outputs one number from 0 to 1: the probability that the light curve contains a planet
transit. It is trained on light curves whose answer is known from catalogs, then run on all
4.16 million light curves to find new candidates.

---

## Quick start

### On Google Colab (recommended)

1. Click **Open In Colab** above.
2. Choose **Runtime > Change runtime type > T4 GPU**.
3. Run the cells in order. Checkpoints go to your Google Drive under `planetfinders/run1/`.
4. If Colab disconnects, run the cells again. Training continues from the last checkpoint.

### On any machine with a GPU

```bash
git clone -b tess-200s-transformer https://github.com/Connor-Codess/MlClub_PlanetFinders.git
cd MlClub_PlanetFinders/tess_200s_transformer
pip install -r requirements.txt

python train.py --smoke                                     # two-minute check that everything works
python train.py --output-dir runs/run1                      # full training
python train.py --output-dir runs/run1 --resume             # continue after an interruption
python evaluate.py --output-dir runs/run1                   # test-set metrics and plots
python predict.py --checkpoint runs/run1/best.pt --data <dataset> --split <split> --output scores.csv
```

The dataset downloads automatically from Hugging Face the first time (about 4 GB). Every setting
in [`planetfinder/config.py`](planetfinder/config.py) can be changed from the command line, for
example `--d-model 256 --lr 5e-4 --conv-strides 4 1`.

---

## The data

Training uses [`nyu-planet-finders/tess-ffi-200s-train`](https://huggingface.co/datasets/nyu-planet-finders/tess-ffi-200s-train),
built from [`nyu-planet-finders/tess-ffi-200s-unbinned`](https://huggingface.co/datasets/nyu-planet-finders/tess-ffi-200s-unbinned):
every TESS-SPOC full-frame-image light curve from Sectors 56-81, about 160,000 stars per sector,
4.16 million light curves in total. The exact row counts per split and label are in the dataset's
README on Hugging Face.

### Labels

| Label | Source | Light curves | Stars |
|---|---|---|---|
| `planet` | ExoFOP TOIs confirmed or known planets (CP, KP) and NASA Exoplanet Archive confirmed transiting planets | 2,176 | 971 |
| `eclipsing_binary` | TESS-EBs catalog (Prsa et al. 2022) | 6,516 | 1,834 |
| `false_positive` | ExoFOP TOIs dispositioned FP (mostly EBs and blends) | 1,385 | 559 |
| `non_transit` | Random light curves of stars in none of the catalogs, one per star | 50,000 | 50,000 |

**Why labeling needs care.** Catalogs list stars, but a star's planet does not transit in every
sector: a 40-day orbit can miss a 27-day sector entirely, or a transit can fall in a data gap.
Labeling such a light curve "planet" would teach the model that a flat light curve is a planet.
So each light curve is labeled on its own:

1. The catalog's transit schedule (period and one reference transit time) is projected into that
   sector.
2. A predicted transit counts only if its timing uncertainty, which grows with every orbit since
   the reference transit, is under 25% of the transit's duration, and at least half its cadences
   are good data.
3. The dip is measured at those times. The light curve is labeled only if the dip is significant
   (signal-to-noise at least 5) and its depth matches the catalog (0.5-2x; 0.33-3x for EBs).

This removed, for example, thousands of small Kepler-field planets that are real but too shallow to
see in one TESS sector.

**Non-transit negatives** are sampled to match the labeled light curves' mix of sectors and star
brightness, so the model cannot learn shortcuts like "light curves from the Kepler field are
planets" or "low-noise light curves are planets".

### Preprocessing

- We keep only three time series: flux, centroid and background, stored as float16, which halves
  the size while losing almost no information.
- We keep only cadences with `quality == 0` where time, flux, background and both centroid
  coordinates are finite. Gaps are squeezed out, as in the paper.
- **Centroid** = sqrt((row - median row)^2 + (col - median col)^2): the shift from the star's
  median position. (The paper's formula uses absolute CCD positions, which are dominated by where
  the star sits on the detector; the shift is what the paper says it wants to measure.)
- **Flux spikes** (cosmic rays, glints) above the median + 5 standard deviations are capped, so a
  single bad point cannot squash the normalization. Only upward spikes: transits and eclipses
  always dip down, so they are never touched.
- Each light curve is fixed to one length, the 95th percentile of good-cadence counts (about
  11,300 cadences): longer ones are truncated, shorter ones are repeated from the start (as in the
  paper). `n_real` records how many points are real.
- Each series is standardized (subtract the mean, divide by the standard deviation), then mapped
  linearly to [-1, 1], as in the paper.
- The data is split 80/10/10 into train, validation and test **by star**, so a star's sectors never
  appear in two splits, stratified by label, with a fixed seed.

---

## The model

```
 input (batch, 3, ~11,300)          flux, centroid, background at 200 s cadence
        |
 ConvEmbedding                      Conv1d(3 -> 256, kernel 9, stride 4) + GELU
        |                           Conv1d(256 -> 512, kernel 5, stride 2) + GELU
 (batch, ~1,400, 512)               each token = 8 cadences (~27 min), sees 25 cadences (~83 min)
        |
 + sinusoidal positional encoding   tells the encoder where each token is in time
        |
 TransformerEncoder x 4             4 attention heads, feed-forward 2048, dropout 0.1, pre-norm
        |
 average over tokens                (batch, 512)
        |
 Linear(512 -> 1)                   one logit; sigmoid(logit) = P(planet)
```

13.3 million parameters ([`planetfinder/model.py`](planetfinder/model.py)).

**Why the convolutions downsample.** The paper fed the transformer 1,000 points of 30-minute data.
Our 200 s light curves are about 11,300 points, and the cost of attention grows with the square of
the sequence length: attending over every cadence would cost about 64x more and does not fit on a
16 GB GPU. The two convolution layers (the paper also embeds with two) use a stride so the
transformer sees about 1,400 tokens, close to the paper's 1,000.

**Why this is better than binning.** Binning 9 cadences into one averages them into a single
number. A strided convolution sees the full-resolution data and learns 512 numbers per token, so
it can keep what matters for classification, like the shape of a dip (planet transits are
flat-bottomed with gentle edges; many EB eclipses are V-shaped). Transits last one to several
hours, so even short ones span several tokens. The stride is a setting (`--conv-strides`), so the
trade-off can be measured: `--conv-strides 4 1` gives about 2,800 tokens at about 4x the cost.

**Why the attention helps.** A transit repeats. Self-attention lets every part of the light curve
compare itself with every other part, so the model can notice that two dips have the same depth
and duration (a planet), or that alternate dips differ in depth (an EB's primary and secondary
eclipses), or that a dip coincides with a jump in the background (an instrument effect).

---

## Training

| Setting | Value | Paper |
|---|---|---|
| Batch size | 120, as 3 micro-batches of 40 with gradient accumulation | 120 |
| Iterations per epoch | 400 | 400 |
| Epochs | 200 (or until `--max-hours`) | 200 |
| Optimizer | Adam, learning rate 0.001 | same |
| Learning-rate schedule | x0.8 after 5 epochs without validation improvement | -20% after 5-10 epochs |
| Warm-up | linear over the first 400 steps | not stated |
| Gradient clipping | norm 1.0 | not stated |
| Dropout | 0.1 | 0.1 |
| Loss | binary cross-entropy | sigmoid output |
| Precision | float16 mixed precision on T4, bfloat16 on A100/L4 | not stated |

**Balanced batches.** There are 50,000 non-transit light curves and about 1,700 planet light
curves in the training split. Sampled at random, the model would mostly learn "nothing here".
As in the paper, every batch has equal thirds: planets, EB-like light curves (EBs plus false
positives, the hardest negatives), and non-transit light curves
([`planetfinder/data.py`](planetfinder/data.py)).

**Augmentation** (training only, [`planetfinder/augment.py`](planetfinder/augment.py)), each
applied with probability 0.5. None of them change the answer: a transit is still a transit when
moved or reversed.

| Augmentation | What it does |
|---|---|
| White noise | Adds Gaussian noise of random strength |
| Roll | Shifts the light curve in time, wrapping around |
| Split-and-swap | Cuts it into 2-4 pieces and reorders them. The paper names this without defining it; this is our interpretation. |
| Mirror | Reverses time |

Roll, split-and-swap and mirror move all three series together, so a dip in flux stays aligned
with any centroid shift that comes with it.

**Checkpoints and resuming.** `last.pt` is saved every 200 steps and at the end of every epoch,
with the model, optimizer and exact position in the epoch, so `--resume` continues where training
stopped. `best.pt` is the model with the best validation AUC-ROC. `--max-hours` stops cleanly
before a time limit. If the GPU runs out of memory, the micro-batch size halves automatically while
the effective batch stays 120.

**How long it takes.** On a Colab T4 we estimate roughly 13 minutes per epoch, so about 50 epochs
in a 12-hour session. The log prints the real speed after the first steps and an estimate of how many
epochs fit in `--max-hours` after the first epoch. The paper's full 200 epochs took about 30 hours
on their hardware; plan on several sessions or a faster GPU for a full run.

**Outputs** in `--output-dir`: `last.pt`, `best.pt` (best validation AUC-ROC), `best_pr.pt` (best
validation PR-AUC), `history.csv` (one row of metrics per epoch), `config.json`.

**Two "best" checkpoints.** AUC-ROC (the paper's metric) and PR-AUC often peak at different epochs.
PR-AUC is dominated by the model's most confident predictions, which is what a search looks at, so
it is kept separately. Pick between them on validation (both store their validation metrics), then
evaluate the chosen one on test once: `python evaluate.py --output-dir runs/run1 --checkpoint
runs/run1/best_pr.pt` writes `metrics_best_pr.json` and matching plots next to the `best.pt` ones.

---

## Evaluation

```bash
python evaluate.py --output-dir runs/run1
```

- **AUC-ROC** (the paper's main metric): the probability that a random planet light curve scores
  higher than a random non-planet one. 0.5 is guessing, 1.0 is perfect. Unaffected by class
  balance. The paper reports 0.88.
- **PR-AUC**: area under the precision-recall curve. More demanding than AUC-ROC when planets are
  rare, as they are in a real search.
- **F1, precision, recall** at a threshold. The threshold is chosen on the **validation** split
  (the one maximizing F1), then applied unchanged to test, so test results are not tuned on test
  data.
- **AUC-ROC by kind of non-planet**: planets vs eclipsing binaries, vs false positives, and vs
  non-transit light curves, each computed separately. The overall AUC is dominated by the
  non-transit light curves (84% of the negatives), which are the easy case: every labeled planet
  has a clearly visible dip, and a flat light curve does not. Planets vs eclipsing binaries, which
  both have dips, is the hard part and the number to watch.
- **Per-label summary**: for each label, its mean score and the fraction flagged as planets. For
  planets this is recall; for EBs, false positives and non-transit light curves it is the
  fraction that fools the model. This shows what the model confuses.

Outputs: `metrics.json`, `scores_test.csv`, `roc.png`, `pr.png`, `score_histogram.png`.

**Breaking results down** (`analyze.py`, after `evaluate.py` with the same `--checkpoint`): recall
for planets, and the wrongly-flagged rate for eclipsing binaries, false positives and non-transit
light curves, split by the dip's signal-to-noise ratio, the number of transits in the sector, the
measured depth, star brightness, and how much of the input is repeat padding; plus planet-vs-EB
AUC within each SNR bin. It joins the test scores with the labeling details stored in the dataset
repo under `label_details/` (SNR and transit counts describe the catalog signal behind each label).

```bash
python analyze.py --output-dir runs/run2 --checkpoint runs/run2/best_pr.pt
```

`predict.py` scores any light curves already preprocessed like the training set (for example the
test split) and writes a CSV sorted by score.

---

## Searching for new planets

The labeled light curves are about 1% of the 4.16 million, so a search over all of them is mostly
data the model has never seen. Open `colab_search.ipynb` (badge at the top), or:

```bash
python search.py --checkpoint runs/run1/best.pt --output-dir search/run1
python candidates.py --search-dir search/run1 --run-dir runs/run1 --checkpoint runs/run1/best.pt
```

**Why there is no "search dataset".** Preprocessed like the training set, all 4.16 million light
curves would be about 290 GB (3 x 11,585 x 2 bytes each). Instead `search.py` streams the raw
dataset one file (about 10,000 light curves) at a time: download, preprocess, score on the GPU,
keep the scores, delete the file, while the next file downloads in the background. Finished files
are skipped on a rerun, so it resumes after a disconnect.

**Matching the training input exactly.** A light curve has to be preprocessed exactly like the
training set, with the same length (11,585, read from the training dataset's README), or its score
means nothing. `planetfinder/preprocess.py` is a line-for-line copy of the training-set
preprocessing, and a unit test checks that both give identical output. One subtlety: the raw
Hugging Face dataset stores the centroid columns as float32, while the original MAST files (which
the training set was built from) store them as float64. Flux and background match exactly; the
centroid series differs by up to about 0.01 on the [-1, 1] scale, well below the noise added
during training. So the search screens everything from the fast Hugging Face copy, and
`candidates.py` re-scores every promising light curve of an unknown star from the original MAST
files, so the final ranking uses exactly the training-time input.

**From scores to candidates** (`candidates.py`):
1. Known objects are marked and excluded: ExoFOP TOIs of any disposition, NASA Exoplanet Archive
   confirmed planets, and TESS-EBs eclipsing binaries.
2. Light curves of unknown stars scoring within 0.1 of the threshold are re-scored from MAST.
3. Each star's sectors are combined: highest score, and how many sectors scored above the threshold
   (chosen on validation by `evaluate.py`). A signal in several sectors is far more convincing
   than one in a single sector.
4. The stars that remain are checked against more catalogs (`planetfinder/crossmatch.py`), and any
   star listed in one is moved to `known_elsewhere.csv`:
   - by TIC ID: ExoFOP community TOIs (CTOIs, where Planet Hunters TESS posts its candidates) and
     TESS Ten Thousand EBs (Kostov et al. 2025);
   - by KIC ID: Kepler Objects of Interest and the Kepler EB catalog (Kirk et al. 2016);
   - by position (within 5"): Gaia DR3 eclipsing binaries, AAVSO VSX, ASAS-SN variables, SIMBAD.

   Variable-star catalogs also list rotating and pulsating stars, and planets orbit those too, so
   only eclipsing, ellipsoidal, spectroscopic-binary and planet types are excluded; other types are
   kept and shown in the `*_type` columns (`--exclude-all-variables` excludes them as well). A known
   eclipsing binary 5-42" away (one to two TESS pixels) is a possible blend: the star is kept and
   `near_known_variable` is set. `crossmatch_summary.txt` lists every catalog with its match count,
   or `NOT CHECKED` and the reason if a service could not be reached, so a missing check is never
   silent. VizieR and SIMBAD are queried at CDS with the Harvard mirrors as fallback.
   `--skip-crossmatch` turns this step off.
5. The list is ranked by number of flagged sectors, then score, and the top candidates' light
   curves are plotted.

As a sanity check it reports what fraction of known planet hosts were flagged. Candidates still need
vetting before they mean anything; see the next section.

Outputs in the search folder: `scores/` (one score per light curve), `top/` (preprocessed arrays of
the highest scorers), `exact_scores.csv`, `candidates.csv`, `known_elsewhere.csv`,
`crossmatch_summary.txt`, `candidate_plots/`.

---

## Vetting the candidates

`vet.py` follows the paper's vetting (Salinas et al. 2025, Section 6) on every star in
`candidates.csv`. It needs only a CPU and internet access (MAST, VizieR):

```bash
python vet.py --search-dir search/run1
```

**Multi-transit signals** (two or more transits in a flagged sector):
1. BLS on each flagged sector gives the period, epoch, duration and depth.
2. Planet radius r_p = r_* sqrt(d (c + 1)), with the TIC stellar radius (Gaia DR3 if the TIC has
   none) and contamination ratio c. Above 1.8 Jupiter radii is rejected, as in the paper.
3. DAVE (Kostov et al. 2019), which the paper used to check for secondary eclipses, centroid shifts
   and odd/even depth differences. A failure in any sector rejects the star.
4. The survivors get a review page (`vetting/review/<tic>.png`) for the final human check: the
   light curve, the folded transit with the fitted model, odd vs even transits, the secondary
   eclipse window, the BLS periodogram, the difference image with the target position, and the
   numbers.

**Single-transit signals:** the deepest single dip, the same radius cut, a centroid check that the
dip is on the target, the paper's cut on Gaia DR3 radial-velocity error (above 2 km/s), and a search
of every TESS-SPOC sector of the star on MAST (back to Sector 1) for more dips of the same depth.
Gaia DR3 is slow to query and can only remove a star, so it is looked up after vetting, only for
the stars that passed and need it (single transits, and stars with no TIC radius), which are then
re-vetted with it.

**DAVE on 200 s data.** DAVE is Python 2 code whose TESS pipeline only reads SPOC 2-minute and
eleanor light curves, so `planetfinder/dave/` carries the parts that make its decision, ported to
Python 3: Coughlin's model-shift test (the original C++, compiled with g++ on first use) with
DAVE's RoboVet rules, the per-transit difference-image centroids with DAVE's Gaussian PRF fit, and
the SWEET variability test. Departures from DAVE, each documented in the code:
- Centroid offsets are measured from the target's catalog position (from the pixel file's WCS),
  not from a single-Gaussian fit to the out-of-transit stamp. In crowded TESS stamps that fit lands
  on a brighter neighbour, and DAVE's version failed 7 of 20 known planets on centroids alone. A
  significant offset also has to exceed half a pixel (about 10 arcsec) to fail.
- Transits cut by a data gap or the sector edge are left out of the tests; their biased depths
  were failing known planets on odd/even.
- SWEET is reported on the review page but does not reject, since the paper lists DAVE's checks as
  secondary, centroid and odd/even. DAVE's LPP metric (Octave) is not included.

**Choices the paper left to the eye.** The paper sorted single from multi-transit signals by
visual inspection. Here a sector is multi-transit when BLS finds two or more transits at
signal-to-noise 7, and the transits other than the deepest add up to signal-to-noise 5 on their
own; a star with no dip at signal-to-noise 7 in any flagged sector is rejected as noise, and a
single dip with no data right before or after it (a gap or the sector edge) is rejected as a likely
ramp. For the same reason a multi-transit signal needs at least two transits fully covered by data:
PDC light curves often dip for a day after a data gap, and BLS happily lines those up. Light
curves whose per-cadence scatter exceeds 25% of the flux (stars far below the TESS limit) and
dips deeper than 50% are rejected outright.

**Checked on known objects** (one sector each, from the training labels):

| Known objects | Passed |
|---|---|
| Confirmed planets, two or more transits (20) | 17 |
| Planets with one transit in the sector (15) | 11 (2 removed by the paper's Gaia RV-error cut) |
| TOI false positives (15) | 4 |
| TESS-EBs eclipsing binaries (20) | 2 |

Outputs in `vetting/`: `vetting.csv` (one row per star, with the step that removed it),
`vetting_sectors.csv` (DAVE results per sector), `vetting_summary.txt` (how many stars each step
removed), `review/`. Finished stars are skipped on a rerun.

---

## What we changed from the paper

| | Paper | Here | Why |
|---|---|---|---|
| Data | Sectors 1-26, 30-minute cadence | Sectors 56-81, 200 s cadence, unbinned | Newer, higher-resolution data |
| Sequence length | 1,000 points (median) | about 11,300 points (95th percentile) | Same time span at 9x the resolution; the 95th percentile avoids truncating transits away |
| Conv embedding | two layers | two layers with stride 4 and 2 | Keeps attention affordable (about 1,400 tokens) |
| Centroid | sqrt(x_row^2 + y_col^2) of positions | shift from the median position | Measures the displacement, as the paper intends |
| Outlier handling | not stated | upward-only flux cap at median + 5 sigma | Single spikes would squash the normalization |
| Labels | TESS-EBs, ExoFOP, Yu et al. 2019 | ExoFOP, NASA Exoplanet Archive, TESS-EBs, with per-sector ephemeris and dip checks | The paper's catalogs mostly cover Sectors 1-26 |
| Planet-signal injection | injected planet and EB signals into non-transit light curves | not implemented yet | Planned |
| Training stability | not stated | warm-up, gradient clipping | Standard for transformers at learning rate 0.001 |

---

## Repository layout

```
tess_200s_transformer/
|-- README.md               this file
|-- colab_train.ipynb       train and evaluate on Google Colab
|-- requirements.txt
|-- train.py                training loop with balanced batches, checkpoints and resume
|-- evaluate.py             test-set metrics and plots
|-- analyze.py              test performance by SNR, number of transits, depth, brightness
|-- predict.py              score light curves already preprocessed like the training set
|-- search.py               score all 4.16M raw light curves, streaming file by file
|-- candidates.py           remove known objects, re-score from MAST, rank, plot
|-- vet.py                  vet the candidates as in the paper: BLS, radius cut, DAVE, review pages
|-- colab_search.ipynb      run the search, candidates and vetting on Google Colab
|-- planetfinder/
|   |-- config.py           every setting, with the paper's values where given
|   |-- data.py             loading the dataset, balanced batch sampler
|   |-- augment.py          training augmentations
|   |-- model.py            the transformer
|   |-- metrics.py          AUC-ROC, PR-AUC, F1, threshold choice, per-label summary
|   |-- preprocess.py       the training-set preprocessing, shared with the search
|   |-- mast.py             read original light-curve files from the public MAST bucket
|   |-- crossmatch.py       check candidates against CTOIs, KOIs, EB and variable-star catalogs
|   |-- vetting.py          BLS, radius, single-transit checks, stellar parameters
|   |-- review.py           review pages for human vetting
|   |-- dave/               DAVE's model-shift, centroid and SWEET tests, ported to Python 3
|   `-- inference.py        device and precision selection, scoring, checkpoint I/O
|-- data_pipeline/          the scripts that built the dataset (see its README)
`-- tests/                  unit tests: python -m pytest tests
```

---

## Recreating everything from scratch

1. **Raw light curves:** `data_pipeline/tess_200s_reduce.py` and `tess_200s_upload.py` read every
   Sector 56-81 TESS-SPOC light curve from MAST and publish them to Hugging Face.
2. **Labels:** `tess_200s_labels.py` (planets and false positives), then
   `tess_200s_eb_labels.py` (eclipsing binaries).
3. **Training set:** `tess_200s_build_train.py` samples negatives, preprocesses and splits.
4. **Model:** this folder.

Step-by-step instructions are in [`data_pipeline/README.md`](data_pipeline/README.md). Steps 1-3
were run in TIKE, MAST's JupyterHub, which is close to the TESS data.

---

## Known limitations

- **Possible EBs among the negatives.** Screening negatives against Gaia DR3 eclipsing binaries was
  skipped because the Gaia archive was down. Roughly 1% of non-transit light curves may be unknown
  EBs. Scoring the training negatives with models that did not train on them (k-fold) would flag
  them.
- **Fewer EBs than the paper** (about 6,500 light curves from 1,834 stars, against about 17,000).
- **Repeat padding can duplicate a transit.** A short light curve is filled by repeating its start,
  so a transit near the beginning can appear twice. The paper does the same; zero-padding with an
  attention mask would avoid it.
- **Labels are only as good as the catalogs** and the ephemeris checks; some planet hosts with
  stale ephemerides were left out rather than mislabeled.
- **Very short transits** (under about 30 minutes) are compressed into one or two tokens by the
  strided embedding.

---

## References

- Salinas, H., Brahm, R., Olmschenk, G., Barry, R. K., Pichara, K., Ishitani Silva, S., Araujo, V.
  (2025). *Exoplanet Transit Candidate Identification in TESS Full-Frame Images via a
  Transformer-Based Algorithm.* MNRAS. [arXiv:2502.07542](https://arxiv.org/abs/2502.07542)
- Caldwell, D. A., et al. (2020). TESS Science Processing Operations Center FFI Target List
  Products. RNAAS 4, 201. [doi:10.17909/t9-wpz1-8s54](https://doi.org/10.17909/t9-wpz1-8s54)
- Prsa, A., et al. (2022). TESS Eclipsing Binary Stars. I. ApJS 258, 16.
- ExoFOP TESS Objects of Interest: <https://exofop.ipac.caltech.edu/tess/>
- NASA Exoplanet Archive, Planetary Systems Composite Parameters: <https://exoplanetarchive.ipac.caltech.edu/>
- Vaswani, A., et al. (2017). Attention Is All You Need. NeurIPS.
- Kostov, V. B., Mullally, S. E., Quintana, E. V., et al. (2019). Discovery and Vetting of
  Exoplanets. I. AJ 157, 124. [DAVE](https://github.com/exoplanetvetting/DAVE)
- Coughlin, J. L., et al. (2016). Planetary Candidates Observed by Kepler. VII. ApJS 224, 12
  (the model-shift test).
- Kovacs, G., Zucker, S., Mazeh, T. (2002). A box-fitting algorithm in the search for periodic
  transits. A&A 391, 369.
