# Data pipeline

These five scripts turn raw TESS data into the training set
[`nyu-planet-finders/tess-ffi-200s-train`](https://huggingface.co/datasets/nyu-planet-finders/tess-ffi-200s-train).
They were run in [TIKE](https://timeseries.science.stsci.edu/), MAST's JupyterHub, which sits in
the same AWS region as the public TESS bucket, so downloads from MAST are fast and free.

Run them in order, each from the same folder. In a notebook, save each one with
`%%writefile <name>.py` and run it with `!python <name>.py ...`; running the code directly in a
cell does not work, because Jupyter passes its own command-line arguments.

| Step | Script | What it does | Output |
|---|---|---|---|
| 1 | `tess_200s_reduce.py` | Reads every TESS-SPOC 200 s light curve (Sectors 56-81) from MAST S3 and writes them as parquet, 10,000 stars per file, unbinned and unnormalized. | `tessFFI_200s/sXXXX/part-NNN.parquet` |
| 1b | `tess_200s_upload.py` | Runs alongside step 1: uploads each finished part to Hugging Face, verifies it, deletes the local copy. | [`nyu-planet-finders/tess-ffi-200s-unbinned`](https://huggingface.co/datasets/nyu-planet-finders/tess-ffi-200s-unbinned) (4.16M light curves, 1.7 TB) |
| 2 | `tess_200s_labels.py` | Labels planets and false positives from the ExoFOP TOI catalog and the NASA Exoplanet Archive. | `labels_200s/labels_*.parquet`, `ephemerides.parquet`, `catalog_tics.parquet` |
| 3 | `tess_200s_eb_labels.py` | Labels eclipsing binaries from the TESS-EBs catalog (Prsa et al. 2022) and merges all classes. | `labels_200s/labels_clean_all_classes.parquet` |
| 4 | `tess_200s_build_train.py` | Samples non-transit negatives, preprocesses every light curve, splits by star, uploads. | [`nyu-planet-finders/tess-ffi-200s-train`](https://huggingface.co/datasets/nyu-planet-finders/tess-ffi-200s-train) |

```
python tess_200s_reduce.py               # with tess_200s_upload.py running in a second terminal
python tess_200s_labels.py 70 --max-tics 300   # optional quick test
python tess_200s_labels.py
python tess_200s_eb_labels.py
python tess_200s_build_train.py --test --sectors 74   # small end-to-end test, nothing uploaded
python tess_200s_build_train.py --no-gaia --upload
```

## How a light curve gets a label

The catalogs describe stars, but the dataset has one row per star per sector, and a planet does not
transit in every sector (a 40-day orbit can miss a 27-day sector entirely, or a transit can fall
in a data gap). So every (TIC, sector) light curve is checked on its own:

1. Project the catalog ephemeris (period and one reference transit time, in BTJD = BJD - 2457000)
   into the sector's time range.
2. Keep a predicted transit only if its timing uncertainty, sqrt(sigma_epoch^2 + (n * sigma_period)^2)
   after n orbits, is under 25% of the transit duration, and at least half of its in-transit
   cadences are good data.
3. Measure the dip at those times against the nearby out-of-transit flux. Label the light curve
   only if the dip has SNR >= 5 and its depth is 0.5-2x the catalog depth (0.33-3x for EBs,
   whose catalog depths are rougher).

Everything that fails is recorded with the reason (`no_transit_in_sector`,
`in_gap_or_poorly_timed`, `no_dip`). A light curve labeled both planet and EB is dropped; a TOI
false positive that is also a catalog EB becomes an EB.

## Known limitations

- **Gaia DR3 eclipsing-binary screening of the negatives was skipped** (`--no-gaia`) because the
  Gaia archive was down for maintenance. Roughly 1% of non-transit negatives may be unknown EBs.
- **The EB class is smaller than the paper's** (about 6,500 light curves from 1,834 stars, against
  about 17,000). Adding the TESS Ten Thousand catalog (Kostov et al. 2025) would roughly double it.
- **About 3,000 EB light curves were rejected as poorly timed or in gaps.** Many are probably EBs
  whose ephemerides from 2018-2020 have drifted and could be recovered by fitting eclipse times.
- **`tess_200s_reduce.py` drops files that fail to read without recording which ones.** For
  Sectors 56-68 the row counts match MAST exactly; Sectors 70 and 71 are 117 and 838 rows short of
  the usual count.
