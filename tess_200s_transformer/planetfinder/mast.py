"""Read original TESS-SPOC light-curve files from the public MAST bucket on AWS S3.

The training set was built from these files. The raw Hugging Face dataset stores the centroid
columns (MOM_CENTR1/2) as float32, while the original files store them as float64; the extra
rounding changes the preprocessed centroid series slightly (up to ~0.01 on the [-1, 1] scale). Flux
and background are stored as float32 in both and match exactly. So the search screens all light
curves from the fast Hugging Face copy, then re-scores the promising ones from these original files
so the final scores use exactly the training-time input.
"""
from __future__ import annotations

import io

import numpy as np

BUCKET = "stpubdata"
PREFIX = "mast/hlsp/tess-spoc"
FITS_COLUMNS = {"time": "TIME", "flux": "PDCSAP_FLUX", "background": "SAP_BKG",
                "col": "MOM_CENTR1", "row": "MOM_CENTR2"}

_client = None


def s3_client():
    global _client
    if _client is None:
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config
        _client = boto3.client("s3", region_name="us-east-1",
                               config=Config(signature_version=UNSIGNED, max_pool_connections=64,
                                             retries={"max_attempts": 10, "mode": "adaptive"}))
    return _client


def lc_key(tic: int, sector: int) -> str:
    t = f"{int(tic):016d}"
    return (f"{PREFIX}/s{int(sector):04d}/target/{t[0:4]}/{t[4:8]}/{t[8:12]}/{t[12:16]}/"
            f"hlsp_tess-spoc_tess_phot_{t}-s{int(sector):04d}_tess_v1_lc.fits")


def fetch_arrays(tic: int, sector: int) -> dict:
    """The arrays `planetfinder.preprocess.preprocess` expects, read from the original file."""
    from astropy.io import fits
    body = s3_client().get_object(Bucket=BUCKET, Key=lc_key(tic, sector))["Body"].read()
    with fits.open(io.BytesIO(body), memmap=False) as hdul:
        data = hdul["LIGHTCURVE"].data
        arrays = {name: np.asarray(data[col], dtype=np.float64) for name, col in FITS_COLUMNS.items()}
        arrays["quality"] = np.asarray(data["QUALITY"])
    return arrays
