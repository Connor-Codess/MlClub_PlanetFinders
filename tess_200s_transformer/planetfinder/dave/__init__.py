"""The vetting tests of DAVE (Kostov et al. 2019, AJ 157, 124), ported to Python 3.

Salinas et al. (2025) vetted their BLS survivors with DAVE, which "checks for secondary eclipses,
centroid shifts during transit, and odd/even depth differences". DAVE itself
(https://github.com/exoplanetvetting/DAVE, commit aea19a3) is Python 2 code whose TESS pipeline only
reads SPOC 2-minute and eleanor light curves, so it cannot run on TESS-SPOC 200 s data as is. This
package keeps the parts that produce DAVE's TESS disposition and feeds them our data:

    modshift.cpp   Jeff Coughlin's model-shift test, unchanged. Primary, secondary, tertiary and
                   positive-event significances, odd/even significance, the false-alarm thresholds
                   and the red-noise factor. Compiled with g++ on first use.
    modshift.py    Runs the binary and applies DAVE's RoboVet decision rules (vetting/RoboVet.py).
    centroids.py   Per-transit difference-image centroids with DAVE's fast Gaussian PRF fit
                   (tessPipeline/pertransitcentroids.py, diffimg/fastpsffit.py) and the centroid
                   offset probability (misc/covar.py), failing at probability > 0.99 as in
                   tessPipeline.dispositionTask.
    sweet.py       The SWEET test for out-of-transit sinusoidal variability at P/2, P and 2P,
                   failing above 3.5 sigma as in dispositionTask. DAVE's least-squares module
                   (dave.misc.lsf) is missing from the public repository, so the sine fit is
                   rewritten here from the description in tessPipeline/sweet.py.

Not ported: DAVE's LPP metric, which needs Octave and a trained map file.

DAVE is distributed under the MIT license; see LICENSE in this folder.
"""
