# Exoplanet Transit Detection

CSCI 310 | Fisk University | Group D | Fall 2026

A Python transit-vetting prototype using Savitzky–Golay detrending, phase folding, feature engineering, and a Random Forest. Development and testing were AI-assisted. This is not a blind planet discovery system.

## Run locally

```bash
git clone https://github.com/Prakshesh-Chalise/Machine_Learning.git
cd Machine_Learning/exoplanet-transit
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python pipeline.py --mode demo
```

The deterministic offline experiment generates 400 synthetic light curves, splits 320/80, and exports plots, predictions, metrics and a fitted model under `results/demo/`. The reference assisted Linux run achieved 82.5% accuracy (66/80), planet precision 79.5%, recall 87.5%, F1 83.3%, and five passing unit tests. These are simulation results, not Kepler performance.

## Real Kepler mode (network required; not verified)

```bash
python -m pip install -r requirements-kepler.txt
python pipeline.py --mode kepler --per-class 20
```

The NASA cumulative KOI catalog supplies labels and known ephemerides. Lightkurve downloads up to four long-cadence products per distinct star. Failed downloads are logged. The live path could not be tested in the offline development environment. Real results are saved separately under `results/kepler/`.

## Method

1. Clean, sort and normalize flux.
2. Detrend contiguous segments with Savitzky–Golay filtering.
3. Fold phase around the known transit epoch.
4. Extract depth, duration fraction, SNR, secondary eclipse ratio and shape ratio.
5. Train a 200-tree Random Forest with an 80/20 stratified split and compare against a majority baseline.
6. Export metrics, confusion matrix, feature importance, predictions and fitted model.

## Limitations

Synthetic data simplify astrophysical signals; real generalization is unknown. Known ephemerides are required. Fixed detrending windows may distort transits. Secondary eclipses need not appear at phase 0.5. The model does not independently confirm planets. Only load trusted joblib files.

## References

- NASA Exoplanet Archive: https://doi.org/10.26133/NEA4
- Lightkurve: https://lightkurve.github.io/lightkurve/
- SciPy: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html
- scikit-learn: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
