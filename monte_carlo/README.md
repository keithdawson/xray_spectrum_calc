# Geant4 reference for the filter model

An independent Monte Carlo check of `apply_filter_and_fluorescence.py`. The
simulation follows every photon through the foils with Geant4's own cross
sections, fluorescence yields and scattering models. It shares only the source
spectrum, foil densities and atomic masses with the app.

- `filter_mc.cc`: the simulation. Photons leaving the stack are tallied by
  history, 1 degree angle and 0.2 keV energy. Photons emitted by electrons
  slowing down in the foil are off by default (`electrons 1` enables them).
- `run_reference.py`: runs every case and writes `geant4_reference.csv`.
- `geant4_reference.csv`: results read by `test_monte_carlo_reference.py`.
- `scatter_study.py`: where filter scatter lands on a flat panel, by filter,
  filter position and part size. Writes `scatter_study.csv`.
- `part_mc.cc` and `part_study.py`: scatter from a scanned circuit board, with
  filters at the tube or the detector. Writes `part_study.csv`.

Rebuilding is only needed to add cases. The app and the tests do not need Geant4.

```
conda create -n g4 -c conda-forge geant4 cxx-compiler cmake make
conda activate g4
cmake -S monte_carlo -B monte_carlo/build -DCMAKE_BUILD_TYPE=Release
cmake --build monte_carlo/build
python monte_carlo/run_reference.py     # python with requirements.txt installed
```

The results and their limits are in `PHYSICS_REVIEW.md`, "Comparison with
Geant4". Agreement with a simulation is not a measurement of a real scanner.
