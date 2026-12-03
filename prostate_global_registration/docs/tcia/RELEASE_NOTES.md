# Version 0.3.0

Defaults now use PCA gain0.1, smoothing0, mesh reduction0.1, 10000 ICP samples,
150 maximum iterations and a 128-cubed output grid at0.8mm. Selection uses the
480-configuration validation results documented in EXPERIMENTS.md. No new
held-out test result is claimed. Registration remains MR moving to fixed US.

MR DICOM file-list validation now resolves paths before comparison, so Windows
path-separator differences do not reject identical files. This is a portability
fix, not a registration algorithm change. Vendored PCA/ICP primitives are unchanged.
