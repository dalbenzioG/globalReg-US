# Direct native-input interface (combined release 0.6.0)

The default single-case CLI accepts native MR/US images, two binary gland masks,
and optional Target masks, without a CSV. Descriptive argument aliases are
available; explicit `pair` and all prior argument names remain compatible.
Single Target paths use ID1. Multiple Targets use repeatable ID=PATH arguments.
The Python register_pair API and CSV batch/MONAI export remain available.

An isolated installed wheel passed all33 synthetic tests (5MuReg,28TCIA).
New integration checks cover native NIfTI inputs with paths containing spaces,
no CSV and no Targets, native NRRD inputs with optional matched Target masks,
and rejection of missing gland inputs. Existing batch, geometry, resume,
DICOM/STL conversion and export checks also passed. The public CLI wrapper was
exercised. Source checks confirmed fitting, configuration and image geometry
remain unchanged. No clinical accuracy experiment was rerun for this interface
change. Both workflows still register moving MR to fixed US.
