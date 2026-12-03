# Combined release 0.5.0

Both workflows use MR moving to fixed US. MuReg numerical settings and fitting
implementation remain unchanged. TCIA uses the validation-selected0.1/0/0.1/
10000/150 profile with a128-cubed grid at0.8mm; its native geometry and rotation
review semantics are retained. The two workflows keep separate configurations,
preprocessing and TRE definitions. No clinical registration was rerun for integration.

TCIA source includes the Windows DICOM path comparison fix described in its
release notes. Source hashes are recorded in TCIA-INTEGRATION.json. Vendored
upstream primitives are unchanged. The wheel was built and installed into an isolated target on Windows/Python3.12.
All30 synthetic tests passed (5MuReg,25TCIA), including DICOM/STL conversion and
MONAI export. All five installed command entry points passed help checks. Installed
TCIA defaults match the selected JSON profile. MuReg fitting source and both sets
of vendored upstream hashes were checked unchanged. Documentation links and
English-only source checks passed. Hosted CI runs after publication.
