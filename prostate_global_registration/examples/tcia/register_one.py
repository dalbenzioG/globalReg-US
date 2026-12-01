"""Register native images and binary gland masks directly; no CSV required."""
from tcia_prostate_rigid import register_pair, RegistrationConfig

if __name__ == '__main__':
    result = register_pair(
        'data/mr/image.nrrd', 'data/us/image.nrrd',
        'data/mr/prostate_label.nrrd', 'data/us/prostate_label.nrrd',
        'outputs/case-001',
        # Optional corresponding Target masks for export and TRE evaluation:
        # mr_targets={1: 'data/mr/target_1_label.nrrd'},
        # us_targets={1: 'data/us/target_1_label.nrrd'},
        config=RegistrationConfig(),
    )
    print(result.metrics)

