#!/usr/bin/env python3
"""Build a deterministic frontend/ROI contract bound to local source SHAs."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(root=ROOT):
    root = Path(root).resolve()
    frontend = root / 'flare_ext/preprocess.py'
    helper = root / 'flare_ext/g01_roi.py'
    configured_model = os.environ.get('FLARE_LANDMARK_MODEL')
    model = Path(configured_model).expanduser() if configured_model else root / 'studio/web/vendor/mediapipe/face_landmarker.task'
    expected_model_sha = '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'
    model_available = model.is_file() and sha(model) == expected_model_sha
    if model.is_file() and not model_available:
        raise ValueError('landmark-model-sha256-mismatch')
    upstream = ['flare/utils.py', 'flare/hubert_dataset.py', 'flare/hubert_pretraining.py']
    return {
        'schema': 'flare-ext-frontend-contract/v1',
        'upstream_pin': '7c8f76c788a01f9270a3badfd2eeab45a979c44a',
        'frontend': {
            'input': 'uint8 [...,96,96]', 'resize': [96, 96],
            'scale': 'float64 / 255.0', 'center_crop': [88, 88],
            'crop_offset': 4, 'normalize': '(x - 0.421) / 0.165',
            'output': 'contiguous float32 [...,88,88]',
            'operation_order': ['divide_255_float64', 'crop_4_92', 'normalize_float64', 'cast_float32'],
        },
        'roi': {
            'implementation': 'flare_ext.preprocess.FullFaceROI and OfficialLipROI',
            'helper': 'flare_ext.g01_roi.py',
            'real_media_extraction_verified': False,
            'model_blocker': None if model_available else 'set FLARE_LANDMARK_MODEL to the expected SHA-256 asset',
        },
        'source_sha256': {
            **{rel: sha(root / rel) for rel in upstream},
            'flare_ext/preprocess.py': sha(frontend),
            'flare_ext/g01_roi.py': sha(helper),
            'docs/FRONTEND_CONTRACT.md': sha(root / 'docs/FRONTEND_CONTRACT.md'),
        },
        'roi_model': {
            'path': '$FLARE_LANDMARK_MODEL' if configured_model else 'studio/web/vendor/mediapipe/face_landmarker.task',
            'available': model_available,
            'sha256': sha(model) if model_available else None,
        },
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--out', type=Path, default=ROOT / 'docs/evidence/FX-03-contract.json')
    args = p.parse_args(argv)
    payload = build(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, indent=2, sort_keys=True) + '\n').encode()
    args.out.write_bytes(data)
    print(json.dumps({'contract_sha256': hashlib.sha256(data).hexdigest(),
                      'out': str(args.out), 'roi_model_available': payload['roi_model']['available']}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
