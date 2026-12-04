#!/usr/bin/env python3
"""Load a real SHA-verified frozen checkpoint and write a runtime receipt."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--expected-sha256', required=True)
    p.add_argument('--flare-src', type=Path, default=None)
    p.add_argument('--device', default='cpu')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)

    from flare_ext.runtime import load_frozen_model
    model, receipt = load_frozen_model(args.flare_src, args.checkpoint,
        device=args.device, expected_checkpoint_sha256=args.expected_sha256)
    del model
    import os
    checkpoint_path = Path(args.checkpoint).resolve()
    models_root = Path(os.environ['FLARE_MODELS_DIR']).expanduser().resolve() if os.environ.get('FLARE_MODELS_DIR') else None
    try:
        checkpoint_ref = '$FLARE_MODELS_DIR/' + checkpoint_path.relative_to(models_root).as_posix()
    except (ValueError, TypeError):
        checkpoint_ref = '<external>/' + checkpoint_path.name
    receipt['checkpoint'] = {'reference': checkpoint_ref}
    output = {
        'schema': 'flare-ext-runtime-smoke/v1', 'ok': True,
        'command': ['<python>', 'tools/smoke_runtime.py', '--checkpoint', checkpoint_ref,
                    '--expected-sha256', args.expected_sha256, '--device', args.device],
        'python': sys.version, 'platform': platform.platform(),
        'model_receipt': receipt,
        'code_sha256': {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                        for base in (ROOT / 'flare_ext', ROOT / 'flare_runtime')
                        for path in sorted(base.rglob('*.py')) if '__pycache__' not in path.parts},
        'resource_envelope': 'single-process implementation smoke; record as measured, not compliant with the sustained >=32-core CPU envelope',
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'ok': True, 'checkpoint_sha256': receipt['checkpoint_file_sha256'],
                      'model': receipt['model_name'], 'output': str(args.out)}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
