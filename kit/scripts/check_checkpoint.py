"""Invented tensor checks: python -m scripts.check_checkpoint (stdlib only)."""
import json
from pathlib import Path
import struct
import tempfile

from scripts.audit_checkpoint import audit, require_eligible


def rejected(action):
    try:
        action()
    except ValueError:
        return
    raise AssertionError('invalid checkpoint was accepted')


def main():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)

        def write(name, tensor, shape):
            size = 2
            for dimension in shape:
                size *= dimension
            header = json.dumps({tensor: {'dtype': 'BF16', 'shape': shape, 'data_offsets': [0, size]}}).encode()
            (root / name).write_bytes(struct.pack('<Q', len(header)) + header + bytes(size))

        write('first.safetensors', 'layer.experts.weight', [2, 3, 4])
        write('second.safetensors', 'vision.weight', [2, 5])
        report = audit(root)
        assert report['total_parameters'] == 34 and report['tensor_count'] == 2
        assert len(report['files']) == 2 and all(len(row['sha256']) == 64 for row in report['files'])
        require_eligible(14_000_000_000)
        rejected(lambda: require_eligible(14_000_000_001))
        rejected(lambda: require_eligible(0))
        write('duplicate.safetensors', 'layer.experts.weight', [2, 3, 4])
        rejected(lambda: audit(root))
        (root / 'duplicate.safetensors').unlink()
        (root / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'missing': 'third.safetensors'}}))
        rejected(lambda: audit(root))
        (root / 'model.safetensors.index.json').unlink()
        path = root / 'second.safetensors'
        path.write_bytes(path.read_bytes()[:-1])
        rejected(lambda: audit(root))
    print('checkpoint checks OK: all experts/heads, literal cap, duplicates, missing shards, truncation')


if __name__ == '__main__':
    main()
