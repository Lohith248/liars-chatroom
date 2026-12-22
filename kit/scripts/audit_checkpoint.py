"""Audit local unquantized safetensors and hash packaged artifacts without loading weights.

python -m scripts.audit_checkpoint --base-dir PATH --repo REPO --revision SHA
    --license-file PATH --artifact PATH --verify-publisher --out manifest.json
Publisher verification downloads metadata only; omit it for an offline re-audit.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import urllib.request


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def audit(base_dir):
    paths = sorted(Path(base_dir).glob('*.safetensors'))
    if not paths:
        raise ValueError('no unquantized safetensors checkpoint files')
    tensors, files = {}, []
    sizes = {'F64': 8, 'F32': 4, 'F16': 2, 'BF16': 2, 'I64': 8, 'I32': 4,
             'I16': 2, 'I8': 1, 'U8': 1, 'BOOL': 1}
    for path in paths:
        with path.open('rb') as stream:
            length = struct.unpack('<Q', stream.read(8))[0]
            if not 2 <= length <= 100_000_000:
                raise ValueError('invalid safetensors header length')
            header = json.loads(stream.read(length))
        ranges = []
        for name, tensor in header.items():
            if name == '__metadata__':
                continue
            if name in tensors:
                raise ValueError('duplicate tensor: select one checkpoint format, not duplicate weights')
            shape = tensor['shape']
            if any(type(dimension) is not int or dimension < 0 for dimension in shape):
                raise ValueError('invalid tensor dimensions')
            count = math.prod(shape)
            if tensor['dtype'] not in sizes:
                raise ValueError('audit the original unquantized base, not packed quantization tensors')
            begin, end = tensor['data_offsets']
            if not 0 <= begin <= end or end - begin != count * sizes[tensor['dtype']]:
                raise ValueError('tensor byte size does not match shape/dtype')
            ranges.append((begin, end))
            tensors[name] = count
        offset = 0
        for begin, end in sorted(ranges):
            if begin != offset:
                raise ValueError('overlapping or missing tensor data')
            offset = end
        if path.stat().st_size != 8 + length + offset:
            raise ValueError('truncated or extra checkpoint bytes')
        files.append({'name': path.name, 'size_bytes': path.stat().st_size, 'sha256': sha256(path)})
    indices = list(Path(base_dir).glob('*.safetensors.index.json'))
    if len(indices) > 1:
        raise ValueError('select only one base checkpoint directory')
    if indices:
        index = json.loads(indices[0].read_text())
        if set(index['weight_map']) != set(tensors):
            raise ValueError('checkpoint shards do not match complete tensor index')
    return {'total_parameters': sum(tensors.values()), 'tensor_count': len(tensors), 'files': files,
            'counting': 'all stored tensor elements, including experts, vision, output and auxiliary heads'}


def require_eligible(count):
    if not 0 < count <= 14_000_000_000:
        raise ValueError('checkpoint exceeds literal total-parameter cap or is empty')


def audit_remote(repo, revision, license_name, origin='https://huggingface.co'):
    url = f'{origin}/api/models/{repo}/revision/{revision}?blobs=true'
    with urllib.request.urlopen(url, timeout=60) as response:
        metadata = json.load(response)
    if metadata.get('sha') != revision or metadata.get('cardData', {}).get('license') != license_name:
        raise ValueError('publisher revision/license differs from requested provenance')
    files, tensors = [], {}
    for row in metadata['siblings']:
        name = row['rfilename']
        if not name.endswith('.safetensors'):
            continue
        location = f'{origin}/{repo}/resolve/{revision}/{name}'

        def read_range(begin, end):
            request = urllib.request.Request(location + f'?header_audit={begin}-{end}',
                                             headers={'Range': f'bytes={begin}-{end}'})
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {begin}-{end}/'):
                    raise ValueError('publisher must honor byte ranges; refuse full weight download')
                content = response.read(end - begin + 2)
            if len(content) != end - begin + 1:
                raise ValueError('publisher returned a mismatched checkpoint range')
            return content

        length = struct.unpack('<Q', read_range(0, 7))[0]
        if not 2 <= length <= 100_000_000:
            raise ValueError('invalid remote safetensors header length')
        raw_header = read_range(8, 7 + length)
        header = json.loads(raw_header)
        end_offset = 0
        for tensor_name, tensor in header.items():
            if tensor_name == '__metadata__':
                continue
            if tensor_name in tensors or any(type(size) is not int or size < 0 for size in tensor['shape']):
                raise ValueError('duplicate tensor or invalid remote tensor shape')
            tensors[tensor_name] = math.prod(tensor['shape'])
            end_offset = max(end_offset, tensor['data_offsets'][1])
        if end_offset + 8 + length != row['lfs']['size']:
            raise ValueError('publisher shard size does not match complete tensor data offsets')
        files.append({'name': name, 'size_bytes': row['lfs']['size'],
                      'publisher_sha256': row['lfs']['sha256'],
                      'header_sha256': hashlib.sha256(raw_header).hexdigest()})
    if not files:
        raise ValueError('publisher revision has no base safetensors checkpoint')
    count = sum(tensors.values())
    require_eligible(count)
    return {'repo': repo, 'revision': revision, 'license': license_name,
            'total_parameters': count, 'tensor_count': len(tensors), 'files': files,
            'publisher_headers_verified': True, 'publisher_hashes_verified': False,
            'counting': 'all stored tensor elements at the pinned publisher revision; header byte-range audit',
            'limitation': 'Base payloads not downloaded/hashed locally; listed publisher SHA256 values are declared. '
                          'Packaged quantized artifact must be hashed locally and pinned separately.',
            'publisher_metadata_sha256': hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument('--base-dir')
    sources.add_argument('--remote-base', action='store_true')
    parser.add_argument('--repo', required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--license-file')
    parser.add_argument('--license', choices=['apache-2.0', 'mit'], required=True)
    parser.add_argument('--artifact', action='append', default=[])
    parser.add_argument('--verify-publisher', action='store_true')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    if not re.fullmatch('[0-9a-f]{40}', args.revision):
        parser.error('revision must be a full commit SHA')
    if args.remote_base:
        report = audit_remote(args.repo, args.revision, args.license)
        report['artifacts'] = [{'name': Path(path).name, 'sha256': sha256(path),
                                'size_bytes': Path(path).stat().st_size} for path in args.artifact]
        Path(args.out).write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print(json.dumps({'total_parameters': report['total_parameters'], 'tensor_count': report['tensor_count'],
                          'publisher_headers_verified': True, 'manifest': args.out}))
        return
    if not args.license_file:
        parser.error('--license-file is required for a local base audit')
    report = audit(args.base_dir)
    require_eligible(report['total_parameters'])
    report.update(repo=args.repo, revision=args.revision, license=args.license,
                  license_file_sha256=sha256(args.license_file), publisher_hashes_verified=False,
                  artifacts=[{'name': Path(path).name, 'sha256': sha256(path),
                              'size_bytes': Path(path).stat().st_size} for path in args.artifact])
    if args.verify_publisher:
        url = f'https://huggingface.co/api/models/{args.repo}/revision/{args.revision}?blobs=true'
        with urllib.request.urlopen(url, timeout=60) as response:
            metadata = json.load(response)
        expected = {row['lfs']['sha256'] for row in metadata['siblings']
                    if row['rfilename'].endswith('.safetensors') and 'lfs' in row}
        if not expected or expected != {row['sha256'] for row in report['files']}:
            raise ValueError('local weights do not match every publisher checkpoint shard at pinned revision')
        if metadata.get('sha') != args.revision or metadata.get('cardData', {}).get('license') != args.license:
            raise ValueError('publisher revision/license differs from requested provenance')
        report['publisher_hashes_verified'] = True
        report['publisher_metadata_sha256'] = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    Path(args.out).write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'total_parameters': report['total_parameters'], 'tensor_count': report['tensor_count'],
                      'publisher_hashes_verified': report['publisher_hashes_verified'], 'manifest': args.out}))


if __name__ == '__main__':
    main()
