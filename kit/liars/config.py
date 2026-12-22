"""Explicit eligible local-model configuration; no implicit model fallback."""
import hashlib
import json
import os
import re
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]


class RejectRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        raise ValueError('local inference HTTP redirects are forbidden')


def configure(path):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    records = json.loads((ROOT / 'runs/model_eligibility_research.json').read_text(encoding='utf-8'))
    publisher = next((row for row in records if row['model'] == config['publisher_model']
                      and row['revision'] == config['publisher_revision']), None)
    if publisher is None or not 0 < publisher['safetensors']['total'] <= 14_000_000_000:
        raise ValueError('model lacks a pinned eligible total-parameter audit')
    if config.get('method', 'direct') != 'direct':
        raise ValueError('eligible baseline permits direct inference only')
    if config['api'] not in ('ollama', 'llamacpp') or not re.fullmatch('[0-9a-f]{64}', config.get('model_digest', '')):
        raise ValueError('eligible runtime requires a pinned local model digest')
    urls = config['urls']
    if not urls or any(urlparse(url).hostname not in ('127.0.0.1', 'localhost', '::1')
                       or urlparse(url).scheme != 'http' or urlparse(url).path not in ('', '/', '/v1')
                       or urlparse(url).username or urlparse(url).password for url in urls):
        raise ValueError('only local offline HTTP model endpoints are permitted')
    for key in ('k', 'think_cap', 'parallel', 'min_chains', 'max_chains'):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if config['min_chains'] > config['max_chains'] or config.get('k_extra', 0) < 0:
        raise ValueError('invalid chain budget')
    if type(config['thinking']) is not bool:
        raise ValueError('thinking must be boolean')
    if config.get('l0', 1) not in (1, 2):
        raise ValueError('l0 must be 1 or 2')
    temperature = config.get('temperature', 0.6)
    if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
        raise ValueError('temperature must be a number in [0, 2]')
    if config.get('pass', 'chain') not in ('chain', 'letter'):
        raise ValueError('pass must be chain or letter')
    stops = config.get('early_stop', [])
    if type(stops) is not list or any(type(x) is not str or not x or '|' in x or '\n' in x for x in stops):
        raise ValueError('early_stop must be a list of plain header strings')
    extra = config.get('server_args', [])  # speed-only llama-server flags (speculative decoding); nothing else
    allowed = ('--spec-type', '--draft-max', '--draft-min', '--draft-p-min', '--spec-ngram-size-n', '--spec-ngram-size-m')
    if type(extra) is not list or any(type(x) is not str for x in extra) or any(
            x.startswith('-') and x not in allowed for x in extra):
        raise ValueError('server_args may only hold speculative-decoding flags')
    for key in ('floor_below', 'floor_cap'):
        if type(config.get(key, 0)) is not int or config.get(key, 0) < 0:
            raise ValueError(f'{key} must be a non-negative integer')
    if config['api'] == 'llamacpp':
        if not re.fullmatch('[0-9a-f]{40}', config.get('runtime_commit', '')):
            raise ValueError('llama.cpp runtime must be pinned to a full commit SHA')
        manifest = json.loads((ROOT / config['base_manifest']).read_text())
        if (manifest.get('repo') != config['publisher_model']
                or manifest.get('revision') != config['publisher_revision']
                or manifest.get('total_parameters') != publisher['safetensors']['total']
                or not (manifest.get('publisher_hashes_verified') is True
                        or manifest.get('publisher_headers_verified') is True)
                or manifest.get('license') not in ('apache-2.0', 'mit')):
            raise ValueError('llama.cpp requires a publisher-verified exact base tensor manifest')
    values = {'MODEL': config['served_model'], 'URLS': ','.join(urls), 'API': config['api'],
              'THINKING': str(int(config['thinking'])), 'K': str(config['k']),
              'K_EXTRA': str(config.get('k_extra', 0)), 'THINK_CAP': str(config['think_cap']),
              'MIN_CHAINS': str(config['min_chains']), 'MAX_CHAINS': str(config['max_chains']),
              'N_PARAM': '0', 'METHOD': 'direct', 'PROMPT': 'v1', 'EFFORT': '', 'SEED': '0',
              'PASS': config.get('pass', 'chain'), 'L0': str(config.get('l0', 1)),
              'TEMPERATURE': str(config.get('temperature', 0.6)), 'STOP': '|'.join(stops)}
    for key, value in values.items():
        os.environ['LIARS_' + key] = value
    os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
    return config


def fingerprint(input_digest, config):
    identity = {'input_sha256': input_digest,
                'config': config, 'code': {}}
    for path in [ROOT / 'predict.py', *sorted((ROOT / 'liars').glob('*.py'))]:
        identity['code'][path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return digest, identity


def verify_model(config):
    if config['api'] == 'llamacpp':
        from scripts.audit_checkpoint import sha256
        if sha256(ROOT / config['model_file']) != config['model_digest']:
            raise ValueError('packaged GGUF checksum mismatch')
    for url in config['urls']:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), RejectRedirects())
        if config['api'] == 'llamacpp':
            with opener.open(url.rstrip('/') + '/models', timeout=15) as response:
                models = json.load(response)['data']
            model = next((model for model in models if model['id'] == config['served_model']), None)
            count = (model or {}).get('meta', {}).get('n_params')
            if type(count) is not int or not 0 < count <= 14_000_000_000:
                raise ValueError('llama.cpp model alias/total parameter count is missing or ineligible')
            origin = url.removesuffix('/v1').rstrip('/')
            with opener.open(origin + '/props', timeout=15) as response:
                properties = json.load(response)
            if Path(properties.get('model_path', '')).resolve() != (ROOT / config['model_file']).resolve():
                raise ValueError('llama.cpp loaded a different file than the checksum-pinned GGUF')
            if config['runtime_commit'][:9] not in properties.get('build_info', ''):
                raise ValueError('llama.cpp build differs from pinned runtime commit')
            continue
        with opener.open(url.rstrip('/') + '/api/tags', timeout=15) as response:
            models = json.load(response)['models']
        if not any(model['name'] == config['served_model'] and model['digest'] == config['model_digest']
                   for model in models):
            raise ValueError('local server does not have the configured pinned model; no fallback')
        request = urllib.request.Request(url.rstrip('/') + '/api/show',
                                        json.dumps({'model': config['served_model']}).encode(),
                                        {'Content-Type': 'application/json'})
        with opener.open(request, timeout=15) as response:
            count = json.load(response).get('model_info', {}).get('general.parameter_count')
        if type(count) is not int or not 0 < count <= 14_000_000_000:
            raise ValueError('served checkpoint is missing an eligible total parameter count')
