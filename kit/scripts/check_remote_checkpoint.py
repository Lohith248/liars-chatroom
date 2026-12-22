"""Invented HTTP range behavior check, with no publisher/weight/network dependency."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import struct
import threading

from scripts.audit_checkpoint import audit_remote


def main():
    header = json.dumps({'expert.weight': {'shape': [2, 3, 4], 'dtype': 'BF16', 'data_offsets': [0, 48]}}).encode()
    weights = struct.pack('<Q', len(header)) + header + bytes(48)
    reads = []
    ignore_range = False

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path.startswith('/api/models/'):
                value = {'sha': 'a' * 40, 'cardData': {'license': 'mit'},
                         'siblings': [{'rfilename': 'model.safetensors',
                                       'lfs': {'size': len(weights), 'sha256': 'b' * 64}}]}
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(value).encode())
                return
            assert '/resolve/' in self.path
            begin, end = map(int, self.headers['Range'].removeprefix('bytes=').split('-'))
            reads.append((begin, end))
            self.send_response(200 if ignore_range else 206)
            self.send_header('Content-Range', f'bytes {begin}-{end}/{len(weights)}')
            self.end_headers()
            self.wfile.write(weights[begin:end+1])

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        report = audit_remote('invented/base', 'a' * 40, 'mit', f'http://127.0.0.1:{server.server_port}')
        assert report['total_parameters'] == 24 and report['tensor_count'] == 1
        assert report['publisher_headers_verified'] and not report['publisher_hashes_verified']
        assert reads == [(0, 7), (8, 7+len(header))], 'audit must read only the header, not tensor payload'
        ignore_range = True
        try:
            audit_remote('invented/base', 'a' * 40, 'mit', f'http://127.0.0.1:{server.server_port}')
        except ValueError:
            pass
        else:
            raise AssertionError('server ignoring ranges was accepted')
    finally:
        server.shutdown()
        server.server_close()
    print('remote checkpoint checks OK: exact shapes, header-only requests, declared-vs-verified hashes, range rejection')


if __name__ == '__main__':
    main()
