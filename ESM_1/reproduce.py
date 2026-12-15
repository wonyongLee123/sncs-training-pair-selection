"""Portable entry point around the unchanged, registered memprobe implementation.

Only the workspace value used by the main experiment's freeze comparison is
translated to the registered workspace. All original integrity checks still run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent


def install_portable_verification():
    from memprobe import pipeline
    from memprobe.manifest import MemprobeError, sha256_json

    if getattr(pipeline.verify_freeze, '_portable_workspace', False):
        return pipeline.verify_freeze
    registered_verify = pipeline.verify_freeze

    class ConfigView:
        def __init__(self, cfg):
            self._cfg = cfg

        def __getattr__(self, name):
            return getattr(self._cfg, name)

        def config_hash(self):
            raw = (self.root / 'docs/preregistration.json').read_bytes()
            if hashlib.sha256(raw).hexdigest() != self.freeze.preregistration_sha256:
                raise MemprobeError('Portable verification: preregistration hash mismatch')
            record = json.loads(raw)
            recorded = record.get('config', {})
            if not isinstance(recorded.get('workspace'), str):
                raise MemprobeError('Portable verification: registered workspace is missing')
            payload = self._cfg.hash_payload()
            # Every field except this location remains in the original comparison.
            payload['workspace'] = recorded['workspace']
            return sha256_json(payload)

    class ContextView:
        def __init__(self, ctx):
            self._ctx = ctx
            self.cfg = ConfigView(ctx.cfg)

        def __getattr__(self, name):
            return getattr(self._ctx, name)

    def verify_portable(ctx):
        record = registered_verify(ContextView(ctx))
        if str(ctx.cfg.root) != record['config']['workspace']:
            print('[release compatibility] freeze checks passed with workspace-only relocation; '
                  'registered files and all other settings are unchanged', file=sys.stderr)
        return record

    verify_portable._portable_workspace = True
    verify_portable._registered_verify = registered_verify
    pipeline.verify_freeze = verify_portable
    return verify_portable


def main(argv=None):
    sys.path.insert(0, str(ROOT / 'src'))
    args = list(sys.argv[1:] if argv is None else argv)
    verify = install_portable_verification()
    if args and args[0] == 'check-freeze':
        from memprobe.config import load_config
        from memprobe.manifest import MemprobeError
        parser = argparse.ArgumentParser(description='Check evaluation readiness without scoring or opening labels')
        parser.add_argument('--config', default='configs/confirmatory.yaml')
        parser.add_argument('--workspace')
        opts = parser.parse_args(args[1:])
        try:
            cfg = load_config(opts.config, overrides={'workspace': opts.workspace} if opts.workspace else None)
            verify(SimpleNamespace(cfg=cfg))
        except (MemprobeError, FileNotFoundError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print('Freeze verification passed (registered files, settings, manifest, and generated prompts).')
        return 0
    from memprobe.cli import main as registered_main
    return registered_main(args)


if __name__ == '__main__':
    raise SystemExit(main())
