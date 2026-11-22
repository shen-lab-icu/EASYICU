#!/usr/bin/env python3
"""Calibrate corpus replay at producing tips before writing a current-tip baseline."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from tools.replay_manuscript_gates import (
    ReplayError, _SCHEMA, _corpus_entries, _pipeline_runs, _private_directory, _public_count,
    _run_id, compare_replays, proof_directory,
)

_REPO = Path(__file__).resolve().parent.parent
_TIPS = ('7d3586f43', '7ed157274')


def _git(*args):
    result = subprocess.run(
        ['git', '-c', 'core.hooksPath=/dev/null', '-c', 'core.fsmonitor=false', '-c', 'protocol.allow=never', *args],
        cwd=_REPO, env=dict(os.environ, GIT_NO_LAZY_FETCH='1', GIT_LFS_SKIP_SMUDGE='1'),
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=False,
    )
    if result.returncode:
        raise ReplayError('replay_calibration_git_failed')
    return result.stdout.strip()


@contextmanager
def _worktree(directory, commit):
    try:
        _git('worktree', 'add', '--quiet', '--detach', str(directory), commit)
        yield directory
    finally:
        if directory.exists():
            _git('worktree', 'remove', '--force', str(directory))


def _child_environment(tree, scratch):
    # The checkout selects easyicu. The current project supplies the replay tools.
    paths = (str(tree / 'src'), str(_REPO), str(tree), os.environ.get('RUN_WW3_GUARD', ''))
    return dict(
        os.environ, PYTHONPATH=os.pathsep.join(filter(None, paths)), PYTHONDONTWRITEBYTECODE='1',
        TMPDIR=str(scratch),
    )


def _run_replay(tree, scratch, name, sources, proof_root, *, explain=False):
    selection = scratch / f'{name}-selection.json'
    output = scratch / f'{name}-result.json'
    selection.write_text(json.dumps([
        {'path': str(source), 'original_outcome': outcome} for source, outcome in sources.items()
    ]), encoding='utf-8')
    command = [sys.executable, str(_REPO / 'tools/replay_manuscript_gates.py'), '--corpus', str(selection),
               '--proof-root', str(proof_root), '--scratch', str(scratch), '--output', str(output)]
    if tree != _REPO:
        command.append('--audit-only')
    if explain:
        command.append('--explain')
    result = subprocess.run(
        command,
        cwd=tree, env=_child_environment(tree, scratch), stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
    )
    if result.returncode:
        raise ReplayError('replay_calibration_child_failed')
    payload = json.loads(output.read_bytes())
    if payload.get('schema_version') != _SCHEMA:
        raise ReplayError('replay_invalid_comparison_schema')
    expected = {_run_id(source.resolve()) for source in sources}
    observed = [item['run_id'] for item in payload['runs']]
    if len(observed) != len(expected) or set(observed) != expected:
        raise ReplayError('replay_calibration_corpus_mismatch')
    return payload


def _resolved_corpus(corpus, pilot_root):
    selected = {}
    for path, attribution in _corpus_entries(corpus, pilot_root).items():
        for source in _pipeline_runs(path.expanduser().absolute()):
            source = source.resolve()
            if source in selected and selected[source] != attribution:
                raise ReplayError('replay_calibration_conflicting_attribution')
            selected[source] = attribution
    return selected


def _outside_archive(path, sources):
    if any(path.resolve().is_relative_to(source) for source in sources):
        raise ReplayError('replay_output_inside_archive')


def _write_report(path, payload):
    directory = _private_directory(path.parent)
    with tempfile.TemporaryDirectory(prefix='replay-report-', dir=directory) as private:
        staged = Path(private) / 'report.json'
        staged.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        staged.chmod(0o600)
        os.replace(staged, path)


def prepare_corpus(corpus, pilot_root, proof_root):
    from tools.build_replay_cohort_proofs import build_proofs

    sources = _resolved_corpus(corpus, pilot_root)
    _outside_archive(proof_root, sources)
    for source in sources:
        build_proofs(source, proof_directory(proof_root, source))


def calibrate(corpus, pilot_root, proof_root, scratch, output, *, compare=None, diagnostics=None, explain=False):
    sources = _resolved_corpus(corpus, pilot_root)
    for path in (proof_root, scratch, output, diagnostics):
        if path is not None:
            _outside_archive(path, sources)
    if diagnostics is not None and diagnostics.resolve() == output.resolve():
        raise ReplayError('replay_calibration_diagnostics_overlap')
    tips = {tip: _git('rev-parse', '--verify', f'{tip}^{{commit}}') for tip in _TIPS}
    passed = {source: tip for source, (outcome, tip) in sources.items() if outcome == 'passed'}
    if not passed or any(not isinstance(tip, str) or not any(tip in (short, full) for short, full in tips.items())
                         for tip in passed.values()):
        raise ReplayError('replay_calibration_unknown_producing_tip')

    own_tip = {}
    with tempfile.TemporaryDirectory(prefix='replay-calibration-', dir=_private_directory(scratch)) as private:
        session = Path(private)
        for tip, commit in tips.items():
            group = {source: 'passed' for source, producing in passed.items() if producing in (tip, commit)}
            if not group:
                continue
            with _worktree(session / tip, commit) as tree:
                result = _run_replay(tree, session, tip, group, proof_root, explain=explain)
            own_tip.update({row['run_id']: {
                'tip': commit, 'outcome': row['outcome'], 'blocking_reasons': row['blocking_reasons'],
                **({'explanation': row['explanation']} if 'explanation' in row else {}),
            } for row in result['runs']})

        if any(item['outcome'] != 'passed' for item in own_tip.values()):
            if diagnostics is not None:
                _write_report(diagnostics, {'schema_version': _SCHEMA, 'calibration_passed': False, 'runs': own_tip})
            raise ReplayError('replay_same_tip_calibration_failed')
        current = _run_replay(
            _REPO, session, 'current', {source: key[0] for source, key in sources.items()}, proof_root, explain=explain,
        )
        current['calibration_passed'] = True
        current['tested_base_tip'] = _git('rev-parse', 'HEAD')
        for row in current['runs']:
            row['replay_at_current_tip'] = row['outcome']
            row['replay_at_own_tip'] = own_tip.get(row['run_id'])
        if compare is not None:
            base = json.loads(compare.read_bytes())
            if base.get('schema_version') != _SCHEMA:
                raise ReplayError('replay_invalid_comparison_schema')
            current['comparison_to_base'] = compare_replays(base, current)
        _write_report(output, current)
    return current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--pilot-root', type=Path, default=Path.home() / 'easyicu_dev9/users')
    parser.add_argument('--proof-root', type=Path, required=True)
    parser.add_argument('--prepare-proofs', action='store_true', help='Server only. Open protected files for byte hashes and footer metadata.')
    parser.add_argument('--scratch', type=Path, default=os.environ.get('TMPDIR'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--compare', type=Path)
    parser.add_argument('--diagnostics', type=Path, help='Path-hashed same-tip failures if calibration stops.')
    parser.add_argument('--explain', action='store_true', help='Include typed binding diagnostics in private JSON.')
    args = parser.parse_args()
    if not args.prepare_proofs and (args.output is None or args.scratch is None):
        parser.error('calibration requires --output and a private --scratch or TMPDIR')
    if args.explain and (args.prepare_proofs or args.diagnostics is None):
        parser.error('--explain requires calibration with --diagnostics')
    try:
        if args.prepare_proofs:
            prepare_corpus(args.corpus, args.pilot_root.resolve(), args.proof_root)
        else:
            result = calibrate(
                args.corpus, args.pilot_root.resolve(), args.proof_root.resolve(), args.scratch, args.output,
                compare=args.compare, diagnostics=args.diagnostics, explain=args.explain,
            )
            print(' '.join(f'{outcome}={_public_count(count)}' for outcome, count in result['totals'].items()))
    except ReplayError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        print('replay_calibration_invocation_failed', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
