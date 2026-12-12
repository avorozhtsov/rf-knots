import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from v33_cutover_artifacts_v1 import ArtifactRefused, MetadataDirectory, OneShotJournal


def test_publish_verify_body_and_exact_bytes(tmp_path):
    with MetadataDirectory(tmp_path.resolve()) as directory:
        digest = directory.publish_once('proof.json', {'b': 2, 'a': 1})
        assert (tmp_path / 'proof.json').read_bytes() == b'{"a":1,"b":2}\n'
        assert directory.verify_json('proof.json', digest, lambda body: body['b']) == 2
        assert (tmp_path / 'proof.json').stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize('name', ['', '.', '..', '../proof', '/tmp/proof', 'a/b', 'a\\b', 'a\x00b'])
def test_no_path_escape(tmp_path, name):
    with MetadataDirectory(tmp_path.resolve()) as directory:
        with pytest.raises(ArtifactRefused):
            directory.publish_once(name, {})
    assert list(tmp_path.iterdir()) == []


def test_no_overwrite_or_existing_symlink(tmp_path):
    existing = tmp_path / 'proof.json'
    existing.write_bytes(b'KEEP')
    (tmp_path / 'link.json').symlink_to(existing)
    with MetadataDirectory(tmp_path.resolve()) as directory:
        for name in ['proof.json', 'link.json']:
            with pytest.raises(FileExistsError):
                directory.publish_once(name, {})
    assert existing.read_bytes() == b'KEEP'


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf')])
def test_invalid_json_never_creates_target(tmp_path, value):
    with MetadataDirectory(tmp_path.resolve()) as directory:
        with pytest.raises(ValueError):
            directory.publish_once('invalid.json', {'value': value})
    assert not (tmp_path / 'invalid.json').exists()


def test_directory_symlink_and_relative_refused(tmp_path):
    target = tmp_path / 'actual'
    target.mkdir()
    link = tmp_path / 'alias'
    link.symlink_to(target, target_is_directory=True)
    for path in [link, 'relative']:
        with pytest.raises(ArtifactRefused):
            MetadataDirectory(path)


def test_directory_replacement_refused(tmp_path):
    original = tmp_path / 'store'
    original.mkdir()
    with MetadataDirectory(original.resolve()) as directory:
        original.rename(tmp_path / 'moved')
        original.mkdir()
        with pytest.raises(ArtifactRefused):
            directory.publish_once('proof.json', {})
    assert not (original / 'proof.json').exists()
    assert not (tmp_path / 'moved' / 'proof.json').exists()


def test_closed_directory_refused(tmp_path):
    directory = MetadataDirectory(tmp_path.resolve())
    directory.close()
    directory.close()
    with pytest.raises(ArtifactRefused):
        directory.publish_once('proof.json', {})


def test_one_shot_exclusion_even_after_success(tmp_path):
    with MetadataDirectory(tmp_path.resolve()) as directory:
        journal = OneShotJournal(directory, 'test-only')
        first = journal.previous
        second = journal.event('barrier_revalidated', {'test': True})
        third = journal.event('FAILED_PRESERVE_REVIEW', {'stop_requested': False})
        for filename, digest, sequence, previous in [
            ('event-000001.json', second, 1, first),
            ('event-000002.json', third, 2, second),
        ]:
            body = directory.verify_json(filename, digest, lambda body: body)
            assert body['sequence'] == sequence
            assert body['previous_sha256'] == previous
        with pytest.raises(FileExistsError):
            OneShotJournal(directory, 'another-attempt')
    assert len(list(tmp_path.iterdir())) == 3


def test_competing_creators_exactly_one(tmp_path):
    def attempt(index):
        with MetadataDirectory(tmp_path.resolve()) as directory:
            try:
                OneShotJournal(directory, f'test-{index}')
                return True
            except FileExistsError:
                return False
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(attempt, range(16))) == 1
    assert len(list(tmp_path.iterdir())) == 1


def test_failed_write_preserves_partial_and_prevents_retry(tmp_path, monkeypatch):
    with MetadataDirectory(tmp_path.resolve()) as directory:
        journal = OneShotJournal(directory, 'test')
        original_fsync = os.fsync
        def fail(_):
            raise OSError('injected storage failure')
        monkeypatch.setattr(os, 'fsync', fail)
        with pytest.raises(OSError):
            journal.event('failure', {})
        monkeypatch.setattr(os, 'fsync', original_fsync)
        assert (tmp_path / 'event-000001.json').exists()
        with pytest.raises(ArtifactRefused):
            journal.event('retry', {})
        with pytest.raises(FileExistsError):
            OneShotJournal(directory, 'retry')


@pytest.mark.parametrize('data', [b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":Infinity}',
                                  b'{"a":1e999}'])
def test_duplicate_or_nonfinite_read_refused(tmp_path, data):
    (tmp_path / 'bad.json').write_bytes(data)
    with MetadataDirectory(tmp_path.resolve()) as directory:
        with pytest.raises(ArtifactRefused):
            directory.verify_json('bad.json', hashlib.sha256(data).hexdigest(), lambda x: x)


def test_sha_mismatch_and_semantic_rejection(tmp_path):
    with MetadataDirectory(tmp_path.resolve()) as directory:
        digest = directory.publish_once('proof.json', {'status': 'NOT_RELEASE'})
        with pytest.raises(ArtifactRefused):
            directory.verify_json('proof.json', '0' * 64, lambda x: x)
        def reject(body):
            assert body['status'] == 'NOT_RELEASE'
            raise ArtifactRefused('technical components absent')
        with pytest.raises(ArtifactRefused):
            directory.verify_json('proof.json', digest, reject)
        with pytest.raises(ArtifactRefused):
            directory.verify_json('proof.json', digest, None)


def test_symlink_hardlink_fifo_reads_refused(tmp_path):
    with MetadataDirectory(tmp_path.resolve()) as directory:
        digest = directory.publish_once('proof.json', {})
        (tmp_path / 'alias.json').symlink_to(tmp_path / 'proof.json')
        with pytest.raises(OSError):
            directory.verify_json('alias.json', digest, lambda x: x)
        os.link(tmp_path / 'proof.json', tmp_path / 'hardlink.json')
        with pytest.raises(ArtifactRefused):
            directory.verify_json('proof.json', digest, lambda x: x)
        os.mkfifo(tmp_path / 'fifo')
        with pytest.raises(ArtifactRefused):
            directory.verify_json('fifo', digest, lambda x: x)


def test_bounded_read_and_write(tmp_path, monkeypatch):
    monkeypatch.setattr('v33_cutover_artifacts_v1.MAX_BYTES', 16)
    (tmp_path / 'large.json').write_text(json.dumps({'large': 'x' * 100}))
    with MetadataDirectory(tmp_path.resolve()) as directory:
        with pytest.raises(ArtifactRefused):
            directory.publish_once('too-large.json', {'large': 'x' * 100})
        with pytest.raises(ArtifactRefused):
            directory.verify_json('large.json', '0' * 64, lambda x: x)
    assert not (tmp_path / 'too-large.json').exists()
