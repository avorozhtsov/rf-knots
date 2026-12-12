"""Concrete, one-shot metadata storage for the future V33 process adapter.

No CLI, signals, training, archive reader or default live paths. Callers must
provide an existing dedicated directory. This is NOT a cutover adapter/release.
Failed/partial transactions remain on disk and cannot be automatically resumed.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import stat


MAX_BYTES = 8 * 1024 * 1024


class ArtifactRefused(ValueError):
    pass


def _encoded(body):
    data = (json.dumps(body, sort_keys=True, separators=(',', ':'),
                       allow_nan=False) + '\n').encode('utf-8')
    if len(data) > MAX_BYTES:
        raise ArtifactRefused('metadata exceeds bounded size')
    return data


def _name(name):
    if (not isinstance(name, str) or not name or name in ('.', '..')
            or '/' in name or '\\' in name or '\x00' in name):
        raise ArtifactRefused('single explicit filename required')
    return name


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
            info.st_ctime_ns, info.st_nlink)


class MetadataDirectory:
    """Descriptor-relative access, refusing symlinks and directory replacement.

    Publication is exclusive, not replace/rename. A crash can leave a truncated
    target, which is deliberately preserved and blocks all retry. A successful
    return means bytes and directory entry were fsynced, NOT technical approval.
    """
    def __init__(self, path):
        path = Path(path)
        if not path.is_absolute() or path.resolve(strict=True) != path:
            raise ArtifactRefused('existing absolute symlink-free directory required')
        self.path = path
        self.fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        self.info = os.fstat(self.fd)
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()

    def close(self):
        if not self.closed:
            os.close(self.fd)
            self.closed = True

    def _check(self):
        if self.closed:
            raise ArtifactRefused('directory handle closed')
        current = self.path.lstat()
        if (not stat.S_ISDIR(current.st_mode)
                or (current.st_dev, current.st_ino)
                != (self.info.st_dev, self.info.st_ino)):
            raise ArtifactRefused('metadata directory identity changed')

    def publish_once(self, name, body):
        self._check()
        name = _name(name)
        data = _encoded(body)  # reject invalid JSON BEFORE exclusive creation
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o600, dir_fd=self.fd)
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.fsync(self.fd)
            self._check()
        except BaseException:
            # Never remove/rewrite a partially published transaction receipt.
            raise
        return hashlib.sha256(data).hexdigest()

    def verify_json(self, name, sha256, validate):
        """Verify exact file bytes AND caller-supplied semantic validation.

        SHA alone is not release evidence. The required validator must raise
        on any incomplete/incorrect body; its return value is returned verbatim.
        No booleans/status strings here can authorize stop or native startup.
        """
        self._check()
        if (not isinstance(sha256, str) or len(sha256) != 64
                or any(c not in '0123456789abcdef' for c in sha256)
                or not callable(validate)):
            raise ArtifactRefused('exact SHA and semantic validator required')
        fd = os.open(_name(name), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                     dir_fd=self.fd)
        with os.fdopen(fd, 'rb') as stream:
            before = os.fstat(stream.fileno())
            if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                    or before.st_size > MAX_BYTES):
                raise ArtifactRefused('bounded single-link regular metadata required')
            data = stream.read(MAX_BYTES + 1)
            after = os.fstat(stream.fileno())
        entry = os.stat(name, dir_fd=self.fd, follow_symlinks=False)
        self._check()
        if (len(data) > MAX_BYTES or _identity(before) != _identity(after)
                or _identity(after) != _identity(entry)
                or hashlib.sha256(data).hexdigest() != sha256):
            raise ArtifactRefused('changed metadata or SHA mismatch')

        def pairs(items):
            result = {}
            for key, value in items:
                if key in result:
                    raise ArtifactRefused('duplicate JSON field')
                result[key] = value
            return result

        def invalid(value):
            raise ArtifactRefused('non-finite JSON value: ' + value)

        def finite_float(value):
            result = float(value)
            if not math.isfinite(result):
                invalid(value)
            return result

        body = json.loads(data, object_pairs_hook=pairs, parse_constant=invalid,
                          parse_float=finite_float)
        return validate(body)


class OneShotJournal:
    """Permanent exclusive STARTED plus hash-chained exclusive event files.

    STARTED is both concurrency exclusion and no-retry evidence. It is NEVER
    deleted, even on success/exception. This is not an advisory lock that a later
    process may reclaim. A failure needs human review and a new version, not a
    new invocation against the same directory. Instantiate only in a dedicated
    transaction directory, never the shared training artifacts directory.
    """
    def __init__(self, directory, transaction_id):
        self.directory = directory
        if not isinstance(transaction_id, str) or not transaction_id.strip():
            raise ArtifactRefused('explicit transaction id required')
        self.transaction_id = transaction_id
        self.sequence = 0
        self.poisoned = False
        self.previous = directory.publish_once('STARTED.json', {
            'schema': 'v33-cutover-journal-v1', 'transaction_id': transaction_id,
            'automatic_retry_authorized': False,
        })

    def event(self, event, details):
        if self.poisoned or not isinstance(event, str) or not event.strip():
            raise ArtifactRefused('invalid event or journal requires review')
        # Fail closed after ANY attempted event write, including invalid JSON.
        self.poisoned = True
        sequence = self.sequence + 1
        digest = self.directory.publish_once(f'event-{sequence:06d}.json', {
            'schema': 'v33-cutover-journal-event-v1',
            'transaction_id': self.transaction_id, 'sequence': sequence,
            'previous_sha256': self.previous, 'event': event, 'details': details,
        })
        self.sequence = sequence
        self.previous = digest
        self.poisoned = False
        return digest
