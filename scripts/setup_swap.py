#!/usr/bin/env python3
"""Add persistent shared swap without resizing or disabling existing swap."""
import argparse
import fcntl
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess

MIB = 1024 ** 2
GIB = 1024 ** 3
DIRECTORY = Path('/var/lib/squeakview/swap')
FSTAB = Path('/etc/fstab')


def command(*args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def active_swap():
    # Jetson's util-linux swapon has no JSON mode. Raw names escape unsafe bytes.
    result = command('swapon', '--show=NAME,SIZE', '--bytes', '--noheadings',
                     '--raw', capture_output=True, text=True)
    devices = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        name, size = line.rsplit(None, 1)
        name = re.sub(r'\\x([0-9a-fA-F]{2})', lambda m: chr(int(m[1], 16)), name)
        devices.append({'name': name, 'size': int(size)})
    return devices


def persist(path, fstab):
    with fstab.open('r+') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        contents = handle.read()
        for line in contents.splitlines():
            fields = line.split('#', 1)[0].split()
            if fields and fields[0] == str(path):
                if len(fields) < 4 or fields[2] != 'swap' or 'noauto' in fields[3].split(','):
                    raise RuntimeError(f'Conflicting fstab entry for {path}; left unchanged')
                return
        handle.seek(0, os.SEEK_END)
        handle.write(('' if not contents or contents.endswith('\n') else '\n')
                     + f'{path} none swap sw,nofail 0 0\n')
        handle.flush()
        os.fsync(handle.fileno())


def ensure_swap(target_gib, directory=DIRECTORY, fstab=FSTAB):
    directory.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
    parent = directory.parent.lstat()
    if (not stat.S_ISDIR(parent.st_mode) or parent.st_uid != os.geteuid()
            or parent.st_mode & 0o022):
        raise RuntimeError(f'Unsafe swap parent directory: {directory.parent}')
    # dd-backed swap files are supported here on the standard Jetson filesystems.
    filesystem = command('findmnt', '-n', '-o', 'FSTYPE', '-T', str(directory.parent),
                         capture_output=True, text=True).stdout.strip()
    if filesystem not in ('ext4', 'xfs'):
        raise RuntimeError(f'Swap setup requires ext4 or XFS; found {filesystem!r}')
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise RuntimeError(f'{directory} must be a root-owned private directory')

    devices = active_swap()
    active_names = {device['name'] for device in devices}
    # Recover an interrupted setup, or reactivate our persisted files after boot.
    for path in sorted(directory.iterdir()):
        if not re.fullmatch(r'swapfile-[0-9]+', path.name):
            continue
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                or info.st_mode & 0o077 or info.st_nlink != 1):
            raise RuntimeError(f'Unsafe existing swap file: {path}; left unchanged')
        if str(path) not in active_names:
            kind = command('blkid', '-p', '-s', 'TYPE', '-o', 'value', str(path),
                           capture_output=True, text=True).stdout.strip()
            if kind != 'swap':
                raise RuntimeError(f'{path} is not formatted swap; left unchanged')
            command('swapon', str(path))
        persist(path, fstab)

    devices = active_swap()
    # swapon excludes the small header. Round each area up to its nominal MiB.
    total = sum(math.ceil(int(device['size']) / MIB) * MIB for device in devices)
    missing_mib = max(0, math.ceil((target_gib * GIB - total) / MIB))
    if not missing_mib:
        print(f'[PASS] Existing swap meets the {target_gib} GiB target; left unchanged.')
        return
    if shutil.disk_usage(directory).free < missing_mib * MIB + 2 * GIB:
        raise RuntimeError('Insufficient disk space for additional swap plus 2 GiB free space')
    index = 1
    while (directory / f'swapfile-{index}').exists():
        index += 1
    path = directory / f'swapfile-{index}'
    print(f'[INFO] Allocating {missing_mib} MiB of additional shared swap: {path}', flush=True)
    # Exclusive creation and mode 0600; write real blocks rather than a sparse file.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    formatted = False
    try:
        with os.fdopen(fd, 'wb') as handle:
            command('dd', 'if=/dev/zero', 'bs=1M', f'count={missing_mib}',
                    'status=none', 'conv=fsync', stdout=handle)
        command('mkswap', str(path))
        formatted = True
        command('swapon', str(path))
    except BaseException:
        # A formatted file may already be active; preserve it for a safe rerun.
        if not formatted:
            path.unlink(missing_ok=True)
        raise
    persist(path, fstab)
    total = sum(math.ceil(int(device['size']) / MIB) * MIB for device in active_swap())
    if total < target_gib * GIB:
        raise RuntimeError('Swap activation did not reach the requested target')
    print(f'[PASS] At least {target_gib} GiB nominal shared swap is active and the addition is persistent.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target-gib', type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.target_gib <= 1024:
        parser.error('--target-gib must be between 1 and 1024')
    if os.geteuid() != 0:
        parser.error('run through setup_jetson.sh or as root')
    try:
        with open('/run/lock/squeakview-swap.lock', 'w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            ensure_swap(args.target_gib)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f'[FAIL] Swap setup: {error}\n')


if __name__ == '__main__':
    main()
