"""Swap provisioning with isolated files and fake kernel/package commands."""
import importlib.util
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    'setup_swap', Path(__file__).resolve().parents[1] / 'scripts/setup_swap.py')
swap = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(swap)


class SetupSwapTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.directory = self.root / 'swap'
        self.fstab = self.root / 'fstab'
        self.fstab.write_text('/swapfile none swap sw 0 0\n')
        self.devices = [{'name': '/swapfile', 'size': 2 * swap.GIB - 4096}]
        self.commands = []
        self.fail = None
        self.kind = 'swap'
        self.fs = 'ext4'
        self.addCleanup(patch.stopall)
        patch.object(swap, 'command', side_effect=self.command).start()
        self.disk = patch.object(swap.shutil, 'disk_usage',
                                 return_value=SimpleNamespace(free=100 * swap.GIB)).start()

    def command(self, *args, **kwargs):
        self.commands.append(args)
        if args[0] == self.fail:
            raise subprocess.CalledProcessError(1, args)
        output = ''
        if args[0] == 'findmnt':
            output = self.fs
        elif args[:2] == ('swapon', '--show=NAME,SIZE'):
            output = ''.join(f"{d['name']} {d['size']}\n" for d in self.devices)
        elif args[0] == 'dd':
            count = int(next(a.split('=')[1] for a in args if a.startswith('count=')))
            # Sparse only in this mock; production dd writes all blocks.
            kwargs['stdout'].truncate(count * swap.MIB)
        elif args[0] == 'swapon':
            self.devices.append({'name': args[1], 'size': Path(args[1]).stat().st_size - 4096})
        elif args[0] == 'blkid':
            output = self.kind
        return SimpleNamespace(stdout=output)

    def run_setup(self, target=8):
        swap.ensure_swap(target, self.directory, self.fstab)

    def test_parses_jetson_swapon_raw_names_and_empty_inventory(self):
        with patch.object(swap, 'command', return_value=SimpleNamespace(
                stdout='/path/with\\x20space 2147479552\n')):
            self.assertEqual(swap.active_swap(),
                             [{'name': '/path/with space', 'size': 2147479552}])
        with patch.object(swap, 'command', return_value=SimpleNamespace(stdout='')):
            self.assertEqual(swap.active_swap(), [])

    def test_no_existing_swap_allocates_the_entire_target(self):
        self.devices = []
        self.run_setup()
        self.assertEqual((self.directory / 'swapfile-1').stat().st_size, 8 * swap.GIB)

    def test_adds_only_shortfall_and_rerun_preserves_existing_swap(self):
        self.run_setup()
        path = self.directory / 'swapfile-1'
        self.assertEqual(path.stat().st_size, 6 * swap.GIB)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        before = self.fstab.read_text()
        self.run_setup()
        self.assertEqual(self.fstab.read_text(), before)
        self.assertEqual(sum(c[0] == 'dd' for c in self.commands), 1)
        self.assertFalse(any(c[0] == 'swapoff' for c in self.commands))
        self.assertTrue(before.startswith('/swapfile none swap sw 0 0\n'))

    def test_sufficient_existing_capacity_does_not_allocate(self):
        self.devices[0]['size'] = 12 * swap.GIB - 4096
        self.run_setup()
        self.assertFalse(any(c[0] in ('dd', 'mkswap') for c in self.commands))
        self.assertEqual(self.fstab.read_text(), '/swapfile none swap sw 0 0\n')

    def test_increasing_target_adds_a_file_without_resizing_active_swap(self):
        self.run_setup()
        self.run_setup(12)
        self.assertEqual((self.directory / 'swapfile-1').stat().st_size, 6 * swap.GIB)
        self.assertEqual((self.directory / 'swapfile-2').stat().st_size, 4 * swap.GIB)

    def test_activation_failure_is_recoverable_without_reformatting(self):
        self.fail = 'swapon'
        # Fail only the activation command, not the initial --show query.
        original = self.command
        def fail_activation(*args, **kwargs):
            if args[0] == 'swapon' and args[1] != '--show=NAME,SIZE':
                raise subprocess.CalledProcessError(1, args)
            self.fail = None
            return original(*args, **kwargs)
        with patch.object(swap, 'command', side_effect=fail_activation):
            with self.assertRaises(subprocess.CalledProcessError):
                self.run_setup()
        self.assertNotIn('squeakview', self.fstab.read_text())
        self.assertTrue((self.directory / 'swapfile-1').exists())
        self.run_setup()
        self.assertEqual(sum(c[0] == 'mkswap' for c in self.commands), 1)
        self.assertIn(str(self.directory / 'swapfile-1'), self.fstab.read_text())

    def test_failed_allocation_removes_only_new_file(self):
        self.fail = 'dd'
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_setup()
        self.assertFalse((self.directory / 'swapfile-1').exists())
        self.assertEqual(self.devices[0]['name'], '/swapfile')

    def test_insufficient_space_and_unsupported_filesystem_do_not_allocate(self):
        self.disk.return_value.free = swap.GIB
        with self.assertRaisesRegex(RuntimeError, 'Insufficient disk space'):
            self.run_setup()
        self.fs = 'btrfs'
        with self.assertRaisesRegex(RuntimeError, 'requires ext4 or XFS'):
            self.run_setup()
        self.assertFalse(any(c[0] == 'dd' for c in self.commands))

    def test_symlink_and_unformatted_existing_file_are_preserved(self):
        self.directory.mkdir(mode=0o700)
        path = self.directory / 'swapfile-1'
        path.symlink_to(self.fstab)
        with self.assertRaisesRegex(RuntimeError, 'Unsafe existing'):
            self.run_setup()
        path.unlink()
        path.touch(mode=0o600)
        self.kind = 'ext4'
        with self.assertRaisesRegex(RuntimeError, 'not formatted swap'):
            self.run_setup()
        self.assertTrue(path.exists())
        self.assertFalse(any(c[0] == 'mkswap' for c in self.commands))

    def test_conflicting_fstab_entry_is_not_overwritten(self):
        path = self.directory / 'swapfile-1'
        self.fstab.write_text(f'{path} none swap noauto 0 0\n')
        before = self.fstab.read_text()
        with self.assertRaisesRegex(RuntimeError, 'Conflicting fstab'):
            swap.persist(path, self.fstab)
        self.assertEqual(self.fstab.read_text(), before)
