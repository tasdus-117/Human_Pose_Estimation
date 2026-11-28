import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('checkpoint_download', ROOT / 'scripts/download_checkpoints.py')
downloader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(downloader)


class CheckpointDownloadTests(unittest.TestCase):
    def asset(self, data):
        return dict(name='fixture', path='checkpoints/model/best.pth', url='https://example.com/fixture',
                    size=len(data), sha256=hashlib.sha256(data).hexdigest())

    def test_success_restores_exact_path_and_skips_verified_file(self):
        data = b'verified checkpoint bytes'
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(downloader, 'urlopen', return_value=io.BytesIO(data)) as network:
                path = downloader.download(self.asset(data), Path(folder))
                self.assertEqual(path.read_bytes(), data)
                self.assertEqual(path.relative_to(Path(folder).resolve()).as_posix(), 'checkpoints/model/best.pth')
                downloader.download(self.asset(data), Path(folder))
                self.assertEqual(network.call_count, 1)

    def test_corrupt_download_preserves_existing_destination(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'checkpoints/model/best.pth'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'old checkpoint')
            with mock.patch.object(downloader, 'urlopen', return_value=io.BytesIO(b'corrupt')):
                with self.assertRaises(ValueError):
                    downloader.download(self.asset(b'expected'), Path(folder))
            self.assertEqual(path.read_bytes(), b'old checkpoint')

    def test_rejects_destination_outside_repository_before_network(self):
        asset = self.asset(b'data')
        asset['path'] = '../outside.pth'
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(downloader, 'urlopen') as network:
            with self.assertRaises(ValueError):
                downloader.download(asset, Path(folder))
            network.assert_not_called()


if __name__ == '__main__':
    unittest.main()
