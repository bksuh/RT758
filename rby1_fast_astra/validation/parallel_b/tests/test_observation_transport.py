from pathlib import Path
import multiprocessing as mp
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from observation_transport import SharedRGBWriter, SharedRGBReader


def _receiver(pipe, descriptor):
    channel = SharedRGBReader(pipe, descriptor)
    first = None
    try:
        while True:
            obs = channel.recv()
            if obs is None:
                return
            if first is None:
                first = obs['rgb']['left']
            ok = bool(np.all(first == 0) and np.all(obs['rgb']['left'] == obs['q']['frame']))
            channel.send((ok, obs['time'], obs['rgb']['left'].shape))
    finally:
        channel.close()


class TransportTests(unittest.TestCase):
    def test_process_snapshots_keep_rgb_and_encoder_together(self):
        context = mp.get_context('spawn')
        parent, child = context.Pipe()
        writer = SharedRGBWriter({'left': np.zeros((48,64,3), np.uint8)})
        process = context.Process(target=_receiver, args=(child, writer.descriptor))
        process.start(); child.close()
        try:
            for i in range(12):
                # Also exercise the ordinary-pipe fallback on camera resize.
                shape = (24,32,3) if i == 11 else (48,64,3)
                obs = {'rgb': {'left': np.full(shape, i, np.uint8)}, 'q': {'frame': i}, 'time': i/30}
                parent.send(writer.pack(obs))
                self.assertTrue(parent.poll(10), 'Receiver did not acknowledge snapshot')
                self.assertEqual(parent.recv(), (True, i/30, shape))
                self.assertIsNotNone(obs['rgb'])  # Producer observations remain untouched.
            parent.send(None)
            process.join(timeout=10)
            self.assertEqual(process.exitcode, 0)
        finally:
            if process.is_alive(): process.terminate(); process.join()
            parent.close(); writer.close()


if __name__ == '__main__':
    unittest.main()
