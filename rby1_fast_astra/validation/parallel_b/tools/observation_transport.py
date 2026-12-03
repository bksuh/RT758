"""Synchronous observation IPC with shared RGB and immutable receiver snapshots.

Only the image transport changes. The simulator still captures all cameras,
waits for one policy command and advances exactly one control tick. Receiver
copies finish before the command reply, so the producer cannot overwrite a
frame still being copied. Background policy threads retain private RGB arrays.
"""
from multiprocessing import shared_memory
import numpy as np


class SharedRGBWriter:
    def __init__(self, rgb):
        offset = 0
        self.spec = {}
        for name, image in rgb.items():
            a = np.asarray(image)
            self.spec[name] = {'offset': offset, 'shape': a.shape, 'dtype': a.dtype.str}
            offset += a.nbytes
        self.shm = shared_memory.SharedMemory(create=True, size=offset)
        self.descriptor = {'name': self.shm.name, 'images': self.spec}
        self.views = {name: np.ndarray(s['shape'], dtype=s['dtype'], buffer=self.shm.buf, offset=s['offset'])
                      for name, s in self.spec.items()}

    def pack(self, obs):
        rgb = obs['rgb']
        if set(rgb) != set(self.views) or any(np.shape(rgb[n]) != self.views[n].shape or
                                             np.asarray(rgb[n]).dtype != self.views[n].dtype for n in rgb):
            return obs  # Preserve observations if a camera format changes.
        for name, view in self.views.items():
            np.copyto(view, rgb[name])
        return {**obs, 'rgb': None, '_astra_shared_rgb': True}

    def close(self):
        self.views.clear()
        self.shm.close()
        self.shm.unlink()


class SharedRGBReader:
    def __init__(self, pipe, descriptor):
        self.pipe = pipe
        self.shm = shared_memory.SharedMemory(name=descriptor['name'])
        self.views = {name: np.ndarray(s['shape'], dtype=s['dtype'], buffer=self.shm.buf, offset=s['offset'])
                      for name, s in descriptor['images'].items()}

    def recv(self):
        obs = self.pipe.recv()
        if obs is not None and obs.get('_astra_shared_rgb', False):
            obs.pop('_astra_shared_rgb')
            obs['rgb'] = {name: view.copy() for name, view in self.views.items()}
        return obs

    def send(self, value):
        return self.pipe.send(value)

    def close(self):
        self.views.clear()
        self.shm.close()
        self.pipe.close()
