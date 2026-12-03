#!/usr/bin/env python3
"""Isolated six-camera IPC benchmark; same RGB bytes and snapshot semantics."""
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time
import numpy as np
from observation_transport import SharedRGBReader, SharedRGBWriter


def receiver(pipe, descriptor):
    channel = SharedRGBReader(pipe, descriptor) if descriptor else pipe
    channel.send('ready')
    while True:
        obs = channel.recv()
        if obs is None: break
        channel.send({'joint': obs['q']['joint']})
    channel.close()


def main():
    context = mp.get_context('spawn'); results=[]
    rgb={name: np.random.default_rng(i).integers(0,256,(480,640,3),dtype=np.uint8)
         for i,name in enumerate(('head','head_r','left','left_r','right','right_r'))}
    for shared in (False,True,False,True):
        writer=SharedRGBWriter(rgb) if shared else None
        parent,child=context.Pipe()
        proc=context.Process(target=receiver,args=(child,writer.descriptor if writer else None))
        proc.start(); child.close(); assert parent.recv()=='ready'
        obs={'rgb':rgb,'q':{'joint':.5},'K':{k:np.eye(3) for k in rgb},'time':0.}
        timings=[]
        for i in range(120):
            t=time.perf_counter();parent.send(writer.pack(obs) if writer else obs);parent.recv()
            timings.append(time.perf_counter()-t)
        parent.send(None);proc.join();parent.close()
        if writer: writer.close()
        row={'shared_rgb':shared,'median_ms':float(np.median(timings[10:])*1000),'p95_ms':float(np.percentile(timings[10:],95)*1000)}
        results.append(row);print(json.dumps(row),flush=True)
    Path(sys.argv[1]).write_text(json.dumps(results,indent=2)+'\n')


if __name__ == '__main__':
    main()
