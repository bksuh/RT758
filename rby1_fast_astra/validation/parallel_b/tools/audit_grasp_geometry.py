"""Measure actual pad/face overlap of planned CAD resting-pose grasps."""
from pathlib import Path
import sys, json
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'sim'))
from rig import HOME
from fast_assembly.config import WORK_TORSO, HEAD_WORK, READY_ARM, TABLE_Z
from fast_assembly.perception import peg_lean_rests, load_mesh, resting_pose
from fast_assembly.assembly import plan_peg_insert_pick
from fast_assembly.grasp_library import contact_quality
q = {**HOME, **WORK_TORSO, **HEAD_WORK, **READY_ARM['left'], **READY_ARM['right']}
for shape in ('round','square','d_flat','keyed','dual'):
    _, verts = load_mesh(shape + '_peg')
    rests = {'down': resting_pose('peg','down',.46,-.30,0)[1], **peg_lean_rests(shape)}
    for rest, R in rests.items():
        T=np.eye(4); T[:3,:3]=R; T[:3,3]=[.46,-.30,TABLE_Z-float((verts@R.T)[:,2].min())]
        p=plan_peg_insert_pick(T,{},q,{},for_inbin=True)
        print(json.dumps({'shape':shape,'rest':rest,'quality':contact_quality(p['T_tcp_part']) if p else None}),flush=True)
