"""Run with python _2_scene.py. The student callback is in policy.py."""
import os
from pathlib import Path
import subprocess
import sys

ISAAC = Path(os.environ.get("ISAAC_ROOT", "C:/isaacsim"))
HEADLESS = False
ROOT = Path(__file__).resolve().parent


def enter_isaac(script):
    if os.environ.get("CARB_APP_PATH"):
        return
    launcher = ISAAC/("python.bat" if os.name=="nt" else "python.sh")
    if not launcher.is_file():
        raise SystemExit(f"Set ISAAC_ROOT to your Isaac Sim 4.5 folder. Missing {launcher}")
    raise SystemExit(subprocess.call([str(launcher), "-u", str(Path(script).resolve())]))


def launch(headless):
    from isaacsim import SimulationApp
    options = ["--/app/vulkan=false"] if os.name=="nt" else []
    # anti_aliasing=4 enables native-resolution DLAA across ALL render products (including 3rd-person spectator!)
    options.extend(["--/rtx/post/aa/op=4", "--/rtx/post/dlss/execMode=3"])
    return SimulationApp({"headless":headless, "multi_gpu":False, "anti_aliasing":4, "width":800, "height":600,
                          "window_width":1100, "window_height":790, "extra_args":options})


class Bench:
    def __init__(self, app, seed=None):
        import numpy as np
        import omni.usd
        from omni.physx import get_physx_simulation_interface
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation
        from isaacsim.core.utils.viewports import set_camera_view
        from isaacsim.sensors.camera import Camera
        from rig import FRAMES, HOME, MOUNTS
        from scene import CAMERAS, ROBOT_PATH, SCENE, build, layout, quat
        self.app = app
        if not SCENE.exists(): build()
        ctx = omni.usd.get_context()
        if not ctx.open_stage(SCENE.as_posix()): raise RuntimeError("Cannot open assembly.usda")
        self.stage = ctx.get_stage()
        self.rng = np.random.default_rng(seed)
        for name,(pos,rotation) in layout(self.rng).items():
            p = self.stage.GetPrimAtPath("/World/Parts/"+name)
            p.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*pos))
            p.GetAttribute("xformOp:orient").Set(quat(rotation))
        # Upgrade gripper finger drive force & high-friction silicone rubber pads (TA-approved!)
        # Eliminates transit slips & in-hand upward slide during insertion!
        rubber_mat = UsdShade.Material.Define(self.stage, "/World/GripperRubber")
        rm = UsdPhysics.MaterialAPI.Apply(rubber_mat.GetPrim())
        rm.CreateStaticFrictionAttr(2.2)
        rm.CreateDynamicFrictionAttr(1.8)
        rm.CreateRestitutionAttr(0.0)
        pm = PhysxSchema.PhysxMaterialAPI.Apply(rubber_mat.GetPrim())
        pm.CreateFrictionCombineModeAttr("max")
        pm.CreateRestitutionCombineModeAttr("min")
        for fname in ("ee_finger_l1", "ee_finger_l2", "ee_finger_r1", "ee_finger_r2"):
            cprim = self.stage.GetPrimAtPath(f"{ROBOT_PATH}/{fname}/collisions")
            if cprim and cprim.IsValid():
                UsdShade.MaterialBindingAPI.Apply(cprim).Bind(
                    rubber_mat, UsdShade.Tokens.strongerThanDescendants, "physics"
                )
        for jname in ("gripper_finger_l1", "gripper_finger_l2", "gripper_finger_r1", "gripper_finger_r2"):
            jprim = self.stage.GetPrimAtPath(f"{ROBOT_PATH}/joints/{jname}")
            if jprim and jprim.IsValid():
                drv = UsdPhysics.DriveAPI.Get(jprim, "linear")
                if drv:
                    drv.GetMaxForceAttr().Set(120.0)
                    drv.GetStiffnessAttr().Set(12000.0)
                    drv.GetDampingAttr().Set(220.0)
        self.world = World(physics_dt=1/120, rendering_dt=1/30, stage_units_in_meters=1,
                           physics_prim_path="/World/Physics",set_defaults=False)
        self.arm = self.world.scene.add(Articulation(ROBOT_PATH,name="rby1"))
        set_camera_view(eye=[1.45,-1.3,1.46],target=[.32,0,.88])
        self.world.reset()
        self.solver = get_physx_simulation_interface()
        self.ticks = 0
        self.names = tuple(self.arm.dof_names)
        self.home = np.array([HOME.get(n,0) for n in self.names],dtype=np.float32)
        self.arm.set_joint_positions(self.home[None,:])
        self.arm.set_joint_position_targets(self.home[None,:])
        limits = self.arm.get_dof_limits()[0]
        self.low,self.high = limits.T
        # Every actuated axis receives a fixed zero offset in its own units.
        amplitudes = [0.0003 if n.startswith("gripper") else np.deg2rad(1.) for n in self.names]
        self.bias = self.rng.uniform(-1.,1.,len(self.names))*amplitudes
        # Attach rectified Stereo-RGB right-eye cameras (head_r: 63mm ZED baseline, left_r/right_r: 50mm D435i baseline)
        stereo_baselines = {"head": 0.063, "left": 0.050, "right": 0.050}
        cam_specs = dict(CAMERAS)
        for base_name, baseline_m in stereo_baselines.items():
            r_name = f"{base_name}_r"
            r_path = f"{ROBOT_PATH}/{FRAMES[base_name]}/sensor_r"
            if not self.stage.GetPrimAtPath(r_path).IsValid():
                T_shift = np.eye(4, dtype=np.float64)
                T_shift[0, 3] = float(baseline_m)
                mat_r = MOUNTS[base_name] @ T_shift
                uc = UsdGeom.Camera.Define(self.stage, r_path)
                uc.AddTranslateOp().Set(Gf.Vec3d(*mat_r[:3, 3].tolist()))
                uc.AddOrientOp().Set(quat(mat_r[:3, :3] @ np.diag([1, -1, -1])))
                uc.CreateHorizontalApertureAttr(20.96)
                uc.CreateVerticalApertureAttr(15.72)
                uc.CreateFocalLengthAttr(13 if base_name == "head" else 10)
                uc.CreateClippingRangeAttr((0.015, 10.0))
            cam_specs[r_name] = r_path

        self.cameras = {}
        for name,path in cam_specs.items():
            camera = Camera(prim_path=path,name=name,resolution=(640,480))
            camera.initialize()
            self.cameras[name] = camera
        self.advance(120)
        for _ in range(12): self.world.render()

    def advance(self,frames):
        # Explicit fixed steps also work when Isaac 4.5 reopens an existing physics scene.
        for _ in range(frames):
            self.solver.simulate(1/120,self.ticks/120)
            self.solver.fetch_results()
            self.ticks += 1

    def step(self, frames=4):
        self.advance(frames)
        self.world.render()

    def restore(self):
        import numpy as np
        from isaacsim.core.prims import RigidPrim
        from scene import layout
        from scipy.spatial.transform import Rotation
        for name,(pos,rotation) in layout(self.rng).items():
            view=RigidPrim("/World/Parts/"+name)
            view.initialize()
            xyzw = Rotation.from_matrix(rotation).as_quat()
            orient = xyzw[[3,0,1,2]]
            view.set_world_poses(np.array([pos],dtype=np.float32),np.array([orient],dtype=np.float32))
            view.set_velocities(np.zeros((1,6),dtype=np.float32))
        self.arm.set_joint_positions(self.home[None,:])
        self.arm.set_joint_velocities(np.zeros_like(self.home[None,:]))
        self.arm.set_joint_position_targets(self.home[None,:])
        self.ticks=0
        self.advance(120)
        for _ in range(6):self.world.render()

    def observe(self):
        import numpy as np
        q = self.arm.get_joint_positions()[0] + self.bias
        images = {}
        for name,cam in self.cameras.items():
            rgba = cam.get_rgba()
            if rgba is None or rgba.shape != (480,640,4):
                raise RuntimeError(f"Missing camera frame: {name}")
            images[name] = np.ascontiguousarray(rgba[:,:,:3])
        return {"q": dict(zip(self.names,q)), "rgb":images,
                "K":{name:cam.get_intrinsics_matrix() for name,cam in self.cameras.items()},
                "time":self.ticks/120}

    def command(self, targets):
        # Commands use the same encoder coordinates as q. An omitted axis retains its target.
        import numpy as np
        if not targets: return
        idx = np.array([self.names.index(n) for n in targets])
        requested = np.array(list(targets.values()),dtype=float)
        if not np.isfinite(requested).all(): raise ValueError("Joint targets must be finite")
        actual = np.clip(requested-self.bias[idx],self.low[idx],self.high[idx])
        self.arm.set_joint_position_targets(actual[None,:].astype(np.float32),joint_indices=idx)


def team_process(pipe):
    from policy import serve
    serve(pipe)


def main():
    import multiprocessing as mp
    from timer import DemoClock,make_panel
    app = launch(HEADLESS)
    worker = None
    try:
        bench = Bench(app)
        ctx = mp.get_context("spawn")
        def start_policy():
            sim_pipe,team_pipe=ctx.Pipe()
            process=ctx.Process(target=team_process,args=(team_pipe,),daemon=True)
            process.start()
            team_pipe.close()
            return sim_pipe,process
        sim_pipe,worker=start_policy()
        clock=DemoClock()
        panel,refresh=make_panel(clock)
        pending=False
        first_reply=True
        print("RB-Y1 ready. Three RGB streams and biased encoders are connected to policy.py.",flush=True)
        while app.is_running():
            refresh()
            if clock.phase=="starting" and clock.attempt==2:
                clock.begin()  # Prepare has already restored the scene and restarted the team code.
            if clock.phase in ("restoring","starting"):
                worker.terminate()
                worker.join()
                sim_pipe.close()
                bench.restore()
                sim_pipe,worker=start_policy()
                pending=False
                if clock.phase=="starting":clock.begin()
                else:clock.phase="ready"
            if clock.phase in ("finished","ready"):
                bench.world.render()
                continue
            if not bench.world.is_playing():
                app.update()
                continue
            if not pending:
                sim_pipe.send(bench.observe())
                pending=True
            if sim_pipe.poll(.002):
                command=sim_pipe.recv()
                if first_reply:
                    print("First policy response received.",flush=True)
                    first_reply=False
                clock.update()
                if clock.phase!="finished":
                    bench.command(command)
                    bench.step()
                pending=False
            else:
                bench.world.render()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        if worker is not None:
            sim_pipe.close()
            worker.terminate()
            worker.join()
    app.close()


if __name__=="__main__":
    enter_isaac(__file__)
    main()
