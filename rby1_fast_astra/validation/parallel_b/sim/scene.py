import json
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

from rig import ROOT, FRAMES, HOME, MARKS, TAG_SIDE, MOUNTS, forward
from layout import BIN_CENTER, BIN_SIZE, PARTS, PICKUP, TABLE, layout

ROBOT_PATH = "/World/RBY1"
CAMERAS = {key:f"{ROBOT_PATH}/{link}/sensor" for key,link in FRAMES.items()}
SCENE = ROOT/"assembly.usda"


def quat(matrix):
    x,y,z,w = Rotation.from_matrix(matrix).as_quat()
    return Gf.Quatf(float(w),Gf.Vec3f(float(x),float(y),float(z)))


def contact(prim, material):
    UsdPhysics.CollisionAPI.Apply(prim)
    settings = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    settings.CreateContactOffsetAttr(.00025)
    settings.CreateRestOffsetAttr(0.)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")


def cube(s,path,xyz,dimensions,color,material=None):
    g = UsdGeom.Cube.Define(s,path)
    g.CreateSizeAttr(1.)
    g.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    g.AddScaleOp().Set(Gf.Vec3f(*dimensions))
    g.CreateDisplayColorAttr([color])
    if material:
        contact(g.GetPrim(),material)
    return g


def mesh_from_stl(s,path,file):
    # Input STL vertices are in metres, from the same URDF used by external tools.
    data = file.read_bytes()
    count = int.from_bytes(data[80:84],"little")
    dtype = np.dtype([("normal","<f4",3),("points","<f4",(3,3)),("attr","<u2")])
    tris = np.frombuffer(data,offset=84,dtype=dtype,count=count)["points"]
    points,indices = np.unique(tris.reshape(-1,3),axis=0,return_inverse=True)
    g = UsdGeom.Mesh.Define(s,path)
    g.CreatePointsAttr(points.tolist())
    g.CreateFaceVertexCountsAttr([3]*count)
    g.CreateFaceVertexIndicesAttr(indices.reshape(-1).tolist())
    normals = np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0])
    normals /= np.linalg.norm(normals,axis=1)[:,None]
    g.CreateNormalsAttr(normals.tolist())
    g.SetNormalsInterpolation("uniform")
    g.CreateSubdivisionSchemeAttr("none")
    return g


def workpiece(s, name, material, pos, rotation):
    folder = ROOT/"blocks"/name
    link = ET.parse(folder/"part.urdf").find("link")
    path = "/World/Parts/"+name
    body = UsdGeom.Xform.Define(s,path)
    body.AddTranslateOp().Set(Gf.Vec3d(*pos))
    body.AddOrientOp().Set(quat(rotation))
    prim = body.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    rb.CreateEnableCCDAttr(True)
    rb.CreateSolverPositionIterationCountAttr(16)
    rb.CreateSolverVelocityIterationCountAttr(4)
    mass = UsdPhysics.MassAPI.Apply(prim)
    mass.CreateMassAttr(float(link.find("inertial/mass").get("value")))
    com = np.fromstring(link.find("inertial/origin").get("xyz"),sep=" ")
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*com.tolist()))
    term = link.find("inertial/inertia")
    I = np.array([[float(term.get("i"+"".join(sorted(a+b)))) for b in "xyz"] for a in "xyz"])
    moments, axes = np.linalg.eigh(I)
    if np.linalg.det(axes)<0: axes[:,2] *= -1
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments.tolist()))
    mass.CreatePrincipalAxesAttr(quat(axes))
    visible = mesh_from_stl(s,path+"/body",folder/link.find("visual/geometry/mesh").get("filename"))
    rgba = link.find("visual/material/color").get("rgba").split()
    visible.CreateDisplayColorAttr([Gf.Vec3f(*map(float,rgba[:3]))])
    for collision in link.findall("collision"):
        subpath = path+"/"+collision.get("name")
        box = collision.find("geometry/box")
        if box is not None:
            xyz = list(map(float,collision.find("origin").get("xyz").split()))
            size = list(map(float,box.get("size").split()))
            g = cube(s,subpath,xyz,size,(0,0,0),material)
            g.CreateVisibilityAttr("invisible")
            continue
        g = mesh_from_stl(s,subpath,folder/collision.find("geometry/mesh").get("filename"))
        contact(g.GetPrim(),material)
        UsdPhysics.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr("convexHull")
        hull = PhysxSchema.PhysxConvexHullCollisionAPI.Apply(g.GetPrim())
        hull.CreateMinThicknessAttr(.00005)
        hull.CreateHullVertexLimitAttr(128)
        g.CreateVisibilityAttr("invisible")


def build():
    s = Usd.Stage.CreateInMemory()
    s.SetDefaultPrim(UsdGeom.Xform.Define(s,"/World").GetPrim())
    UsdGeom.SetStageMetersPerUnit(s,1.0)
    UsdGeom.SetStageUpAxis(s,UsdGeom.Tokens.z)
    s.SetTimeCodesPerSecond(120)
    scene = UsdPhysics.Scene.Define(s,"/World/Physics")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1))
    scene.CreateGravityMagnitudeAttr(9.81)
    px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    px.CreateTimeStepsPerSecondAttr(120)
    px.CreateSolverTypeAttr("TGS")
    px.CreateEnableCCDAttr(True)
    material = UsdShade.Material.Define(s,"/World/Contact")
    mat = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    mat.CreateStaticFrictionAttr(.65)
    mat.CreateDynamicFrictionAttr(.48)
    mat.CreateRestitutionAttr(.02)
    cube(s,"/World/Floor",(0,0,-.05),(6,6,.1),(.19,.21,.23),material)
    cube(s,"/World/Table/top",(.57,0,TABLE-.022),(.61,.88,.044),(.36,.41,.43),material)
    for i,(x,y) in enumerate([(.30,-.39),(.30,.39),(.84,-.39),(.84,.39)]):
        cube(s,f"/World/Table/leg{i}",(x,y,.365),(.042,.042,.73),(.19,.23,.24),material)
    for role,(xmin,xmax,ymin,ymax) in PICKUP.items():
        cx,cy = (xmin+xmax)/2,(ymin+ymax)/2
        for tag,x,y,dx,dy in (("front",xmin,cy,.002,ymax-ymin),("back",xmax,cy,.002,ymax-ymin),
                              ("right",cx,ymin,xmax-xmin,.002),("left",cx,ymax,xmax-xmin,.002)):
            cube(s,f"/World/Zones/{role}/{tag}",(x,y,TABLE+.00012),(dx,dy,.0002),(.78,.80,.81))
    x,y = BIN_CENTER
    dx,dy = BIN_SIZE
    for tag,pos,size in [
        ("floor",(x,y,TABLE+.003),(dx,dy,.006)),
        ("near",(x-dx/2+.003,y,TABLE+.023),(.006,dy,.046)),
        ("far",(x+dx/2-.003,y,TABLE+.023),(.006,dy,.046)),
        ("left",(x,y+dy/2-.003,TABLE+.023),(dx-.012,.006,.046)),
        ("right",(x,y-dy/2+.003,TABLE+.023),(dx-.012,.006,.046))]:
        cube(s,"/World/Bin/"+tag,pos,size,(.12,.30,.24),material)
    tags = json.loads((ROOT/"markers.json").read_text())
    cell = TAG_SIDE/6
    for i,(cx,cy,z) in MARKS.items():
        path = f"/World/Jig/id{i}"
        cube(s,path+"/white",(cx,cy,z-.00015),(TAG_SIDE+.012,TAG_SIDE+.012,.0002),(.91,.91,.91))
        for row,bits in enumerate(tags[str(i)]):
            for col,white in enumerate(bits):
                if not white:
                    cube(s,f"{path}/b{row}{col}",(cx+(col-2.5)*cell,cy+(2.5-row)*cell,z-.00005),
                         (cell,cell,.0001),(.009,.009,.009))
    for name,(pos,rotation) in layout(np.random.default_rng(17)).items():
        workpiece(s,name,material,pos,rotation)
    robot = UsdGeom.Xform.Define(s,ROBOT_PATH).GetPrim()
    # Compose from an absolute path during the build; save a relative reference on disk.
    robot.GetReferences().AddReference((ROOT/"robot/rby1.usdc").as_posix())
    home_links = forward(HOME)
    for name,pose in home_links.items():
        p = s.GetPrimAtPath(ROBOT_PATH+"/"+name)
        p.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*pose[:3,3].tolist()))
        p.GetAttribute("xformOp:orient").Set(Gf.Quatd(quat(pose[:3,:3])))
        coll = s.GetPrimAtPath(str(p.GetPath())+"/collisions")
        if coll and coll.HasAPI(UsdPhysics.CollisionAPI): contact(coll,material)
    for p in s.GetPrimAtPath(ROBOT_PATH+"/joints").GetChildren():
        angular = p.IsA(UsdPhysics.RevoluteJoint)
        if not angular and not p.IsA(UsdPhysics.PrismaticJoint):continue
        typ = "angular" if angular else "linear"
        drive = UsdPhysics.DriveAPI.Get(p,typ)
        value = HOME.get(p.GetName(),0)
        v = np.degrees(value) if angular else value
        drive.CreateTargetPositionAttr(float(v))
        drive.CreateTypeAttr("force")
        is_torso = p.GetName().startswith("torso")
        # USD angular drive gains are per degree. Finger drive gains are per metre.
        drive.CreateStiffnessAttr(95 if is_torso else (28 if angular else 4500))
        drive.CreateDampingAttr(9 if is_torso else (2 if angular else 85))
        if not angular: drive.CreateMaxForceAttr(28)
        state = PhysxSchema.JointStateAPI.Apply(p,typ)
        state.CreatePositionAttr(float(v))
    for key,path in CAMERAS.items():
        cam = UsdGeom.Camera.Define(s,path)
        mat = MOUNTS[key]
        cam.AddTranslateOp().Set(Gf.Vec3d(*mat[:3,3].tolist()))
        cam.AddOrientOp().Set(quat(mat[:3,:3] @ np.diag([1,-1,-1])))
        cam.CreateHorizontalApertureAttr(20.96)
        cam.CreateVerticalApertureAttr(15.72)
        cam.CreateFocalLengthAttr(13 if key=="head" else 10)
        cam.CreateClippingRangeAttr((.015,10))
    dome = UsdLux.DomeLight.Define(s,"/World/Fill")
    dome.CreateIntensityAttr(650)
    keylight = UsdLux.DistantLight.Define(s,"/World/Light")
    keylight.CreateIntensityAttr(1800)
    keylight.AddRotateXYZOp().Set(Gf.Vec3f(22,-28,30))
    # The editor perspective is for the instructor. Only the three mounted sensors are rendered to the policy.
    s.GetRootLayer().customLayerData = {"cameraSettings":{"Perspective":{"position":Gf.Vec3d(1.45,-1.3,1.45),
                                             "target":Gf.Vec3d(.33,0,.87)},"boundCamera":"/OmniverseKit_Persp"}}
    robot.GetReferences().SetReferences([Sdf.Reference("./robot/rby1.usdc")])
    s.GetRootLayer().Export(SCENE.as_posix())
    return SCENE

