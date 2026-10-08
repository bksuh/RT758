"""Render what the virtual camera sees and publish it like a RealSense colour stream.

The OMY meshes are placed from the TF tree (robot_state_publisher output) and
drawn offscreen with VTK from the ``teleop_camera`` pose.

  /camera/image_raw    sensor_msgs/Image       rgb8
  /camera/camera_info  sensor_msgs/CameraInfo  pinhole intrinsics from the field of view
"""
import math
import os
import xml.etree.ElementTree as ET

# Mesa software GL is slow-ish but works on every machine (some remote X servers hang
# on hardware GLX).  Export TELEOP_HW_GL=1 to render on the GPU instead.
if not os.environ.get('TELEOP_HW_GL'):
    os.environ['LIBGL_ALWAYS_SOFTWARE'] = '1'

from ament_index_python.packages import get_package_share_directory
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener
import vtk
from vtk.util import numpy_support

DEFAULT_COLOR = (0.82, 0.84, 0.88)


def rpy_matrix(roll, pitch, yaw):
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr]])


def transform_matrix(t):
    """4x4 matrix of a geometry_msgs Transform."""
    q = t.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    m = np.eye(4)
    m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    m[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
    return m


def parse_visuals(urdf_xml):
    """[(link, stl path, 4x4 visual pose with scale baked in, rgb)] from a URDF string."""
    root = ET.fromstring(urdf_xml)
    colors = {}
    for mat in root.findall('material'):
        rgba = mat.find('color')
        if rgba is not None:
            colors[mat.get('name')] = tuple(float(v) for v in rgba.get('rgba').split()[:3])
    visuals = []
    for link in root.findall('link'):
        for vis in link.findall('visual'):
            mesh = vis.find('geometry/mesh')
            if mesh is None or not mesh.get('filename', '').startswith('package://'):
                continue
            pkg, _, rel = mesh.get('filename')[len('package://'):].partition('/')
            path = os.path.join(get_package_share_directory(pkg), rel)
            if not path.lower().endswith('.stl'):
                continue
            pose = np.eye(4)
            origin = vis.find('origin')
            if origin is not None:
                xyz = [float(v) for v in origin.get('xyz', '0 0 0').split()]
                rpy = [float(v) for v in origin.get('rpy', '0 0 0').split()]
                pose[:3, :3], pose[:3, 3] = rpy_matrix(*rpy), xyz
            scale = [float(v) for v in mesh.get('scale', '1 1 1').split()]
            pose[:3, :3] = pose[:3, :3] @ np.diag(scale)
            mat = vis.find('material')
            color = DEFAULT_COLOR
            if mat is not None:
                inline = mat.find('color')
                color = (tuple(float(v) for v in inline.get('rgba').split()[:3])
                         if inline is not None else colors.get(mat.get('name'), DEFAULT_COLOR))
            visuals.append((link.get('name'), path, pose, color))
    return visuals


def vtk_matrix(m):
    out = vtk.vtkMatrix4x4()
    for r in range(4):
        for c in range(4):
            out.SetElement(r, c, float(m[r, c]))
    return out


class CameraRender(Node):

    def __init__(self):
        super().__init__('camera_render')
        defaults = {'slave_urdf': '', 'width': 640, 'height': 360, 'fov_vertical_deg': 42.0,
                    'rate': 15.0, 'prefixes': ['omy1', 'omy2'], 'camera_frame': 'teleop_camera',
                    'optical_frame': 'camera_color_optical_frame'}
        for key, value in defaults.items():
            self.declare_parameter(key, value)

        def p(key):
            return self.get_parameter(key).value

        if not p('slave_urdf'):
            raise ValueError('slave_urdf parameter is required')
        self.w, self.h = int(p('width')), int(p('height'))
        self.fov = float(p('fov_vertical_deg'))
        self.cam_frame, self.optical = p('camera_frame'), p('optical_frame')
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.pub_image = self.create_publisher(Image, '/camera/image_raw', 1)
        self.pub_info = self.create_publisher(CameraInfo, '/camera/camera_info', 1)

        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(0.62, 0.72, 0.85)
        self.renderer.SetBackground2(0.93, 0.95, 0.98)
        self.renderer.GradientBackgroundOn()
        self.window = vtk.vtkRenderWindow()
        self.window.SetOffScreenRendering(1)
        self.window.SetSize(self.w, self.h)
        self.window.AddRenderer(self.renderer)
        self._add_floor()
        self.actors = []            # (actor, frame name, visual pose)
        cache = {}
        for prefix in p('prefixes'):
            for link, path, pose, color in parse_visuals(p('slave_urdf')):
                if path not in cache:
                    reader = vtk.vtkSTLReader()
                    reader.SetFileName(path)
                    reader.Update()
                    cache[path] = self._simplify(reader.GetOutput())
                tf = vtk.vtkTransform()
                tf.SetMatrix(vtk_matrix(pose))
                baked = vtk.vtkTransformPolyDataFilter()
                baked.SetInputData(cache[path])
                baked.SetTransform(tf)
                baked.Update()
                normals = vtk.vtkPolyDataNormals()
                normals.SetInputData(baked.GetOutput())
                normals.Update()
                mapper = vtk.vtkPolyDataMapper()
                mapper.SetInputData(normals.GetOutput())
                actor = vtk.vtkActor()
                actor.SetMapper(mapper)
                actor.GetProperty().SetColor(*color)
                actor.GetProperty().SetSpecular(0.25)
                self.renderer.AddActor(actor)
                self.actors.append((actor, f'{prefix}/{link}'))
        self.get_logger().info(f'rendering {len(self.actors)} meshes at {self.w}x{self.h}')
        self.create_timer(1.0 / float(p('rate')), self._render)

    @staticmethod
    def _simplify(poly, target=3000):
        """CAD meshes have ~100k triangles per link; a preview needs a few thousand."""
        cells = poly.GetNumberOfCells()
        if cells <= target:
            return poly
        decimate = vtk.vtkQuadricDecimation()
        decimate.SetInputData(poly)
        decimate.SetTargetReduction(1.0 - target / cells)
        decimate.Update()
        return decimate.GetOutput()

    def _add_floor(self):
        plane = vtk.vtkPlaneSource()
        plane.SetOrigin(-3, -3, -0.002)
        plane.SetPoint1(3, -3, -0.002)
        plane.SetPoint2(-3, 3, -0.002)
        plane.SetResolution(30, 30)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(plane.GetOutputPort())
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetRepresentationToWireframe()
        actor.GetProperty().SetColor(0.55, 0.6, 0.68)
        actor.GetProperty().LightingOff()
        self.renderer.AddActor(actor)

    def _lookup(self, frame):
        try:
            return transform_matrix(
                self.tf_buffer.lookup_transform('world', frame, Time(),
                                                Duration(seconds=0.0)).transform)
        except Exception as error:      # TF not up yet, or a frame that has no pose
            self.get_logger().warning(f'no TF world->{frame}: {error}',
                                      throttle_duration_sec=5.0)
            return None

    def _render(self):
        cam = self._lookup(self.cam_frame)
        if cam is None:
            return
        for actor, frame in self.actors:
            m = self._lookup(frame)
            if m is not None:
                actor.SetUserMatrix(vtk_matrix(m))
        pos, forward, up = cam[:3, 3], cam[:3, 1], cam[:3, 2]    # y forward, z up
        camera = self.renderer.GetActiveCamera()
        camera.SetPosition(*pos)
        camera.SetFocalPoint(*(pos + forward))
        camera.SetViewUp(*up)
        camera.SetViewAngle(self.fov)
        camera.SetClippingRange(0.05, 20.0)
        self.window.Render()
        grab = vtk.vtkWindowToImageFilter()
        grab.SetInput(self.window)
        grab.ReadFrontBufferOff()
        grab.Update()
        image = grab.GetOutput()
        pixels = numpy_support.vtk_to_numpy(image.GetPointData().GetScalars())
        pixels = np.flipud(pixels.reshape(self.h, self.w, -1)[:, :, :3])
        stamp = self.get_clock().now().to_msg()
        msg = Image()
        msg.header.stamp, msg.header.frame_id = stamp, self.optical
        msg.height, msg.width, msg.encoding = self.h, self.w, 'rgb8'
        msg.step = self.w * 3
        msg.data = np.ascontiguousarray(pixels).tobytes()
        self.pub_image.publish(msg)
        f = (self.h / 2.0) / math.tan(math.radians(self.fov) / 2.0)
        info = CameraInfo()
        info.header, info.height, info.width = msg.header, self.h, self.w
        info.distortion_model, info.d = 'plumb_bob', [0.0] * 5
        info.k = [f, 0.0, self.w / 2.0, 0.0, f, self.h / 2.0, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [f, 0.0, self.w / 2.0, 0.0, 0.0, f, self.h / 2.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        self.pub_info.publish(info)


def main(args=None):
    rclpy.init(args=args)
    node = CameraRender()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
