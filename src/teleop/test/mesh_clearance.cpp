// Test-only C ABI bridge to Bullet's convex distance query. Shapes are shared
// by both identical OMY models; each query supplies their independent poses.
#include <btBulletCollisionCommon.h>
#include <BulletCollision/NarrowPhaseCollision/btGjkPairDetector.h>
#include <BulletCollision/NarrowPhaseCollision/btGjkEpaPenetrationDepthSolver.h>
#include <BulletCollision/NarrowPhaseCollision/btVoronoiSimplexSolver.h>
#include <BulletCollision/NarrowPhaseCollision/btPointCollector.h>
#include <algorithm>
#include <vector>

static std::vector<btConvexShape *> shapes;

extern "C" int add_shape(const double *points, int count)
{
  auto *shape = new btConvexHullShape();
  shape->setMargin(0);
  for (int i = 0; i < count; ++i) {
    shape->addPoint(btVector3(points[3*i], points[3*i+1], points[3*i+2]), false);
  }
  shape->recalcLocalAabb();
  shape->optimizeConvexHull();
  shapes.push_back(shape);
  return shapes.size() - 1;
}

extern "C" double minimum_distance(const double *poses, int count, int *pair)
{
  std::vector<btTransform> transforms(2 * count);
  std::vector<btVector3> lower(2 * count), upper(2 * count);
  for (int i = 0; i < 2 * count; ++i) {
    const auto *p = poses + 7 * i;
    transforms[i] = btTransform(btQuaternion(p[3], p[4], p[5], p[6]),
      btVector3(p[0], p[1], p[2]));
    shapes[i % count]->getAabb(transforms[i], lower[i], upper[i]);
  }
  double best = 10;
  for (int i = 0; i < count; ++i) {
    for (int j = 0; j < count; ++j) {
      double bound_squared = 0;
      for (int axis = 0; axis < 3; ++axis) {
        const double gap = std::max(0.0, std::max(
          double(lower[i][axis] - upper[j + count][axis]),
          double(lower[j + count][axis] - upper[i][axis])));
        bound_squared += gap * gap;
      }
      // An AABB lower bound cannot beat the current closest convex pair.
      if (bound_squared > std::max(best, 0.0) * std::max(best, 0.0)) {
        continue;
      }
      btVoronoiSimplexSolver simplex;
      btGjkEpaPenetrationDepthSolver penetration;
      btGjkPairDetector detector(shapes[i], shapes[j], &simplex, &penetration);
      btDiscreteCollisionDetectorInterface::ClosestPointInput input;
      input.m_transformA = transforms[i];
      input.m_transformB = transforms[j + count];
      btPointCollector result;
      detector.getClosestPoints(input, result, nullptr);
      if (result.m_hasResult && result.m_distance < best) {
        best = result.m_distance;
        pair[0] = i;
        pair[1] = j;
      }
    }
  }
  return best;
}

extern "C" int add_box(double x, double y, double z)
{
  auto *shape = new btBoxShape(btVector3(x, y, z));
  shape->setMargin(0);
  shapes.push_back(shape);
  return shapes.size() - 1;
}

extern "C" int add_cylinder(double radius, double half_height)
{
  auto *shape = new btCylinderShapeZ(btVector3(radius, radius, half_height));
  shape->setMargin(0);
  shapes.push_back(shape);
  return shapes.size() - 1;
}

extern "C" int add_sphere(double radius)
{
  shapes.push_back(new btSphereShape(radius));
  return shapes.size() - 1;
}
