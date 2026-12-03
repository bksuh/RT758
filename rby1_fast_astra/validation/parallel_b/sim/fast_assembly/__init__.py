"""RB-Y1 Bimanual Fast Peg-in-Socket Assembly Stack.

Modules:
  - config: Workspace geometry, part specs, speed profiles, portable tool paths
  - kinematics: 7-DOF analytical/LM IK, FK, stereo camera projections
  - collision: Exact OBB/capsule self-, table-, bin-, and part-collision checks
  - calibration: Fast 6-camera ArUco hand-eye + encoder-bias calibration
  - perception: Multi-view 6D pose estimation, CAD silhouette & half-turn refinement
  - multiview_id / cnn_worker: Multi-view 5-shape classification & inventory elimination
  - stereo_depth: Fast-FoundationStereo TRT FP16 depth + Multi-Cam 3D CAD-ICP
  - visual_servo: Oblique left-wrist watch poses, pin-only visual servo, 2D seat check
  - insertion: 4-stage Closed-Loop 3D Stereo-PBVS + 30 Hz Virtual-RCC Active Admittance
  - flipping: Single-step (SIDE->UP) & compound (DOWN->SIDE->UP) dual-arm flip planner
  - assembly: Parallel pick, staging-pad tip, in-bin / center-table assembly & delivery
  - tracker: Real-time 10-part world belief tracker & HEAD-camera bin verification
  - hud: Publication-grade QHD (2560x1440) HUD sidebar & 6D wireframe overlay renderer
  - controller / mission: Asynchronous motion controller & main interleaved mission loop
"""
