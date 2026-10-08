// Canvas3D - Pure HTML5 Canvas 3D isometric fallback visualizer for RT758 robots
// Features multi-segment articulated stick skeleton rendering for Omni and OMY
(function(window) {
    class Canvas3DVisualizer {
        constructor(canvasId) {
            this.canvas = document.getElementById(canvasId);
            if (!this.canvas) return;
            this.ctx = this.canvas.getContext('2d');
            this.omniPose = { x: 0, y: 0.197, z: 0.056 };
            this.omyPose = { x: 0.207, y: -0.265, z: 0.544 };
            this.omniJoints = { waist: 0, shoulder: 0.35, elbow: 0.35, yaw: 6.28, pitch: 0, roll: 0 };
            this.omyJoints = { joint1: 0, joint2: -0.6, joint3: 1.2, joint4: 0, joint5: 0.9, joint6: 0 };
            this.trailOmni = [];
            this.trailOmy = [];
            this.resize();
            window.addEventListener('resize', () => this.resize());
            this.render();
        }

        resize() {
            if (!this.canvas) return;
            this.width = this.canvas.parentElement.clientWidth;
            this.height = this.canvas.parentElement.clientHeight || 340;
            this.canvas.width = this.width;
            this.canvas.height = this.height;
        }

        project(x, y, z, originX, originY, scale = 220) {
            const isoX = originX + (x - y) * Math.cos(Math.PI / 6) * scale;
            const isoY = originY + (x + y) * Math.sin(Math.PI / 6) * scale - z * scale;
            return { x: isoX, y: isoY };
        }

        updatePoses(omni, omy) {
            if (omni) {
                if (omni.cartesian) {
                    this.omniPose = omni.cartesian;
                    this.trailOmni.push({ ...this.omniPose });
                    if (this.trailOmni.length > 30) this.trailOmni.shift();
                }
                if (omni.joints) {
                    this.omniJoints = omni.joints;
                }
            }
            if (omy) {
                if (omy.cartesian) {
                    this.omyPose = omy.cartesian;
                    this.trailOmy.push({ ...this.omyPose });
                    if (this.trailOmy.length > 30) this.trailOmy.shift();
                }
                if (omy.joints) {
                    this.omyJoints = omy.joints;
                }
            }
        }

        drawGrid(originX, originY, scale = 220) {
            const ctx = this.ctx;
            ctx.strokeStyle = '#222228';
            ctx.lineWidth = 1;
            for (let i = -4; i <= 4; i++) {
                const p1 = this.project(i * 0.1, -0.4, 0, originX, originY, scale);
                const p2 = this.project(i * 0.1, 0.4, 0, originX, originY, scale);
                ctx.beginPath();
                ctx.moveTo(p1.x, p1.y);
                ctx.lineTo(p2.x, p2.y);
                ctx.stroke();

                const p3 = this.project(-0.4, i * 0.1, 0, originX, originY, scale);
                const p4 = this.project(0.4, i * 0.1, 0, originX, originY, scale);
                ctx.beginPath();
                ctx.moveTo(p3.x, p3.y);
                ctx.lineTo(p4.x, p4.y);
                ctx.stroke();
            }
        }

        drawSkeleton(points, strokeColor, jointColor, jointRadius = 4) {
            const ctx = this.ctx;
            if (points.length < 2) return;

            // Draw link bones
            ctx.strokeStyle = strokeColor;
            ctx.lineWidth = 3;
            ctx.lineCap = 'round';
            ctx.lineJoin = 'round';
            ctx.beginPath();
            ctx.moveTo(points[0].x, points[0].y);
            for (let i = 1; i < points.length; i++) {
                ctx.lineTo(points[i].x, points[i].y);
            }
            ctx.stroke();

            // Draw joint collars / pivot nodes
            ctx.fillStyle = jointColor;
            for (let i = 0; i < points.length; i++) {
                ctx.beginPath();
                const r = (i === 0) ? jointRadius + 2 : (i === points.length - 1 ? jointRadius + 3 : jointRadius);
                ctx.arc(points[i].x, points[i].y, r, 0, Math.PI * 2);
                ctx.fill();
                ctx.strokeStyle = '#141416';
                ctx.lineWidth = 1.5;
                ctx.stroke();
            }
        }

        render() {
            if (!this.ctx) return;
            const ctx = this.ctx;
            ctx.clearRect(0, 0, this.width, this.height);

            const midX = this.width / 2;
            const midY = this.height / 2 + 40;
            const scale = 220;

            this.drawGrid(midX, midY, scale);

            // 1. Omni (Master) Multi-Segment Stick Skeleton
            const bxM = -0.35, byM = 0.0, bzM = 0.0;
            const pOmniBase = this.project(bxM, byM, bzM, midX, midY, scale);
            const pOmniTorso = this.project(bxM, byM, bzM + 0.09, midX, midY, scale);
            const pOmniShoulder = this.project(bxM - 0.0075, byM, bzM + 0.125, midX, midY, scale);

            const eeX_M = (this.omniPose.x || 0.0) - 0.35;
            const eeY_M = this.omniPose.y || 0.197;
            const eeZ_M = this.omniPose.z || 0.056;
            const pOmniEE = this.project(eeX_M, eeY_M, eeZ_M, midX, midY, scale);

            // Intermediate elbow & wrist via geometric interpolation
            const midOmni1 = {
                x: (bxM - 0.0075) * 0.4 + eeX_M * 0.6,
                y: byM * 0.4 + eeY_M * 0.6,
                z: (bzM + 0.125) * 0.4 + eeZ_M * 0.6 + 0.08
            };
            const pOmniElbow = this.project(midOmni1.x, midOmni1.y, midOmni1.z, midX, midY, scale);

            const midOmni2 = {
                x: (bxM - 0.0075) * 0.15 + eeX_M * 0.85,
                y: byM * 0.15 + eeY_M * 0.85,
                z: (bzM + 0.125) * 0.15 + eeZ_M * 0.85 + 0.03
            };
            const pOmniWrist = this.project(midOmni2.x, midOmni2.y, midOmni2.z, midX, midY, scale);

            const omniSkeleton = [pOmniBase, pOmniTorso, pOmniShoulder, pOmniElbow, pOmniWrist, pOmniEE];
            this.drawSkeleton(omniSkeleton, 'rgba(10, 132, 255, 0.65)', '#0A84FF', 4);

            // 2. ROBOTIS OMY-F3M (Slave) Multi-Segment Stick Skeleton
            const bxS = 0.15, byS = 0.0, bzS = 0.0;
            const pOmyBase = this.project(bxS, byS, bzS, midX, midY, scale);
            const pOmyLink1 = this.project(bxS, byS, bzS + 0.1715, midX, midY, scale);
            const pOmyLink2 = this.project(bxS, byS - 0.1215, bzS + 0.1715, midX, midY, scale);

            const eeX_S = (this.omyPose.x || 0.207) + 0.15;
            const eeY_S = this.omyPose.y || -0.265;
            const eeZ_S = this.omyPose.z || 0.544;
            const pOmyEE = this.project(eeX_S, eeY_S, eeZ_S, midX, midY, scale);

            const midOmy1 = {
                x: bxS * 0.5 + eeX_S * 0.5,
                y: (byS - 0.1215) * 0.5 + eeY_S * 0.5,
                z: (bzS + 0.1715) * 0.3 + eeZ_S * 0.7 + 0.06
            };
            const pOmyElbow = this.project(midOmy1.x, midOmy1.y, midOmy1.z, midX, midY, scale);

            const midOmy2 = {
                x: bxS * 0.2 + eeX_S * 0.8,
                y: (byS - 0.1215) * 0.2 + eeY_S * 0.8,
                z: (bzS + 0.1715) * 0.1 + eeZ_S * 0.9 + 0.02
            };
            const pOmyWrist = this.project(midOmy2.x, midOmy2.y, midOmy2.z, midX, midY, scale);

            const omySkeleton = [pOmyBase, pOmyLink1, pOmyLink2, pOmyElbow, pOmyWrist, pOmyEE];
            this.drawSkeleton(omySkeleton, 'rgba(48, 209, 88, 0.65)', '#30D158', 5);

            requestAnimationFrame(() => this.render());
        }
    }
    window.Canvas3DVisualizer = Canvas3DVisualizer;
})(window);
