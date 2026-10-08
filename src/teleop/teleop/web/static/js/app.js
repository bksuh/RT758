// RT758 Web Dashboard Client - Dual Robot Telemetry & 3D Articulated Kinematics Visualizer
(function() {
    let ws = null;
    let canvasVisualizer = null;
    let telemetryChart = null;

    // Three.js scene & rendering
    let scene = null, camera = null, renderer = null;
    let usingThree = false;
    let lastAnimTime = performance.now();

    // Robot Kinematic Chain Instances
    let omniChain = null;
    let omyChain = null;

    // Orbit Camera State
    let isDragging = false;
    let prevMouseX = 0, prevMouseY = 0;
    let orbitAzimuth = Math.PI * 0.35;    // Horizontal angle
    let orbitElevation = 0.45;           // Vertical angle
    let orbitDistance = 1.35;            // Camera distance
    const orbitTarget = new THREE.Vector3(0.0, -0.1, 0.25);

    const OMNI_JOINTS = ['waist', 'shoulder', 'elbow', 'yaw', 'pitch', 'roll'];
    const OMY_JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6'];

    // --- 1. HTML5 Canvas 2D Rolling Telemetry Chart ---
    class TelemetryChart {
        constructor(canvasId, maxPoints = 50) {
            this.canvas = document.getElementById(canvasId);
            if (!this.canvas) return;
            this.ctx = this.canvas.getContext('2d');
            this.maxPoints = maxPoints;
            this.latencies = [];
            this.jitters = [];
            this.resize();
            window.addEventListener('resize', () => this.resize());
        }

        resize() {
            if (!this.canvas) return;
            const rect = this.canvas.parentElement.getBoundingClientRect();
            const dpr = window.devicePixelRatio || 1;
            this.width = rect.width;
            this.height = 150;
            this.canvas.width = this.width * dpr;
            this.canvas.height = this.height * dpr;
            this.canvas.style.width = `${this.width}px`;
            this.canvas.style.height = `${this.height}px`;
            this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
            this.render();
        }

        push(latency, jitter) {
            this.latencies.push(latency);
            this.jitters.push(jitter);
            if (this.latencies.length > this.maxPoints) {
                this.latencies.shift();
                this.jitters.shift();
            }
            this.updateStats();
            this.render();
        }

        updateStats() {
            const statLat = document.getElementById('chart_stat_lat');
            const statJit = document.getElementById('chart_stat_jit');
            const statP95 = document.getElementById('chart_stat_p95');
            const statRms = document.getElementById('chart_stat_rms');

            if (this.latencies.length > 0) {
                const curLat = this.latencies[this.latencies.length - 1];
                const curJit = this.jitters[this.jitters.length - 1];
                if (statLat) statLat.textContent = `${curLat.toFixed(2)} ms`;
                if (statJit) statJit.textContent = `${curJit.toFixed(2)} ms`;

                // Calculate P95 of latency
                const sorted = [...this.latencies].sort((a, b) => a - b);
                const p95Idx = Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95));
                if (statP95) statP95.textContent = `${sorted[p95Idx].toFixed(2)} ms`;

                // Calculate RMS jitter
                let sumSq = 0;
                for (let i = 0; i < this.jitters.length; i++) {
                    sumSq += this.jitters[i] * this.jitters[i];
                }
                const rms = Math.sqrt(sumSq / this.jitters.length);
                if (statRms) statRms.textContent = `${rms.toFixed(2)} ms`;
            }
        }

        render() {
            if (!this.ctx) return;
            const ctx = this.ctx;
            const w = this.width;
            const h = this.height;
            const padLeft = 45, padRight = 15, padTop = 15, padBottom = 22;
            const plotW = w - padLeft - padRight;
            const plotH = h - padTop - padBottom;

            ctx.clearRect(0, 0, w, h);

            // Dynamic Y-axis scale (min 10 ms, auto-expand with 20% margin)
            let maxVal = Math.max(10.0, ...this.latencies, ...this.jitters);
            const yMax = Math.ceil(maxVal * 1.25 / 5) * 5;

            // Grid lines
            ctx.strokeStyle = '#24242A';
            ctx.lineWidth = 1;
            ctx.fillStyle = '#8E8E93';
            ctx.font = '10px -apple-system, "SF Mono", monospace';
            ctx.textAlign = 'right';

            const gridSteps = 4;
            for (let i = 0; i <= gridSteps; i++) {
                const v = (yMax / gridSteps) * i;
                const y = padTop + plotH - (v / yMax) * plotH;
                ctx.beginPath();
                ctx.moveTo(padLeft, y);
                ctx.lineTo(w - padRight, y);
                ctx.stroke();
                ctx.fillText(`${v.toFixed(0)} ms`, padLeft - 6, y + 3);
            }

            // 10 ms SLA Reference Line (Red dashed)
            if (10.0 <= yMax) {
                const ySla = padTop + plotH - (10.0 / yMax) * plotH;
                ctx.save();
                ctx.strokeStyle = 'rgba(255, 69, 58, 0.45)';
                ctx.setLineDash([4, 4]);
                ctx.beginPath();
                ctx.moveTo(padLeft, ySla);
                ctx.lineTo(w - padRight, ySla);
                ctx.stroke();
                ctx.fillStyle = 'rgba(255, 69, 58, 0.7)';
                ctx.fillText('10 ms SLA', w - padRight, ySla - 4);
                ctx.restore();
            }

            if (this.latencies.length < 2) return;

            // Plot series helper
            const plotSeries = (data, strokeColor, fillColor) => {
                const n = data.length;
                const stepX = plotW / (this.maxPoints - 1);
                const startX = padLeft + (this.maxPoints - n) * stepX;

                ctx.beginPath();
                for (let i = 0; i < n; i++) {
                    const x = startX + i * stepX;
                    const y = padTop + plotH - (Math.min(data[i], yMax) / yMax) * plotH;
                    if (i === 0) ctx.moveTo(x, y);
                    else ctx.lineTo(x, y);
                }

                // Fill area gradient
                ctx.save();
                const lastX = startX + (n - 1) * stepX;
                ctx.lineTo(lastX, padTop + plotH);
                ctx.lineTo(startX, padTop + plotH);
                ctx.closePath();
                const grad = ctx.createLinearGradient(0, padTop, 0, padTop + plotH);
                grad.addColorStop(0, fillColor);
                grad.addColorStop(1, 'rgba(0,0,0,0)');
                ctx.fillStyle = grad;
                ctx.fill();
                ctx.restore();

                // Stroke line
                ctx.strokeStyle = strokeColor;
                ctx.lineWidth = 1.8;
                ctx.beginPath();
                for (let i = 0; i < n; i++) {
                    const x = startX + i * stepX;
                    const y = padTop + plotH - (Math.min(data[i], yMax) / yMax) * plotH;
                    if (i === 0) ctx.moveTo(x, y);
                    else ctx.lineTo(x, y);
                }
                ctx.stroke();
            };

            // Render Jitter (Amber) first, then Latency (Blue) on top
            plotSeries(this.jitters, '#FF9F0A', 'rgba(255, 159, 10, 0.20)');
            plotSeries(this.latencies, '#0A84FF', 'rgba(10, 132, 255, 0.25)');
        }
    }

    // --- 2. Procedural 3D Kinematic Chain Hierarchy ---
    function createLinkCylinder(endVec, radius, material) {
        const dir = new THREE.Vector3(endVec[0], endVec[1], endVec[2]);
        const len = dir.length();
        if (len < 1e-4) return new THREE.Group();

        const group = new THREE.Group();
        const geo = new THREE.CylinderGeometry(radius * 0.9, radius * 1.05, len, 16);
        const mesh = new THREE.Mesh(geo, material);

        // Position cylinder center halfway along vector
        mesh.position.copy(dir.clone().multiplyScalar(0.5));
        // Align Cylinder Y-axis (Three.js default) with target direction
        mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.clone().normalize());
        group.add(mesh);
        return group;
    }

    function createActuatorCollar(radius, len, axisVec, material) {
        const geo = new THREE.CylinderGeometry(radius, radius, len, 16);
        const mesh = new THREE.Mesh(geo, material);
        const axis = new THREE.Vector3(axisVec[0], axisVec[1], axisVec[2]).normalize();
        mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), axis);
        return mesh;
    }

    class RobotKinematicChain {
        constructor(spec, parentScene) {
            this.spec = spec;
            this.rootGroup = new THREE.Group();
            this.rootGroup.position.copy(spec.baseOffset);
            parentScene.add(this.rootGroup);

            this.jointGroups = {};
            this.targetJoints = {};
            this.currentJoints = {};

            this.buildChain();
        }

        buildChain() {
            // Build base pedestal
            if (this.spec.type === 'omni') {
                const baseGeo = new THREE.CylinderGeometry(0.065, 0.08, 0.03, 24);
                const baseMat = new THREE.MeshStandardMaterial({ color: 0x3A3A42, metalness: 0.8, roughness: 0.3 });
                const baseMesh = new THREE.Mesh(baseGeo, baseMat);
                baseMesh.rotation.x = Math.PI / 2;
                baseMesh.position.set(0, 0, 0.015);
                this.rootGroup.add(baseMesh);
            } else {
                const baseGeo = new THREE.BoxGeometry(0.16, 0.16, 0.04);
                const baseMat = new THREE.MeshStandardMaterial({ color: 0x222228, metalness: 0.9, roughness: 0.4 });
                const baseMesh = new THREE.Mesh(baseGeo, baseMat);
                baseMesh.position.set(0, 0, 0.02);
                this.rootGroup.add(baseMesh);
            }

            let currentParent = this.rootGroup;
            const primaryMat = new THREE.MeshStandardMaterial({
                color: this.spec.primaryColor,
                metalness: 0.7,
                roughness: 0.35
            });
            const collarMat = new THREE.MeshStandardMaterial({
                color: this.spec.accentColor,
                metalness: 0.8,
                roughness: 0.25
            });

            this.spec.joints.forEach((j) => {
                this.targetJoints[j.name] = 0.0;
                this.currentJoints[j.name] = 0.0;

                // 1. Origin Group (Fixed URDF translation and RPY)
                const originGroup = new THREE.Group();
                originGroup.position.set(j.origin[0], j.origin[1], j.origin[2]);
                originGroup.rotation.set(j.rpy[0], j.rpy[1], j.rpy[2], 'ZYX');
                currentParent.add(originGroup);

                // 2. Joint Group (Dynamic revolute rotation along axis)
                const jointGroup = new THREE.Group();
                originGroup.add(jointGroup);
                this.jointGroups[j.name] = {
                    group: jointGroup,
                    axis: new THREE.Vector3(j.axis[0], j.axis[1], j.axis[2]).normalize()
                };

                // 3. Actuator Collar Mesh
                const collar = createActuatorCollar(j.radius * 1.3, j.radius * 2.2, j.axis, collarMat);
                jointGroup.add(collar);

                // 4. Connecting Link Mesh to next joint
                if (j.nextOffset) {
                    const link = createLinkCylinder(j.nextOffset, j.radius, primaryMat);
                    jointGroup.add(link);
                }

                currentParent = jointGroup;
            });

            // End-Effector Attachments
            if (this.spec.type === 'omni') {
                // Stylus Pen
                const penGeo = new THREE.CylinderGeometry(0.005, 0.007, 0.11, 16);
                const penMat = new THREE.MeshStandardMaterial({ color: 0xD0D0D8, metalness: 0.9, roughness: 0.2 });
                const pen = new THREE.Mesh(penGeo, penMat);
                pen.position.set(0, 0.055, 0);
                currentParent.add(pen);

                const tipGeo = new THREE.SphereGeometry(0.012, 16, 16);
                const tipMat = new THREE.MeshStandardMaterial({
                    color: 0x0A84FF,
                    emissive: 0x0A84FF,
                    emissiveIntensity: 0.6,
                    roughness: 0.2
                });
                const tip = new THREE.Mesh(tipGeo, tipMat);
                tip.position.set(0, 0.11, 0);
                currentParent.add(tip);
            } else {
                // Parallel Gripper & TCP
                const gripBaseGeo = new THREE.BoxGeometry(0.06, 0.07, 0.04);
                const gripBaseMat = new THREE.MeshStandardMaterial({ color: 0x2A2A30, metalness: 0.8, roughness: 0.3 });
                const gripBase = new THREE.Mesh(gripBaseGeo, gripBaseMat);
                gripBase.position.set(0, -0.04, 0);
                currentParent.add(gripBase);

                // Gripper fingers
                const fingerGeo = new THREE.BoxGeometry(0.012, 0.045, 0.015);
                const fingerMat = new THREE.MeshStandardMaterial({ color: 0x30D158, metalness: 0.6, roughness: 0.3 });
                const leftFinger = new THREE.Mesh(fingerGeo, fingerMat);
                leftFinger.position.set(-0.02, -0.08, 0);
                currentParent.add(leftFinger);

                const rightFinger = new THREE.Mesh(fingerGeo, fingerMat);
                rightFinger.position.set(0.02, -0.08, 0);
                currentParent.add(rightFinger);

                // Glowing green TCP indicator
                const tcpGeo = new THREE.SphereGeometry(0.014, 16, 16);
                const tcpMat = new THREE.MeshStandardMaterial({
                    color: 0x30D158,
                    emissive: 0x30D158,
                    emissiveIntensity: 0.6,
                    roughness: 0.2
                });
                const tcp = new THREE.Mesh(tcpGeo, tcpMat);
                tcp.position.set(0, -0.10, 0);
                currentParent.add(tcp);
            }
        }

        setTargets(jointDict) {
            if (!jointDict) return;
            for (const name in jointDict) {
                if (this.targetJoints[name] !== undefined) {
                    this.targetJoints[name] = jointDict[name];
                }
            }
        }

        updateDamping(alpha) {
            for (const name in this.jointGroups) {
                const target = this.targetJoints[name] || 0.0;
                const curr = this.currentJoints[name] || 0.0;
                const next = curr + (target - curr) * alpha;
                this.currentJoints[name] = next;

                const node = this.jointGroups[name];
                node.group.setRotationFromAxisAngle(node.axis, next);
            }
        }
    }

    const OMNI_SPEC = {
        type: 'omni',
        baseOffset: new THREE.Vector3(-0.35, 0.0, 0.0),
        primaryColor: 0x0A84FF,
        accentColor: 0x5E5CE6,
        joints: [
            { name: 'waist', origin: [0, 0, 0.09], rpy: [0, 0, 0], axis: [0, 0, 1], nextOffset: [-0.0075, 0, 0.035], radius: 0.016 },
            { name: 'shoulder', origin: [-0.0075, 0, 0.035], rpy: [0, 0, 0], axis: [1, 0, 0], nextOffset: [0.0075, 0.134, 0], radius: 0.012 },
            { name: 'elbow', origin: [0.0075, 0.134, 0], rpy: [-1.5, 0, 0], axis: [1, 0, 0], nextOffset: [0, 0.08, 0], radius: 0.010 },
            { name: 'yaw', origin: [0, 0.08, 0], rpy: [0, 0, 0], axis: [0, 1, 0], nextOffset: [0, 0.0525, 0], radius: 0.008 },
            { name: 'pitch', origin: [0, 0.0525, 0], rpy: [1.5707, 0, 0], axis: [1, 0, 0], nextOffset: [0, -0.029, 0], radius: 0.007 },
            { name: 'roll', origin: [0, -0.029, 0], rpy: [0, 0, -3.14159], axis: [0, 1, 0], nextOffset: [0, 0, 0], radius: 0.006 }
        ]
    };

    const OMY_SPEC = {
        type: 'omy',
        baseOffset: new THREE.Vector3(0.15, 0.0, 0.0),
        primaryColor: 0x30D158,
        accentColor: 0x34C759,
        joints: [
            { name: 'joint1', origin: [0, 0, 0.1715], rpy: [0, 0, 0], axis: [0, 0, 1], nextOffset: [0, -0.1215, 0], radius: 0.040 },
            { name: 'joint2', origin: [0, -0.1215, 0], rpy: [0, 0, 0], axis: [0, 1, 0], nextOffset: [0, 0, 0.247], radius: 0.036 },
            { name: 'joint3', origin: [0, 0, 0.247], rpy: [0, 0, 0], axis: [0, 1, 0], nextOffset: [0, 0.1215, 0.2195], radius: 0.032 },
            { name: 'joint4', origin: [0, 0.1215, 0.2195], rpy: [0, 0, 0], axis: [0, 1, 0], nextOffset: [0, -0.113, 0], radius: 0.028 },
            { name: 'joint5', origin: [0, -0.113, 0], rpy: [0, 0, 0], axis: [0, 0, 1], nextOffset: [0, 0, 0.1155], radius: 0.026 },
            { name: 'joint6', origin: [0, 0, 0.1155], rpy: [0, 0, 0], axis: [0, 1, 0], nextOffset: [0, -0.103, 0], radius: 0.024 }
        ]
    };

    function updateCameraOrbit() {
        if (!camera) return;
        const x = orbitTarget.x + orbitDistance * Math.cos(orbitElevation) * Math.sin(orbitAzimuth);
        const y = orbitTarget.y - orbitDistance * Math.cos(orbitElevation) * Math.cos(orbitAzimuth);
        const z = orbitTarget.z + orbitDistance * Math.sin(orbitElevation);
        camera.position.set(x, y, z);
        camera.lookAt(orbitTarget);
    }

    function init3D() {
        const container = document.getElementById('viewport3d');
        if (!container) return;

        if (typeof THREE !== 'undefined') {
            try {
                usingThree = true;
                scene = new THREE.Scene();
                scene.background = new THREE.Color(0x0C0C0E);

                const aspect = container.clientWidth / (container.clientHeight || 320);
                camera = new THREE.PerspectiveCamera(42, aspect, 0.05, 10.0);
                camera.up.set(0, 0, 1);
                updateCameraOrbit();

                renderer = new THREE.WebGLRenderer({ antialias: true });
                renderer.setSize(container.clientWidth, container.clientHeight || 320);
                renderer.setPixelRatio(window.devicePixelRatio || 1);
                container.appendChild(renderer.domElement);

                // Grid & Lighting
                const grid = new THREE.GridHelper(1.4, 14, 0x33333E, 0x1E1E24);
                grid.rotation.x = Math.PI / 2;
                scene.add(grid);

                const dirLight1 = new THREE.DirectionalLight(0xFFFFFF, 1.4);
                dirLight1.position.set(1.5, -2, 2.5);
                scene.add(dirLight1);

                const dirLight2 = new THREE.DirectionalLight(0x8E8E93, 0.8);
                dirLight2.position.set(-1.5, 2, 1);
                scene.add(dirLight2);

                scene.add(new THREE.AmbientLight(0x50505A));

                // Instantiate Articulated Kinematic Robot Arms
                omniChain = new RobotKinematicChain(OMNI_SPEC, scene);
                omyChain = new RobotKinematicChain(OMY_SPEC, scene);

                // Pointer Drag Orbit Controls & Wheel Zoom
                container.addEventListener('mousedown', (e) => {
                    isDragging = true;
                    prevMouseX = e.clientX;
                    prevMouseY = e.clientY;
                });
                window.addEventListener('mouseup', () => { isDragging = false; });
                window.addEventListener('mousemove', (e) => {
                    if (!isDragging) return;
                    const dx = (e.clientX - prevMouseX) * 0.008;
                    const dy = (e.clientY - prevMouseY) * 0.008;
                    prevMouseX = e.clientX;
                    prevMouseY = e.clientY;

                    orbitAzimuth += dx;
                    orbitElevation = Math.max(0.05, Math.min(Math.PI / 2 - 0.05, orbitElevation + dy));
                    updateCameraOrbit();
                });

                container.addEventListener('wheel', (e) => {
                    e.preventDefault();
                    orbitDistance = Math.max(0.4, Math.min(2.8, orbitDistance + e.deltaY * 0.0015));
                    updateCameraOrbit();
                }, { passive: false });

                window.addEventListener('resize', () => {
                    if (!renderer || !camera || !container) return;
                    camera.aspect = container.clientWidth / (container.clientHeight || 320);
                    camera.updateProjectionMatrix();
                    renderer.setSize(container.clientWidth, container.clientHeight || 320);
                });

                function animate(time) {
                    requestAnimationFrame(animate);
                    const dt = Math.min((time - lastAnimTime) * 0.001, 0.1);
                    lastAnimTime = time;

                    // Smooth exponential damping (lerp)
                    const alpha = 1.0 - Math.exp(-30.0 * dt);
                    if (omniChain) omniChain.updateDamping(alpha);
                    if (omyChain) omyChain.updateDamping(alpha);

                    if (renderer && scene && camera) {
                        renderer.render(scene, camera);
                    }
                }
                requestAnimationFrame(animate);
                return;
            } catch (e) {
                console.warn('Three.js init failed, falling back to Canvas2D', e);
            }
        }

        // Fallback to Canvas 2D
        const canvas = document.createElement('canvas');
        canvas.id = 'canvas_fallback';
        container.appendChild(canvas);
        if (typeof Canvas3DVisualizer !== 'undefined') {
            canvasVisualizer = new Canvas3DVisualizer('canvas_fallback');
        }
    }

    // --- 3. Telemetry HUD & Trajectory Panel Updates ---
    function updateHUD(telemetry) {
        if (!telemetry) return;

        // Rate
        const rateEl = document.getElementById('val_rate');
        if (rateEl && telemetry.rate_hz) {
            rateEl.textContent = `${telemetry.rate_hz.telemetry.toFixed(1)} Hz`;
        }

        // Master EE
        const masterEeEl = document.getElementById('val_master_ee');
        if (masterEeEl && telemetry.omni && telemetry.omni.cartesian) {
            const c = telemetry.omni.cartesian;
            masterEeEl.textContent = `X:${c.x.toFixed(3)} Y:${c.y.toFixed(3)} Z:${c.z.toFixed(3)} m`;
        }

        // Slave EE
        const slaveEeEl = document.getElementById('val_slave_ee');
        if (slaveEeEl && telemetry.omy && telemetry.omy.cartesian) {
            const c = telemetry.omy.cartesian;
            slaveEeEl.textContent = `X:${c.x.toFixed(3)} Y:${c.y.toFixed(3)} Z:${c.z.toFixed(3)} m`;
        }

        // Latency & Jitter
        let lat = 0.25;
        let jit = 0.12;
        if (telemetry.status) {
            lat = telemetry.status.latency_ms || 0.25;
            jit = telemetry.status.jitter_ms || 0.12;
            const latEl = document.getElementById('val_latency');
            const jitEl = document.getElementById('val_jitter');
            if (latEl) latEl.textContent = `${lat.toFixed(2)} ms`;
            if (jitEl) jitEl.textContent = `${jit.toFixed(2)} ms`;
        }

        // Push to rolling canvas chart
        if (telemetryChart) {
            telemetryChart.push(lat, jit);
        }

        // Update Joint progress bars & numeric text
        if (telemetry.omni && telemetry.omni.joints) {
            OMNI_JOINTS.forEach(j => {
                const val = telemetry.omni.joints[j] || 0.0;
                const textEl = document.getElementById(`omni_${j}_val`);
                const barEl = document.getElementById(`omni_${j}_bar`);
                if (textEl) textEl.textContent = `${(val * 180 / Math.PI).toFixed(1)}° (${val.toFixed(2)} rad)`;
                if (barEl) {
                    const pct = Math.max(0, Math.min(100, (val + Math.PI) / (2 * Math.PI) * 100));
                    barEl.style.width = `${pct}%`;
                }
            });
            if (omniChain) omniChain.setTargets(telemetry.omni.joints);
        }

        if (telemetry.omy && telemetry.omy.joints) {
            OMY_JOINTS.forEach(j => {
                const val = telemetry.omy.joints[j] || 0.0;
                const textEl = document.getElementById(`omy_${j}_val`);
                const barEl = document.getElementById(`omy_${j}_bar`);
                if (textEl) textEl.textContent = `${(val * 180 / Math.PI).toFixed(1)}° (${val.toFixed(2)} rad)`;
                if (barEl) {
                    const pct = Math.max(0, Math.min(100, (val + Math.PI) / (2 * Math.PI) * 100));
                    barEl.style.width = `${pct}%`;
                }
            });
            if (omyChain) omyChain.setTargets(telemetry.omy.joints);
        }

        // Fallback update
        if (!usingThree && canvasVisualizer) {
            canvasVisualizer.updatePoses(telemetry.omni, telemetry.omy);
        }

        // Trajectory Panel State Machine
        if (telemetry.trajectory) {
            updateTrajectoryUI(telemetry.trajectory);
        }
    }

    function formatDuration(sec) {
        const m = Math.floor(sec / 60);
        const s = (sec % 60).toFixed(1);
        return `${m < 10 ? '0' : ''}${m}:${s < 10 ? '0' : ''}${s}`;
    }

    function updateTrajectoryUI(traj) {
        const badge = document.getElementById('traj_badge');
        const btnRec = document.getElementById('btn_record');
        const btnStopRec = document.getElementById('btn_stop_record');
        const btnPlay = document.getElementById('btn_playback');
        const btnStopPlay = document.getElementById('btn_stop_playback');
        const btnCsv = document.getElementById('btn_export_csv');
        const btnJson = document.getElementById('btn_export_json');
        const btnClear = document.getElementById('btn_clear_traj');
        const durEl = document.getElementById('rec_duration');
        const sampEl = document.getElementById('rec_samples');
        const progBar = document.getElementById('playback_progress_bar');
        const progTxt = document.getElementById('playback_progress_text');

        const state = traj.state || 'IDLE';
        const samples = traj.samples || 0;
        const dur = traj.duration_s || 0.0;
        const playback = traj.playback || {};

        if (durEl) durEl.textContent = formatDuration(dur);
        if (sampEl) sampEl.textContent = `${samples} pts`;

        if (playback.is_playing) {
            if (badge) {
                badge.className = 'badge badge-playing';
                badge.textContent = '▶ PLAYING (50 Hz)';
            }
            if (progBar) progBar.style.width = `${playback.progress_pct}%`;
            if (progTxt) progTxt.textContent = `${playback.progress_pct}%`;

            if (btnRec) btnRec.disabled = true;
            if (btnStopRec) btnStopRec.disabled = true;
            if (btnPlay) btnPlay.disabled = true;
            if (btnStopPlay) btnStopPlay.disabled = false;
            if (btnCsv) btnCsv.disabled = true;
            if (btnJson) btnJson.disabled = true;
            if (btnClear) btnClear.disabled = true;
        } else if (state === 'RECORDING') {
            if (badge) {
                badge.className = 'badge badge-recording';
                badge.textContent = '● RECORDING';
            }
            if (btnRec) btnRec.disabled = true;
            if (btnStopRec) btnStopRec.disabled = false;
            if (btnPlay) btnPlay.disabled = true;
            if (btnStopPlay) btnStopPlay.disabled = true;
            if (btnCsv) btnCsv.disabled = true;
            if (btnJson) btnJson.disabled = true;
            if (btnClear) btnClear.disabled = true;
        } else {
            // STOPPED or IDLE
            if (badge) {
                if (samples > 0) {
                    badge.className = 'badge badge-ready';
                    badge.textContent = `● READY (${samples} pts)`;
                } else {
                    badge.className = 'badge badge-idle';
                    badge.textContent = '○ IDLE';
                }
            }
            if (progBar && !playback.is_playing) progBar.style.width = '0%';
            if (progTxt && !playback.is_playing) progTxt.textContent = '0%';

            if (btnRec) btnRec.disabled = false;
            if (btnStopRec) btnStopRec.disabled = true;
            if (btnPlay) btnPlay.disabled = (samples === 0);
            if (btnStopPlay) btnStopPlay.disabled = true;
            if (btnCsv) btnCsv.disabled = (samples === 0);
            if (btnJson) btnJson.disabled = (samples === 0);
            if (btnClear) btnClear.disabled = (samples === 0);
        }
    }

    // --- 4. Trajectory Action Handlers ---
    window.handleStartRecord = function() {
        fetch('/api/trajectory/record/start', { method: 'POST' })
            .then(res => res.json())
            .catch(err => console.error('Failed to start recording:', err));
    };

    window.handleStopRecord = function() {
        fetch('/api/trajectory/record/stop', { method: 'POST' })
            .then(res => res.json())
            .catch(err => console.error('Failed to stop recording:', err));
    };

    window.handleStartPlayback = function() {
        fetch('/api/trajectory/playback/start', { method: 'POST' })
            .then(res => res.json())
            .catch(err => console.error('Failed to start playback:', err));
    };

    window.handleStopPlayback = function() {
        fetch('/api/trajectory/playback/stop', { method: 'POST' })
            .then(res => res.json())
            .catch(err => console.error('Failed to stop playback:', err));
    };

    window.handleExportCSV = function() {
        window.location.href = '/api/trajectory/export/csv';
    };

    window.handleExportJSON = function() {
        window.location.href = '/api/trajectory/export/json';
    };

    window.handleClearTrajectory = function() {
        fetch('/api/trajectory/clear', { method: 'POST' })
            .then(res => res.json())
            .catch(err => console.error('Failed to clear trajectory:', err));
    };

    // --- 5. WebSocket Connection Lifecycle ---
    function connectWebSocket() {
        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const wsUrl = `${protocol}//${window.location.host}/ws`;
        const badge = document.getElementById('conn_badge');

        ws = new WebSocket(wsUrl);

        ws.onopen = () => {
            if (badge) {
                badge.className = 'badge badge-online';
                badge.textContent = '● Live ROS 2 Connected';
            }
        };

        ws.onmessage = (event) => {
            try {
                const telemetry = JSON.parse(event.data);
                updateHUD(telemetry);
            } catch (e) {}
        };

        ws.onclose = () => {
            if (badge) {
                badge.className = 'badge badge-offline';
                badge.textContent = '○ Reconnecting...';
            }
            setTimeout(connectWebSocket, 1000);
        };

        ws.onerror = () => {
            if (ws) ws.close();
        };
    }

    window.addEventListener('DOMContentLoaded', () => {
        telemetryChart = new TelemetryChart('telemetryChart');
        init3D();
        connectWebSocket();
    });
})();
