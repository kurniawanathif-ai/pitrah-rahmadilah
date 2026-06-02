// ==========================================
// NEURODRONE EVOLUTION - SIMULATOR CORE LOGIC
// ==========================================

// Global configuration constants
const CANVAS_WIDTH = 800;
const CANVAS_HEIGHT = 520;
const START_X = 80;
const START_Y = 260;
const TARGET_RADIUS = 16;
const DRONE_RADIUS = 10;
const MAX_RAY_DIST = 180;

// State management
let populationSize = 60;
let mutationRate = 0.08;
let elitismPercent = 5; // top 5%
let simSpeed = 1;
let currentGen = 1;
let timeLimit = 30; // seconds
let framesRemaining = timeLimit * 60;
let isPaused = false;

// Physics / Simulation variables
let drones = [];
let deadDrones = [];
let obstacles = [];
let target = { x: 720, y: 260, r: TARGET_RADIUS };
let initialDistance = 0; // calculated at gen start
let allTimeBestFitness = 0;
let totalSuccessCount = 0;
let explosionParticles = [];

// Selected drone for visualization (locked by user, or defaults to current best)
let selectedDrone = null;

// Drawing & editing state
let currentTool = 'circle'; // 'circle', 'wall', 'target'
let isDrawing = false;
let isDraggingTarget = false;
let dragStartX = 0;
let dragStartY = 0;
let dragEndX = 0;
let dragEndY = 0;
let chart = null;

// DOM elements
let simCanvas, simCtx;
let annCanvas, annCtx;
let btnPlayPause, btnNextGen, btnReset;
let sliderPopSize, sliderMutation, sliderElitism;
let valPopSize, valMutation, valElitism, valSpeed;
let headerGen, headerAlive, headerSuccess;
let hudTimer, hudBestFit, hudSuccessRate;
let statsAvgFitness, statsMaxFitness, statsTotalSuccess, statsMutationTemp;
let canvasModeIndicator;

// ==========================================
// 1. NEURAL NETWORK CLASS (ANN)
// ==========================================
class NeuralNetwork {
    constructor(inputSize, hiddenSize, outputSize) {
        this.inputSize = inputSize;
        this.hiddenSize = hiddenSize;
        this.outputSize = outputSize;

        // Weights
        this.weightsIH = []; // Input to Hidden (hiddenSize x inputSize)
        for (let i = 0; i < this.hiddenSize; i++) {
            this.weightsIH[i] = [];
            for (let j = 0; j < this.inputSize; j++) {
                this.weightsIH[i][j] = Math.random() * 2 - 1; // [-1, 1]
            }
        }

        this.weightsHO = []; // Hidden to Output (outputSize x hiddenSize)
        for (let i = 0; i < this.outputSize; i++) {
            this.weightsHO[i] = [];
            for (let j = 0; j < this.hiddenSize; j++) {
                this.weightsHO[i][j] = Math.random() * 2 - 1; // [-1, 1]
            }
        }

        // Biases
        this.biasesH = []; // Hidden layer biases
        for (let i = 0; i < this.hiddenSize; i++) {
            this.biasesH[i] = Math.random() * 2 - 1;
        }

        this.biasesO = []; // Output layer biases
        for (let i = 0; i < this.outputSize; i++) {
            this.biasesO[i] = Math.random() * 2 - 1;
        }

        // Activations cache for visualization
        this.inputActivations = new Array(inputSize).fill(0);
        this.hiddenActivations = new Array(hiddenSize).fill(0);
        this.outputActivations = new Array(outputSize).fill(0);
    }

    // Forward propagation
    predict(inputs) {
        this.inputActivations = [...inputs];

        // Input to Hidden
        for (let i = 0; i < this.hiddenSize; i++) {
            let sum = 0;
            for (let j = 0; j < this.inputSize; j++) {
                sum += inputs[j] * this.weightsIH[i][j];
            }
            sum += this.biasesH[i];
            this.hiddenActivations[i] = Math.tanh(sum); // Tanh [-1, 1]
        }

        // Hidden to Output
        for (let i = 0; i < this.outputSize; i++) {
            let sum = 0;
            for (let j = 0; j < this.hiddenSize; j++) {
                sum += this.hiddenActivations[j] * this.weightsHO[i][j];
            }
            sum += this.biasesO[i];

            // Steer (index 0) uses Tanh [-1, 1]
            // Thrust (index 1) uses Sigmoid [0, 1]
            if (i === 0) {
                this.outputActivations[i] = Math.tanh(sum);
            } else {
                this.outputActivations[i] = 1 / (1 + Math.exp(-sum)); // Sigmoid
            }
        }

        return this.outputActivations;
    }

    // Clone the network weights and biases
    clone() {
        let copy = new NeuralNetwork(this.inputSize, this.hiddenSize, this.outputSize);

        for (let i = 0; i < this.hiddenSize; i++) {
            for (let j = 0; j < this.inputSize; j++) {
                copy.weightsIH[i][j] = this.weightsIH[i][j];
            }
            copy.biasesH[i] = this.biasesH[i];
        }

        for (let i = 0; i < this.outputSize; i++) {
            for (let j = 0; j < this.hiddenSize; j++) {
                copy.weightsHO[i][j] = this.weightsHO[i][j];
            }
            copy.biasesO[i] = this.biasesO[i];
        }

        return copy;
    }

    // Box-Muller transform for Gaussian random numbers
    gaussianRandom(mean = 0, stddev = 0.1) {
        const u1 = 1.0 - Math.random();
        const u2 = Math.random();
        const randStdNormal = Math.sqrt(-2.0 * Math.log(u1)) * Math.sin(2.0 * Math.PI * u2);
        return mean + stddev * randStdNormal;
    }

    // Mutate weights and biases with Gaussian noise
    mutate(rate) {
        // Mutate Input to Hidden Weights & Biases
        for (let i = 0; i < this.hiddenSize; i++) {
            for (let j = 0; j < this.inputSize; j++) {
                if (Math.random() < rate) {
                    this.weightsIH[i][j] += this.gaussianRandom(0, 0.15);
                    // Clamp weights
                    this.weightsIH[i][j] = Math.max(-1, Math.min(1, this.weightsIH[i][j]));
                }
            }
            if (Math.random() < rate) {
                this.biasesH[i] += this.gaussianRandom(0, 0.15);
                this.biasesH[i] = Math.max(-1, Math.min(1, this.biasesH[i]));
            }
        }

        // Mutate Hidden to Output Weights & Biases
        for (let i = 0; i < this.outputSize; i++) {
            for (let j = 0; j < this.hiddenSize; j++) {
                if (Math.random() < rate) {
                    this.weightsHO[i][j] += this.gaussianRandom(0, 0.15);
                    this.weightsHO[i][j] = Math.max(-1, Math.min(1, this.weightsHO[i][j]));
                }
            }
            if (Math.random() < rate) {
                this.biasesO[i] += this.gaussianRandom(0, 0.15);
                this.biasesO[i] = Math.max(-1, Math.min(1, this.biasesO[i]));
            }
        }
    }

    // Crossover between this and a partner
    crossover(partner) {
        let child = new NeuralNetwork(this.inputSize, this.hiddenSize, this.outputSize);

        // Input to Hidden Crossover
        for (let i = 0; i < this.hiddenSize; i++) {
            for (let j = 0; j < this.inputSize; j++) {
                child.weightsIH[i][j] = Math.random() < 0.5 ? this.weightsIH[i][j] : partner.weightsIH[i][j];
            }
            child.biasesH[i] = Math.random() < 0.5 ? this.biasesH[i] : partner.biasesH[i];
        }

        // Hidden to Output Crossover
        for (let i = 0; i < this.outputSize; i++) {
            for (let j = 0; j < this.hiddenSize; j++) {
                child.weightsHO[i][j] = Math.random() < 0.5 ? this.weightsHO[i][j] : partner.weightsHO[i][j];
            }
            child.biasesO[i] = Math.random() < 0.5 ? this.biasesO[i] : partner.biasesO[i];
        }

        return child;
    }
}

// ==========================================
// 2. PARTICLE CLASS (THRUST TAIL EFFECTS)
// ==========================================
class Particle {
    constructor(x, y, vx, vy, color) {
        this.x = x;
        this.y = y;
        this.vx = vx + (Math.random() * 0.4 - 0.2);
        this.vy = vy + (Math.random() * 0.4 - 0.2);
        this.alpha = 1.0;
        this.decay = Math.random() * 0.04 + 0.02;
        this.color = color; // rgb string
        this.size = Math.random() * 2 + 1;
    }

    update() {
        this.x += this.vx;
        this.y += this.vy;
        this.alpha -= this.decay;
    }

    draw(ctx) {
        ctx.save();
        ctx.globalAlpha = this.alpha;
        ctx.fillStyle = this.color;
        ctx.beginPath();
        ctx.arc(this.x, this.y, this.size, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
    }
}

// ==========================================
// 3. DRONE CLASS
// ==========================================
class Drone {
    constructor(brain = null, id = 0) {
        this.id = id;
        this.r = DRONE_RADIUS;

        // Neuroevolution components
        this.brain = brain ? brain : new NeuralNetwork(8, 6, 2);

        // Physics state
        this.reset();

        // Sensor angles relative to drone heading: -90, -45, 0, 45, 90 degrees
        this.sensorAngles = [-Math.PI / 2, -Math.PI / 4, 0, Math.PI / 4, Math.PI / 2];
        this.sensorRanges = new Array(5).fill(MAX_RAY_DIST);

        // Metrics
        this.fitness = 0;
        this.minDistToTarget = Infinity;
        this.timeStepCount = 0;
    }

    reset() {
        this.x = START_X;
        this.y = START_Y;
        this.vx = 0;
        this.vy = 0;
        this.angle = 0; // facing right (radians)

        this.dead = false;
        this.reachedTarget = false;
        this.timeReached = Infinity;

        this.minDistToTarget = Infinity;
        this.timeStepCount = 0;
        this.particles = [];
    }

    // Dynamic obstacle collision & Raycasting sensors
    update(obstacles, target, initialDistance) {
        if (this.dead || this.reachedTarget) return;

        this.timeStepCount++;
        let distToTarget = Math.hypot(target.x - this.x, target.y - this.y);

        // Track the closest it got to the target
        if (distToTarget < this.minDistToTarget) {
            this.minDistToTarget = distToTarget;
        }

        // Target reached check
        if (distToTarget < this.r + target.r) {
            this.reachedTarget = true;
            this.timeReached = this.timeStepCount;
            // Spawn celebration particles
            spawnExplosion(this.x, this.y, 'rgba(57, 255, 14, 0.7)', 30);
            return;
        }

        // Raycasting Sensors
        for (let idx = 0; idx < this.sensorAngles.length; idx++) {
            let angleOffset = this.sensorAngles[idx];
            let rayAngle = this.angle + angleOffset;

            // Vector representation of ray start and direction
            let p0 = { x: this.x, y: this.y };
            let dir = { x: Math.cos(rayAngle), y: Math.sin(rayAngle) };

            // Find closest collision distance along this ray
            let minT = MAX_RAY_DIST;

            // Check canvas boundaries
            // Left Wall (x = 0)
            if (dir.x < 0) {
                let t = -p0.x / dir.x;
                if (t >= 0 && t < minT) minT = t;
            }
            // Right Wall (x = CANVAS_WIDTH)
            if (dir.x > 0) {
                let t = (CANVAS_WIDTH - p0.x) / dir.x;
                if (t >= 0 && t < minT) minT = t;
            }
            // Top Wall (y = 0)
            if (dir.y < 0) {
                let t = -p0.y / dir.y;
                if (t >= 0 && t < minT) minT = t;
            }
            // Bottom Wall (y = CANVAS_HEIGHT)
            if (dir.y > 0) {
                let t = (CANVAS_HEIGHT - p0.y) / dir.y;
                if (t >= 0 && t < minT) minT = t;
            }

            // Check Obstacles
            for (let obs of obstacles) {
                if (obs.type === 'circle') {
                    // Ray-Circle intersection
                    let v = { x: p0.x - obs.x, y: p0.y - obs.y };
                    let b = 2 * (dir.x * v.x + dir.y * v.y);
                    let c = (v.x * v.x + v.y * v.y) - obs.r * obs.r;
                    let discriminant = b * b - 4 * c;

                    if (discriminant >= 0) {
                        let t1 = (-b - Math.sqrt(discriminant)) / 2;
                        let t2 = (-b + Math.sqrt(discriminant)) / 2;
                        if (t1 >= 0 && t1 < minT) minT = t1;
                        else if (t2 >= 0 && t2 < minT) minT = t2;
                    }
                } else if (obs.type === 'wall') {
                    // Ray-Line segment intersection
                    let t = getLineIntersection(
                        p0.x, p0.y, p0.x + dir.x * MAX_RAY_DIST, p0.y + dir.y * MAX_RAY_DIST,
                        obs.x1, obs.y1, obs.x2, obs.y2
                    );
                    if (t !== null && t >= 0 && t < 1) {
                        let hitDist = t * MAX_RAY_DIST;
                        if (hitDist < minT) minT = hitDist;
                    }
                }
            }

            this.sensorRanges[idx] = minT;
        }

        // Calculate angle to target relative to drone heading
        let targetAngle = Math.atan2(target.y - this.y, target.x - this.x);
        let angleDiff = targetAngle - this.angle;
        while (angleDiff < -Math.PI) angleDiff += Math.PI * 2;
        while (angleDiff > Math.PI) angleDiff -= Math.PI * 2;

        // Neural network inputs assembly:
        // 5 normalized sensor readings (0 to 1, where 1 is free path, 0 is wall hit)
        // sin and cos of difference angle to target
        // normalized distance to target
        let inputs = [];
        for (let s of this.sensorRanges) {
            inputs.push(s / MAX_RAY_DIST); // 0..1
        }
        inputs.push(Math.sin(angleDiff)); // -1..1
        inputs.push(Math.cos(angleDiff)); // -1..1

        let normalizedDist = 1 / (1 + distToTarget * 0.003); // decaying scale
        inputs.push(normalizedDist); // 0..1

        // Predict controls
        let outputs = this.brain.predict(inputs);
        let steer = outputs[0];  // -1 (left) to 1 (right)
        let thrust = outputs[1]; // 0 (none) to 1 (full thrust)

        // Apply outputs to steering and propulsion physics
        this.angle += steer * 0.075; // turn rate

        // Acceleration
        this.vx += Math.cos(this.angle) * thrust * 0.22;
        this.vy += Math.sin(this.angle) * thrust * 0.22;

        // Drag friction
        this.vx *= 0.94;
        this.vy *= 0.94;

        // Update positions
        this.x += this.vx;
        this.y += this.vy;

        // Spawn particles behind the drone when thrusting
        if (thrust > 0.2 && Math.random() < 0.4) {
            let tailX = this.x - Math.cos(this.angle) * this.r;
            let tailY = this.y - Math.sin(this.angle) * this.r;
            let pVx = -Math.cos(this.angle) * 1.5;
            let pVy = -Math.sin(this.angle) * 1.5;

            let color = `rgba(0, 240, 255, ${0.4 + Math.random() * 0.4})`; // blue glow
            this.particles.push(new Particle(tailX, tailY, pVx, pVy, color));
        }

        // Particle dynamics update
        for (let p of this.particles) {
            p.update();
        }
        this.particles = this.particles.filter(p => p.alpha > 0);

        // Crash conditions detection
        let crashed = false;

        // 1. Boundary crash check
        if (this.x < this.r || this.x > CANVAS_WIDTH - this.r ||
            this.y < this.r || this.y > CANVAS_HEIGHT - this.r) {
            crashed = true;
        }

        // 2. Obstacle collision check
        if (!crashed) {
            for (let obs of obstacles) {
                if (obs.type === 'circle') {
                    let d = Math.hypot(this.x - obs.x, this.y - obs.y);
                    if (d < this.r + obs.r) {
                        crashed = true;
                        break;
                    }
                } else if (obs.type === 'wall') {
                    let d = getDistanceToSegment(this.x, this.y, obs.x1, obs.y1, obs.x2, obs.y2);
                    if (d < this.r) {
                        crashed = true;
                        break;
                    }
                }
            }
        }

        if (crashed) {
            this.dead = true;
            // Spawn explosion particles
            spawnExplosion(this.x, this.y, 'rgba(255, 56, 56, 0.65)', 15);
        }
    }

    calculateFitness(initialDistance) {
        if (this.reachedTarget) {
            // Speed reward: finish as fast as possible
            // Survival time: up to 1800 steps (30 seconds)
            // Reaching target gives huge reward plus bonus for remaining time
            let droneFramesRemaining = (timeLimit * 60) - this.timeReached;
            let speedBonus = Math.max(0, droneFramesRemaining * 0.25);
            this.fitness = 3000 + speedBonus;
        } else {
            // How close did it get to the target?
            // Range: [0, 1000] based on closest distance approach
            let closeRatio = 1 - (this.minDistToTarget / initialDistance);
            closeRatio = Math.max(0, closeRatio); // prevent negative values

            // Add a minor survival bonus to prevent drones from crashing immediately on purpose
            let survivalReward = this.timeStepCount * 0.05;

            this.fitness = closeRatio * 1000 + survivalReward;
        }

        this.fitness = Math.max(0.1, this.fitness); // avoid zero
        return this.fitness;
    }

    draw(ctx, isSelected) {
        // Draw trailing particles
        for (let p of this.particles) {
            p.draw(ctx);
        }

        if (this.dead) return; // Don't draw physical body if dead

        ctx.save();
        ctx.translate(this.x, this.y);
        ctx.rotate(this.angle);

        // Highlight selected/best drone
        if (isSelected) {
            ctx.shadowBlur = 10;
            ctx.shadowColor = isSelected === 'best' ? '#ff007f' : '#39ff14'; // magenta for best, green for custom
        }

        // Draw Drone Body (Modern futuristic spaceship shape)
        ctx.beginPath();
        // Nose
        ctx.moveTo(this.r * 1.5, 0);
        // Back left wing
        ctx.lineTo(-this.r, -this.r * 0.9);
        // Inner engine nozzle indent
        ctx.lineTo(-this.r * 0.5, 0);
        // Back right wing
        ctx.lineTo(-this.r, this.r * 0.9);
        ctx.closePath();

        // Colors
        if (isSelected === 'best') {
            ctx.fillStyle = 'rgba(255, 0, 127, 0.45)';
            ctx.strokeStyle = '#ff007f';
        } else if (isSelected === 'custom') {
            ctx.fillStyle = 'rgba(57, 255, 20, 0.45)';
            ctx.strokeStyle = '#39ff14';
        } else {
            ctx.fillStyle = 'rgba(0, 240, 255, 0.15)';
            ctx.strokeStyle = 'rgba(0, 240, 255, 0.7)';
        }

        ctx.lineWidth = 2;
        ctx.fill();
        ctx.stroke();

        // Draw Engine core glow
        ctx.beginPath();
        ctx.arc(-this.r * 0.3, 0, 3, 0, Math.PI * 2);
        ctx.fillStyle = isSelected === 'best' ? '#ff007f' : '#00f0ff';
        ctx.fill();

        ctx.restore();
    }

    drawSensors(ctx) {
        if (this.dead || this.reachedTarget) return;

        // Draw ray lines
        ctx.save();
        ctx.lineWidth = 1;

        for (let idx = 0; idx < this.sensorAngles.length; idx++) {
            let angleOffset = this.sensorAngles[idx];
            let rayAngle = this.angle + angleOffset;
            let dist = this.sensorRanges[idx];

            let endX = this.x + Math.cos(rayAngle) * dist;
            let endY = this.y + Math.sin(rayAngle) * dist;

            // Gradient color of sensor based on distance (Red when close, Green when far)
            let ratio = dist / MAX_RAY_DIST;
            let r = Math.floor((1 - ratio) * 255);
            let g = Math.floor(ratio * 255);
            ctx.strokeStyle = `rgba(${r}, ${g}, 100, 0.4)`;
            ctx.fillStyle = `rgba(${r}, ${g}, 100, 0.75)`;

            // Line
            ctx.beginPath();
            ctx.moveTo(this.x, this.y);
            ctx.lineTo(endX, endY);
            ctx.stroke();

            // End impact point
            if (dist < MAX_RAY_DIST) {
                ctx.beginPath();
                ctx.arc(endX, endY, 3, 0, Math.PI * 2);
                ctx.fill();
            }
        }
        ctx.restore();
    }
}

// ==========================================
// 4. INTERSECTION HELPER FUNCTIONS
// ==========================================

// Line-line intersection helper
// Returns parameter t [0, 1] along line 1, or null if no intersection
function getLineIntersection(x1, y1, x2, y2, x3, y3, x4, y4) {
    let den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);
    if (den === 0) return null;

    let t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den;
    let u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / den;

    if (t >= 0 && t <= 1 && u >= 0 && u <= 1) {
        return t;
    }
    return null;
}

// Shortest distance from point (px, py) to line segment (x1, y1)-(x2, y2)
function getDistanceToSegment(px, py, x1, y1, x2, y2) {
    let dx = x2 - x1;
    let dy = y2 - y1;
    let lenSq = dx * dx + dy * dy;

    if (lenSq === 0) return Math.hypot(px - x1, py - y1);

    // Projection factor t clamped between 0 and 1
    let t = ((px - x1) * dx + (py - y1) * dy) / lenSq;
    t = Math.max(0, Math.min(1, t));

    let projX = x1 + t * dx;
    let projY = y1 + t * dy;

    return Math.hypot(px - projX, py - projY);
}

// Explosion particle spawner
function spawnExplosion(x, y, color, count) {
    for (let i = 0; i < count; i++) {
        let angle = Math.random() * Math.PI * 2;
        let speed = Math.random() * 3 + 0.5;
        let vx = Math.cos(angle) * speed;
        let vy = Math.sin(angle) * speed;
        explosionParticles.push(new Particle(x, y, vx, vy, color));
    }
}

// ==========================================
// 5. GENETIC ALGORITHM CONTROLLER
// ==========================================
class GeneticAlgorithm {
    constructor() {
        this.maxFitnessHistory = [];
        this.avgFitnessHistory = [];
        this.genHistory = [];
    }

    evolve() {
        // 1. Calculate fitness for all active/dead drones
        let allDrones = [...drones, ...deadDrones];

        let totalFitness = 0;
        let maxFitness = 0;
        let bestDrone = null;
        let successCount = 0;

        for (let d of allDrones) {
            let fit = d.calculateFitness(initialDistance);
            totalFitness += fit;

            if (fit > maxFitness) {
                maxFitness = fit;
                bestDrone = d;
            }

            if (d.reachedTarget) {
                successCount++;
                totalSuccessCount++;
            }
        }

        let avgFitness = totalFitness / allDrones.length;

        // Save history & update records
        this.maxFitnessHistory.push(maxFitness);
        this.avgFitnessHistory.push(avgFitness);
        this.genHistory.push(currentGen);

        if (maxFitness > allTimeBestFitness) {
            allTimeBestFitness = maxFitness;
        }

        // UI Updates
        statsAvgFitness.innerText = avgFitness.toFixed(1);
        statsMaxFitness.innerText = allTimeBestFitness.toFixed(1);
        statsTotalSuccess.innerText = totalSuccessCount;

        // Update charts
        updateEvolutionChart(this.genHistory, this.maxFitnessHistory, this.avgFitnessHistory);

        // 2. Selection & Breeding (Mating pool generation)
        let newDrones = [];

        // ELITISME: Preserve top performers
        allDrones.sort((a, b) => b.fitness - a.fitness);
        let eliteCount = Math.round(populationSize * (elitismPercent / 100));

        // Make sure we have at least 1 elite if requested
        if (elitismPercent > 0 && eliteCount === 0) eliteCount = 1;

        for (let i = 0; i < eliteCount; i++) {
            let eliteBrain = allDrones[i].brain.clone();
            newDrones.push(new Drone(eliteBrain, i));
        }

        // Breed remaining spots
        for (let i = eliteCount; i < populationSize; i++) {
            // Tournament selection for parents
            let parentA = this.tournamentSelect(allDrones, 4);
            let parentB = this.tournamentSelect(allDrones, 4);

            // Crossover
            let childBrain = parentA.brain.crossover(parentB.brain);

            // Mutation
            childBrain.mutate(mutationRate);

            newDrones.push(new Drone(childBrain, i));
        }

        // Transition population
        drones = newDrones;
        deadDrones = [];
        framesRemaining = timeLimit * 60;
        currentGen++;

        // Default select the elite (best) drone for network diagram
        selectedDrone = drones[0];

        // Update indicators
        headerGen.innerText = currentGen;
    }

    // Tournament Selection
    tournamentSelect(pool, tournamentSize) {
        let contestants = [];
        for (let i = 0; i < tournamentSize; i++) {
            let randIdx = Math.floor(Math.random() * pool.length);
            contestants.push(pool[randIdx]);
        }

        // Find best fitness
        contestants.sort((a, b) => b.fitness - a.fitness);
        return contestants[0];
    }
}

const ga = new GeneticAlgorithm();

// ==========================================
// 6. DRAWING PRESETS & WORLD LAYOUT
// ==========================================
function loadPreset(presetName) {
    obstacles = [];

    // Set boundaries as default permanent obstacles for drawing sensors (but boundaries aren't stored in obstacles array to prevent cluttering render, they are processed natively in raycasting)

    if (presetName === 'maze') {
        // Traditional labyrinth challenge
        obstacles.push({ type: 'wall', x1: 220, y1: 0, x2: 220, y2: 360 });
        obstacles.push({ type: 'wall', x1: 440, y1: 160, x2: 440, y2: 520 });
        obstacles.push({ type: 'wall', x1: 640, y1: 0, x2: 640, y2: 360 });
        obstacles.push({ type: 'circle', x: 330, y: 440, r: 40 });
        obstacles.push({ type: 'circle', x: 540, y: 80, r: 45 });
    }
    else if (presetName === 'zigzag') {
        // Vertical offset gates
        obstacles.push({ type: 'wall', x1: 260, y1: 0, x2: 260, y2: 370 });
        obstacles.push({ type: 'wall', x1: 520, y1: 150, x2: 520, y2: 520 });
        // Tiny blockades
        obstacles.push({ type: 'circle', x: 390, y: 260, r: 25 });
    }
    else if (presetName === 'ring') {
        // Giant spatial ring barriers
        obstacles.push({ type: 'circle', x: 400, y: 110, r: 70 });
        obstacles.push({ type: 'circle', x: 400, y: 410, r: 70 });
        obstacles.push({ type: 'circle', x: 400, y: 260, r: 35 });
        // Side blockades
        obstacles.push({ type: 'wall', x1: 220, y1: 180, x2: 280, y2: 340 });
        obstacles.push({ type: 'wall', x1: 580, y1: 180, x2: 520, y2: 340 });
    }

    // Recalculate distance metric
    initialDistance = Math.hypot(target.x - START_X, target.y - START_Y);
}

// ==========================================
// 7. CHART.JS EVOLUTION PROGRESS LINE GRAPH
// ==========================================
function initChart() {
    if (typeof Chart === 'undefined') {
        console.warn("Chart.js is not loaded. Evolution chart is disabled.");
        return;
    }
    const ctx = document.getElementById('evolution-chart').getContext('2d');
    chart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [
                {
                    label: 'Max Fitness',
                    data: [],
                    borderColor: '#ff007f',
                    backgroundColor: 'rgba(255, 0, 127, 0.08)',
                    borderWidth: 2,
                    fill: true,
                    tension: 0.3,
                    pointRadius: 2,
                    pointHoverRadius: 4
                },
                {
                    label: 'Avg Fitness',
                    data: [],
                    borderColor: '#00f0ff',
                    backgroundColor: 'rgba(0, 240, 255, 0.05)',
                    borderWidth: 2,
                    fill: true,
                    tension: 0.3,
                    pointRadius: 2,
                    pointHoverRadius: 4
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    display: true,
                    labels: {
                        color: '#718096',
                        font: { family: 'Rajdhani', size: 11, weight: 'bold' }
                    }
                },
                tooltip: {
                    mode: 'index',
                    intersect: false
                }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.03)' },
                    ticks: { color: '#718096', font: { family: 'Share Tech Mono' }, maxTicksLimit: 10 }
                },
                y: {
                    grid: { color: 'rgba(255, 255, 255, 0.03)' },
                    ticks: { color: '#718096', font: { family: 'Share Tech Mono' } }
                }
            }
        }
    });
}

function updateEvolutionChart(labels, maxFit, avgFit) {
    if (!chart) return;
    chart.data.labels = labels;
    chart.data.datasets[0].data = maxFit;
    chart.data.datasets[1].data = avgFit;
    chart.update('none'); // Quick update without full animation rebuild
}

// ==========================================
// 8. NEURAL NETWORK VISUALIZER DRAWING
// ==========================================
function drawNeuralNetwork(brain) {
    if (!brain) return;

    annCtx.clearRect(0, 0, annCanvas.width, annCanvas.height);

    const inputCount = brain.inputSize;
    const hiddenCount = brain.hiddenSize;
    const outputCount = brain.outputSize;

    // Define layouts
    const xInput = 55;
    const xHidden = 180;
    const xOutput = 305;

    // Y spacing math
    const inputNodesY = [];
    const hiddenNodesY = [];
    const outputNodesY = [];

    const inputSpacing = 26;
    const startInputY = (annCanvas.height - (inputCount - 1) * inputSpacing) / 2;
    for (let i = 0; i < inputCount; i++) {
        inputNodesY.push(startInputY + i * inputSpacing);
    }

    const hiddenSpacing = 32;
    const startHiddenY = (annCanvas.height - (hiddenCount - 1) * hiddenSpacing) / 2;
    for (let i = 0; i < hiddenCount; i++) {
        hiddenNodesY.push(startHiddenY + i * hiddenSpacing);
    }

    const outputSpacing = 70;
    const startOutputY = (annCanvas.height - (outputCount - 1) * outputSpacing) / 2;
    for (let i = 0; i < outputCount; i++) {
        outputNodesY.push(startOutputY + i * outputSpacing);
    }

    // DRAW CONNECTIONS
    // 1. Input to Hidden
    for (let h = 0; h < hiddenCount; h++) {
        for (let inp = 0; inp < inputCount; inp++) {
            let weight = brain.weightsIH[h][inp];
            let thickness = Math.abs(weight) * 2.5;

            // Neon colors: Cyan for positive weights, Magenta for negative weights
            let r = weight > 0 ? 0 : 255;
            let g = weight > 0 ? 240 : 0;
            let b = weight > 0 ? 255 : 127;

            // Softening connections transparency based on weight value
            let alpha = Math.min(0.9, Math.abs(weight) * 0.7);

            annCtx.beginPath();
            annCtx.moveTo(xInput, inputNodesY[inp]);
            annCtx.lineTo(xHidden, hiddenNodesY[h]);
            annCtx.lineWidth = thickness;
            annCtx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${alpha})`;
            annCtx.stroke();
        }
    }

    // 2. Hidden to Output
    for (let out = 0; out < outputCount; out++) {
        for (let h = 0; h < hiddenCount; h++) {
            let weight = brain.weightsHO[out][h];
            let thickness = Math.abs(weight) * 2.5;

            let r = weight > 0 ? 0 : 255;
            let g = weight > 0 ? 240 : 0;
            let b = weight > 0 ? 255 : 127;

            let alpha = Math.min(0.9, Math.abs(weight) * 0.7);

            annCtx.beginPath();
            annCtx.moveTo(xHidden, hiddenNodesY[h]);
            annCtx.lineTo(xOutput, outputNodesY[out]);
            annCtx.lineWidth = thickness;
            annCtx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${alpha})`;
            annCtx.stroke();
        }
    }

    // DRAW NODES
    const nodeRadius = 8;

    // Helper: Draw single node with glow based on activation state
    const drawNode = (x, y, activation, isInputOutput = false, isOutput = false) => {
        annCtx.save();

        // Base dark circle
        annCtx.beginPath();
        annCtx.arc(x, y, nodeRadius, 0, Math.PI * 2);
        annCtx.fillStyle = '#171923';
        annCtx.strokeStyle = 'rgba(255, 255, 255, 0.15)';
        annCtx.lineWidth = 1.5;
        annCtx.fill();
        annCtx.stroke();

        // Activation value determines glow
        // Tanh limits: [-1, 1], Sigmoid limits: [0, 1]
        let glowColor = activation >= 0 ? 'rgba(0, 240, 255, ' : 'rgba(255, 0, 127, ';
        let absAct = Math.min(1, Math.abs(activation));

        if (absAct > 0.05) {
            annCtx.shadowBlur = 6 * absAct;
            annCtx.shadowColor = activation >= 0 ? '#00f0ff' : '#ff007f';

            annCtx.beginPath();
            annCtx.arc(x, y, nodeRadius * 0.75 * absAct, 0, Math.PI * 2);
            annCtx.fillStyle = glowColor + '0.85)';
            annCtx.fill();
        }
        annCtx.restore();
    };

    // Draw Input Nodes & Labels
    const inputLabels = ["S.L", "S.FL", "S.F", "S.FR", "S.R", "T.Sin", "T.Cos", "T.Dist"];
    for (let i = 0; i < inputCount; i++) {
        let val = brain.inputActivations[i];
        drawNode(xInput, inputNodesY[i], val);

        // Label (left side)
        annCtx.fillStyle = '#718096';
        annCtx.font = '10px Share Tech Mono';
        annCtx.textAlign = 'right';
        annCtx.fillText(inputLabels[i], xInput - 15, inputNodesY[i] + 3);
    }

    // Draw Hidden Nodes
    for (let h = 0; h < hiddenCount; h++) {
        let val = brain.hiddenActivations[h];
        drawNode(xHidden, hiddenNodesY[h], val);
    }

    // Draw Output Nodes & Labels
    const outputLabels = ["STEER", "THRUST"];
    for (let o = 0; o < outputCount; o++) {
        let val = brain.outputActivations[o];

        // In sigmoid outputs, we shift representation for visual cues
        // Output 1 is Tanh steer ([-1, 1])
        // Output 2 is Sigmoid thrust ([0, 1])
        let drawingVal = (o === 0) ? val : (val * 2 - 1);
        drawNode(xOutput, outputNodesY[o], drawingVal);

        // Label (right side)
        annCtx.fillStyle = '#718096';
        annCtx.font = '10px Share Tech Mono';
        annCtx.textAlign = 'left';
        annCtx.fillText(outputLabels[o], xOutput + 15, outputNodesY[o] + 3);
    }
}

// ==========================================
// 9. CORE RENDERING ENGINE & SIM LOOP
// ==========================================
function updateSimulation() {
    if (isPaused) return;

    // Run multiple update steps per frame if speed slider > 1x
    for (let step = 0; step < simSpeed; step++) {

        // 1. Update active drones
        let allDead = true;
        for (let d of drones) {
            if (!d.dead && !d.reachedTarget) {
                d.update(obstacles, target, initialDistance);
                allDead = false;
            }
        }

        // 2. Update global explosion particles
        for (let p of explosionParticles) {
            p.update();
        }
        explosionParticles = explosionParticles.filter(p => p.alpha > 0);

        // 3. Countdown timer
        framesRemaining--;
        if (framesRemaining <= 0 || allDead) {
            // Evolve to next generation!
            ga.evolve();
            break;
        }
    }
}

function drawSimulation() {
    // Background clearing
    simCtx.fillStyle = '#020306';
    simCtx.fillRect(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT);

    // Draw Grid Lines (Sci-fi mapping HUD layout)
    simCtx.strokeStyle = 'rgba(0, 240, 255, 0.025)';
    simCtx.lineWidth = 1;
    const gridSpacing = 40;
    for (let x = 0; x < CANVAS_WIDTH; x += gridSpacing) {
        simCtx.beginPath();
        simCtx.moveTo(x, 0);
        simCtx.lineTo(x, CANVAS_HEIGHT);
        simCtx.stroke();
    }
    for (let y = 0; y < CANVAS_HEIGHT; y += gridSpacing) {
        simCtx.beginPath();
        simCtx.moveTo(0, y);
        simCtx.lineTo(CANVAS_WIDTH, y);
        simCtx.stroke();
    }

    // DRAW DRAG PREVIEW (CIRCLE OR WALL) IF DRAWING ACTIVE
    if (isDrawing) {
        simCtx.save();
        simCtx.lineWidth = 2;
        if (currentTool === 'circle') {
            let r = Math.hypot(dragEndX - dragStartX, dragEndY - dragStartY);
            simCtx.strokeStyle = 'rgba(255, 0, 127, 0.5)';
            simCtx.fillStyle = 'rgba(255, 0, 127, 0.15)';
            simCtx.beginPath();
            simCtx.arc(dragStartX, dragStartY, r, 0, Math.PI * 2);
            ctxGlow(simCtx, '#ff007f', 10);
            simCtx.fill();
            simCtx.stroke();
        } else if (currentTool === 'wall') {
            simCtx.strokeStyle = 'rgba(255, 0, 127, 0.7)';
            simCtx.beginPath();
            simCtx.moveTo(dragStartX, dragStartY);
            simCtx.lineTo(dragEndX, dragEndY);
            ctxGlow(simCtx, '#ff007f', 10);
            simCtx.stroke();
        }
        simCtx.restore();
    }

    // DRAW TARGET AREA
    simCtx.save();
    let pulse = 2 * Math.sin(Date.now() * 0.007);

    // Outer dashed target tracking ring
    simCtx.strokeStyle = 'rgba(57, 255, 20, 0.4)';
    simCtx.lineWidth = 1.5;
    simCtx.setLineDash([4, 4]);
    simCtx.beginPath();
    simCtx.arc(target.x, target.y, target.r + 6 + pulse, 0, Math.PI * 2);
    simCtx.stroke();

    // Solid inner target core
    simCtx.setLineDash([]);
    simCtx.strokeStyle = '#39ff14';
    simCtx.fillStyle = 'rgba(57, 255, 20, 0.15)';
    simCtx.lineWidth = 2;
    simCtx.beginPath();
    simCtx.arc(target.x, target.y, target.r, 0, Math.PI * 2);
    ctxGlow(simCtx, '#39ff14', 12);
    simCtx.fill();
    simCtx.stroke();

    // Crosshairs
    simCtx.strokeStyle = '#39ff14';
    simCtx.beginPath();
    simCtx.moveTo(target.x - target.r * 1.4, target.y);
    simCtx.lineTo(target.x + target.r * 1.4, target.y);
    simCtx.moveTo(target.x, target.y - target.r * 1.4);
    simCtx.lineTo(target.x, target.y + target.r * 1.4);
    simCtx.lineWidth = 1;
    simCtx.stroke();
    simCtx.restore();

    // DRAW OBSTACLES
    for (let obs of obstacles) {
        simCtx.save();
        if (obs.type === 'circle') {
            simCtx.fillStyle = 'rgba(255, 0, 127, 0.08)';
            simCtx.strokeStyle = 'rgba(255, 0, 127, 0.8)';
            simCtx.lineWidth = 2.5;
            simCtx.beginPath();
            simCtx.arc(obs.x, obs.y, obs.r, 0, Math.PI * 2);
            ctxGlow(simCtx, '#ff007f', 8);
            simCtx.fill();
            simCtx.stroke();
        } else if (obs.type === 'wall') {
            simCtx.strokeStyle = 'rgba(255, 0, 127, 0.95)';
            simCtx.lineWidth = 3.5;
            simCtx.beginPath();
            simCtx.moveTo(obs.x1, obs.y1);
            simCtx.lineTo(obs.x2, obs.y2);
            ctxGlow(simCtx, '#ff007f', 8);
            simCtx.stroke();
        }
        simCtx.restore();
    }

    // DRAW DRONES

    // Find current best living drone to highlight sensors if user hasn't selected one
    let activeBest = null;
    let maxFit = -1;

    for (let d of drones) {
        if (!d.dead && !d.reachedTarget) {
            d.draw(simCtx, false);

            // Calculate real-time temporary fitness to see who is leading
            let score = 1 - (d.minDistToTarget / initialDistance);
            if (score > maxFit) {
                maxFit = score;
                activeBest = d;
            }
        }
    }

    // Draw dead drones bodies in faint mode or explosion trails
    for (let d of deadDrones) {
        d.draw(simCtx, false);
    }

    // Draw explosion effects
    for (let p of explosionParticles) {
        p.draw(simCtx);
    }

    // Identify which drone is currently selected for sensors & network visualization
    let primarySelected = null;
    let selectionType = 'best'; // 'best' or 'custom'

    // If locked selected drone is still alive, focus on it
    if (selectedDrone && !selectedDrone.dead) {
        primarySelected = selectedDrone;
        selectionType = selectedDrone === activeBest ? 'best' : 'custom';
    } else if (activeBest) {
        // Fallback to active leader
        primarySelected = activeBest;
        selectionType = 'best';
    }

    // Draw highlight on primary selected drone (sensor rays and glow)
    if (primarySelected) {
        primarySelected.drawSensors(simCtx);
        primarySelected.draw(simCtx, selectionType);

        // Visual locking ring
        simCtx.strokeStyle = selectionType === 'best' ? 'rgba(255, 0, 127, 0.4)' : 'rgba(57, 255, 20, 0.4)';
        simCtx.lineWidth = 1;
        simCtx.setLineDash([2, 2]);
        simCtx.beginPath();
        simCtx.arc(primarySelected.x, primarySelected.y, primarySelected.r + 10, 0, Math.PI * 2);
        simCtx.stroke();
        simCtx.setLineDash([]);

        // Bind to Neural Network visualizer
        drawNeuralNetwork(primarySelected.brain);
        document.getElementById('selected-drone-id').innerText =
            selectionType === 'best' ? `BEST (ID #${primarySelected.id})` : `LOCKED (ID #${primarySelected.id})`;
    } else {
        // Clear brain visualizer if no drone exists
        annCtx.clearRect(0, 0, annCanvas.width, annCanvas.height);
        document.getElementById('selected-drone-id').innerText = "NONE";
    }

    // UPDATE UI COUNTERS
    let aliveCount = drones.filter(d => !d.dead && !d.reachedTarget).length;
    let reachedCount = drones.filter(d => d.reachedTarget).length;
    headerAlive.innerText = `${aliveCount}/${populationSize}`;
    headerSuccess.innerText = reachedCount;

    // HUD values
    let secondsLeft = Math.max(0, framesRemaining / 60);
    hudTimer.innerText = `${secondsLeft.toFixed(1)}s`;

    let genBest = 0;
    if (primarySelected) {
        genBest = primarySelected.calculateFitness(initialDistance);
    }
    hudBestFit.innerText = genBest.toFixed(2);

    let rate = Math.round((reachedCount / populationSize) * 100);
    hudSuccessRate.innerText = `${rate}%`;
}

// Canvas utility for neon glows
function ctxGlow(ctx, color, blur) {
    ctx.shadowColor = color;
    ctx.shadowBlur = blur;
}

// Master tick timer
function tick() {
    updateSimulation();
    drawSimulation();
    requestAnimationFrame(tick);
}

// ==========================================
// 10. SETUP & INTERACTIVE BINDINGS
// ==========================================

// Initialize population
function setupPopulation() {
    drones = [];
    deadDrones = [];
    explosionParticles = [];

    for (let i = 0; i < populationSize; i++) {
        drones.push(new Drone(null, i));
    }

    framesRemaining = timeLimit * 60;
    initialDistance = Math.hypot(target.x - START_X, target.y - START_Y);

    selectedDrone = drones[0];
}

// Main initializer
window.addEventListener('DOMContentLoaded', () => {
    // 1. Gather DOM Elements
    simCanvas = document.getElementById('sim-canvas');
    simCtx = simCanvas.getContext('2d');
    annCanvas = document.getElementById('ann-canvas');
    annCtx = annCanvas.getContext('2d');

    btnPlayPause = document.getElementById('btn-play-pause');
    btnNextGen = document.getElementById('btn-next-gen');
    btnReset = document.getElementById('btn-reset');

    sliderPopSize = document.getElementById('slider-pop-size');
    sliderMutation = document.getElementById('slider-mutation');
    sliderElitism = document.getElementById('slider-elitism');

    valPopSize = document.getElementById('val-pop-size');
    valMutation = document.getElementById('val-mutation');
    valElitism = document.getElementById('val-elitism');
    valSpeed = document.getElementById('val-speed');

    headerGen = document.getElementById('header-gen');
    headerAlive = document.getElementById('header-alive');
    headerSuccess = document.getElementById('header-success');

    hudTimer = document.getElementById('hud-timer');
    hudBestFit = document.getElementById('hud-best-fit');
    hudSuccessRate = document.getElementById('hud-success-rate');

    statsAvgFitness = document.getElementById('stats-avg-fitness');
    statsMaxFitness = document.getElementById('stats-max-fitness');
    statsTotalSuccess = document.getElementById('stats-total-success');
    statsMutationTemp = document.getElementById('stats-mutation-temp');
    canvasModeIndicator = document.getElementById('canvas-mode-indicator');

    // 2. Play / Pause Control
    btnPlayPause.addEventListener('click', togglePause);

    // Keyboard Space shortcut
    window.addEventListener('keydown', (e) => {
        if (e.code === 'Space') {
            e.preventDefault();
            togglePause();
        }
    });

    // Next Gen Skip
    btnNextGen.addEventListener('click', () => {
        ga.evolve();
    });

    // Reset Simulation
    btnReset.addEventListener('click', () => {
        currentGen = 1;
        allTimeBestFitness = 0;
        totalSuccessCount = 0;
        headerGen.innerText = 1;
        statsAvgFitness.innerText = '-';
        statsMaxFitness.innerText = '-';
        statsTotalSuccess.innerText = '0';

        ga.maxFitnessHistory = [];
        ga.avgFitnessHistory = [];
        ga.genHistory = [];

        if (chart) {
            chart.data.labels = [];
            chart.data.datasets[0].data = [];
            chart.data.datasets[1].data = [];
            chart.update();
        }

        setupPopulation();
    });

    // Speed Controls
    document.querySelectorAll('.btn-speed').forEach(btn => {
        btn.addEventListener('click', (e) => {
            document.querySelectorAll('.btn-speed').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            simSpeed = parseInt(btn.dataset.speed);
            valSpeed.innerText = `${simSpeed}x`;
        });
    });

    // Hyperparameter Listeners
    sliderPopSize.addEventListener('input', (e) => {
        populationSize = parseInt(e.target.value);
        valPopSize.innerText = populationSize;
    });

    sliderMutation.addEventListener('input', (e) => {
        let val = parseInt(e.target.value);
        mutationRate = val / 100;
        valMutation.innerText = `${val}%`;
        statsMutationTemp.innerText = `${val}%`;
    });

    sliderElitism.addEventListener('input', (e) => {
        elitismPercent = parseInt(e.target.value);
        valElitism.innerText = `${elitismPercent}%`;
    });

    // Obstacle Presets Click
    document.querySelectorAll('.btn-preset').forEach(btn => {
        btn.addEventListener('click', (e) => {
            document.querySelectorAll('.btn-preset').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            loadPreset(btn.dataset.preset);

            // Reset simulation metrics for the new preset map
            currentGen = 1;
            allTimeBestFitness = 0;
            headerGen.innerText = 1;
            statsAvgFitness.innerText = '-';
            statsMaxFitness.innerText = '-';

            ga.maxFitnessHistory = [];
            ga.avgFitnessHistory = [];
            ga.genHistory = [];

            if (chart) {
                chart.data.labels = [];
                chart.data.datasets[0].data = [];
                chart.data.datasets[1].data = [];
                chart.update();
            }

            setupPopulation();
        });
    });

    // Drawing Tools Editor bindings
    document.querySelectorAll('.btn-tool').forEach(btn => {
        btn.addEventListener('click', (e) => {
            if (btn.id === 'btn-clear-obstacles') return;

            document.querySelectorAll('.btn-tool').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            currentTool = btn.dataset.tool;

            // Update sub-header indicator
            let label = "Menggambar Rintangan Bulat";
            if (currentTool === 'wall') label = "Menggambar Rintangan Garis";
            if (currentTool === 'target') label = "Pindahkan Target";
            canvasModeIndicator.innerHTML = `Mode: <span class="text-cyan font-mono">${label}</span>`;
        });
    });

    // Clear Obstacles button
    document.getElementById('btn-clear-obstacles').addEventListener('click', () => {
        obstacles = [];
        document.querySelectorAll('.btn-preset').forEach(b => b.classList.remove('active'));
        document.querySelector('.btn-preset[data-preset="empty"]').classList.add('active');
    });

    // Canvas Interactive Drawing Event Handlers
    simCanvas.addEventListener('mousedown', (e) => {
        const rect = simCanvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;

        // If clicking on an existing obstacle, we erase it (Left click erasure or shift-click support is cool, but a simple hit-test erase is best)
        if (e.button === 0) { // left click
            // Try selecting a drone manually
            let clickedDrone = null;
            for (let d of drones) {
                if (!d.dead && Math.hypot(d.x - mx, d.y - my) < d.r * 2.5) {
                    clickedDrone = d;
                    break;
                }
            }

            if (clickedDrone) {
                selectedDrone = clickedDrone;
                return;
            }

            // Eraser detection if clicking near existing obstacle
            let obstacleRemoved = false;
            for (let i = obstacles.length - 1; i >= 0; i--) {
                let obs = obstacles[i];
                if (obs.type === 'circle') {
                    if (Math.hypot(obs.x - mx, obs.y - my) < obs.r) {
                        obstacles.splice(i, 1);
                        obstacleRemoved = true;
                        break;
                    }
                } else if (obs.type === 'wall') {
                    let d = getDistanceToSegment(mx, my, obs.x1, obs.y1, obs.x2, obs.y2);
                    if (d < 10) {
                        obstacles.splice(i, 1);
                        obstacleRemoved = true;
                        break;
                    }
                }
            }

            if (obstacleRemoved) return; // don't draw anything

            // Drag actions setup
            if (currentTool === 'target') {
                if (Math.hypot(target.x - mx, target.y - my) < target.r * 1.5) {
                    isDraggingTarget = true;
                } else {
                    // Instantly relocate target
                    target.x = mx;
                    target.y = my;
                    initialDistance = Math.hypot(target.x - START_X, target.y - START_Y);
                    isDraggingTarget = true;
                }
            } else {
                isDrawing = true;
                dragStartX = mx;
                dragStartY = my;
                dragEndX = mx;
                dragEndY = my;
            }
        }
    });

    simCanvas.addEventListener('mousemove', (e) => {
        const rect = simCanvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;

        if (isDraggingTarget) {
            target.x = mx;
            target.y = my;
            initialDistance = Math.hypot(target.x - START_X, target.y - START_Y);
        } else if (isDrawing) {
            dragEndX = mx;
            dragEndY = my;
        }
    });

    window.addEventListener('mouseup', () => {
        isDraggingTarget = false;
        if (isDrawing) {
            isDrawing = false;

            // Commit drawn elements to obstacle stack
            if (currentTool === 'circle') {
                let r = Math.hypot(dragEndX - dragStartX, dragEndY - dragStartY);
                if (r > 6) {
                    obstacles.push({
                        type: 'circle',
                        x: dragStartX,
                        y: dragStartY,
                        r: Math.max(10, Math.min(100, r)) // size constraints
                    });
                }
            } else if (currentTool === 'wall') {
                let d = Math.hypot(dragEndX - dragStartX, dragEndY - dragStartY);
                if (d > 10) {
                    obstacles.push({
                        type: 'wall',
                        x1: dragStartX,
                        y1: dragStartY,
                        x2: dragEndX,
                        y2: dragEndY
                    });
                }
            }
        }
    });

    // 3. Kickstart Systems
    initChart();
    setupPopulation();

    // Set default preset: ZigZag
    document.querySelector('.btn-preset[data-preset="zigzag"]').classList.add('active');
    loadPreset('zigzag');

    // Generate icons
    if (typeof lucide !== 'undefined') {
        lucide.createIcons();
    }

    // Begin looping
    requestAnimationFrame(tick);
});

function togglePause() {
    isPaused = !isPaused;
    if (isPaused) {
        btnPlayPause.classList.remove('btn-primary');
        btnPlayPause.classList.add('btn-secondary');
        document.getElementById('play-pause-icon').setAttribute('data-lucide', 'play');
        document.getElementById('play-pause-text').innerText = "Play";
    } else {
        btnPlayPause.classList.remove('btn-secondary');
        btnPlayPause.classList.add('btn-primary');
        document.getElementById('play-pause-icon').setAttribute('data-lucide', 'pause');
        document.getElementById('play-pause-text').innerText = "Pause";
    }
    if (typeof lucide !== 'undefined') {
        lucide.createIcons();
    }
}
