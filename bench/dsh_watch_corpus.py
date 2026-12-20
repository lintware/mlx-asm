from typing import Any, Dict, List, Tuple

DSH_SYSTEM_PROMPT = (
    "You are DeepSeek Harness (DSH), an autonomous senior graphics and systems "
    "software engineering agent working inside a local TypeScript, Three.js, WebGL2, "
    "and Vite workspace.\n\n"
    "Operating rules:\n"
    "1. Reason carefully before acting. Use concise internal reasoning to verify "
    "geometry math, shader uniforms, TypeScript types, and tool arguments.\n"
    "2. Use only declared tools with exact schema-compliant JSON arguments. Never "
    "invent tool names, never append extra identifiers to tool names, and never omit "
    "required parameters.\n"
    "3. When asked to inspect, search, test, or patch workspace state, call the "
    "appropriate tool first and wait for its tool result before continuing.\n"
    "4. When asked to output code directly for review after a tool result, emit "
    "complete, production-grade, syntactically valid TypeScript or GLSL with no "
    "placeholders, no stubs, and no omitted functions.\n"
    "5. Maintain physically accurate horological proportions for the 3D Swiss "
    "tourbillon mechanical watch configurator: 40.5mm case diameter, 10.8mm thickness, "
    "28800 vph (4 Hz) balance frequency, 60-second flying tourbillon carriage, domed "
    "sapphire crystal with IOR 1.77, and physically based brushed titanium, 18k rose "
    "gold, and guilloche dial materials.\n"
    "6. Keep rendering smooth at 60 FPS on desktop WebGL2 with clean resource disposal, "
    "instanced indices and gear teeth, deterministic animation state, and zero "
    "TypeScript strict-mode errors."
)

DSH_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Execute a bash command and return its stdout and stderr. Each call runs "
                "in a fresh shell; pass workdir instead of using cd. Provide description "
                "before command in the arguments."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "description": {
                        "type": "string",
                        "description": "Clear, concise description of what this command does in active voice, 5 to 10 words."
                    },
                    "command": {
                        "type": "string",
                        "description": "The bash command to execute."
                    },
                    "timeoutMs": {
                        "type": "number",
                        "description": "Timeout in milliseconds."
                    },
                    "workdir": {
                        "type": "string",
                        "description": "Working directory for this command."
                    },
                    "run_in_background": {
                        "type": "boolean",
                        "description": "Run in the background and return a job id immediately."
                    }
                },
                "required": ["description", "command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a UTF-8 text file and return line-numbered content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to read, resolved by the filesystem backend."
                    },
                    "offset": {
                        "type": "number",
                        "description": "1-based first line to return. Defaults to 1."
                    },
                    "limit": {
                        "type": "number",
                        "description": "Maximum number of lines to return. Defaults to 2000."
                    }
                },
                "required": ["file_path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Create or fully replace a UTF-8 text file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to write. Provide file_path before content in the arguments."
                    },
                    "content": {
                        "type": "string",
                        "description": "Full UTF-8 text content to write."
                    }
                },
                "required": ["file_path", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Edit an existing UTF-8 text file by replacing literal text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to edit. Provide file_path before old_string and new_string."
                    },
                    "old_string": {
                        "type": "string",
                        "description": "Literal text to replace."
                    },
                    "new_string": {
                        "type": "string",
                        "description": "Literal replacement text."
                    },
                    "replace_all": {
                        "type": "boolean",
                        "description": "Replace all matches. Defaults to false."
                    }
                },
                "required": ["file_path", "old_string", "new_string"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": "Create, update, delete, or move UTF-8 text files with one Codex-style patch.",
            "parameters": {
                "type": "object",
                "properties": {
                    "input": {
                        "type": "string",
                        "description": "Codex patch text starting with *** Begin Patch and ending with *** End Patch."
                    }
                },
                "required": ["input"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "Find files whose paths match a glob pattern in modification-time order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern to match file paths against, such as src/**/*.ts."
                    },
                    "path": {
                        "type": "string",
                        "description": "Directory to search in. Defaults to session workspace."
                    }
                },
                "required": ["pattern"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search file contents with a ripgrep regular expression and return matching lines with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regular expression to search for in ripgrep syntax."
                    },
                    "path": {
                        "type": "string",
                        "description": "File or directory to search."
                    },
                    "include": {
                        "type": "string",
                        "description": "One glob filter for which files to search, such as *.ts."
                    }
                },
                "required": ["pattern"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current technical documentation and return a summary answer with source URLs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "queries": {
                        "type": "array",
                        "description": "1 to 10 search queries whose results are merged.",
                        "items": {
                            "type": "string"
                        }
                    }
                },
                "required": ["queries"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "Fetch the content of a specific HTTP or HTTPS URL and return it decoded to text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The HTTP or HTTPS URL to fetch."
                    }
                },
                "required": ["url"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "todo_write",
            "description": "Record and update a task list to plan multi-step engineering work and show progress.",
            "parameters": {
                "type": "object",
                "properties": {
                    "todos": {
                        "type": "array",
                        "description": "The complete task list replacing any previous list.",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "content": {
                                    "type": "string",
                                    "description": "Short imperative task description."
                                },
                                "status": {
                                    "type": "string",
                                    "description": "Task state.",
                                    "enum": ["pending", "in_progress", "completed"]
                                }
                            },
                            "required": ["content", "status"]
                        }
                    }
                },
                "required": ["todos"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "working_directory",
            "description": "Read the current working directory or change it with cd.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cd": {
                        "type": "string",
                        "description": "Existing directory to enter. Omit to read current directory."
                    }
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "present",
            "description": "Declare existing files as final deliverables for the user once complete.",
            "parameters": {
                "type": "object",
                "properties": {
                    "files": {
                        "type": "array",
                        "description": "1 to 4 final deliverable files.",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "path": {
                                    "type": "string",
                                    "description": "Path of an existing regular file."
                                },
                                "description": {
                                    "type": "string",
                                    "description": "Brief description for the user."
                                }
                            },
                            "required": ["path"]
                        }
                    }
                },
                "required": ["files"]
            }
        }
    }
]

DSH_TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    t["function"]["name"]: t["function"]["parameters"] for t in DSH_TOOLS
}

STATIC_PROJECT_FILES: List[Tuple[str, str]] = [
    (
        "package.json",
        """{
  "name": "horology-tourbillon-3d",
  "version": "1.4.2",
  "private": true,
  "type": "module",
  "scripts": {
    "dev": "vite --port 5173 --host",
    "build": "tsc --noEmit && vite build",
    "preview": "vite preview --port 4173",
    "test:kinematics": "vitest run tests/kinematics.test.ts",
    "test:shaders": "vitest run tests/shaders.test.ts",
    "test:visual": "playwright test tests/visual/watch-shots.spec.ts",
    "lint": "eslint src tests --max-warnings=0"
  },
  "dependencies": {
    "three": "^0.168.0",
    "zustand": "^4.5.5"
  },
  "devDependencies": {
    "@playwright/test": "^1.47.2",
    "@types/three": "^0.168.0",
    "typescript": "^5.6.2",
    "vite": "^5.4.8",
    "vitest": "^2.1.2"
  }
}"""
    ),
    (
        "tsconfig.json",
        """{
  "compilerOptions": {
    "target": "ES2022",
    "module": "ESNext",
    "moduleResolution": "bundler",
    "lib": ["ES2022", "DOM", "DOM.Iterable"],
    "strict": true,
    "isolatedModules": true,
    "skipLibCheck": true,
    "outDir": "dist",
    "baseUrl": ".",
    "paths": {
      "@watch/*": ["src/watch/*"],
      "@shaders/*": ["src/shaders/*"]
    }
  },
  "include": ["src", "tests"]
}"""
    ),
    (
        "index.html",
        """<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Caliber HT-01 Flying Tourbillon 3D Configurator</title>
  <link rel="stylesheet" href="/src/styles/watch-studio.css" />
</head>
<body>
  <div id="studio-root" class="studio-shell">
    <canvas id="watch-viewport" aria-label="Interactive 3D Mechanical Watch"></canvas>
    <aside id="configurator-panel" class="panel-card">
      <header class="panel-header">
        <span class="caliber-pill">CALIBER HT-01</span>
        <h1>Flying Tourbillon Chronograph</h1>
        <p class="spec-line">40.5 mm x 10.8 mm | 28,800 vph | 72h Power Reserve</p>
      </header>
      <section id="material-controls" class="control-group"></section>
      <section id="complication-controls" class="control-group"></section>
      <section id="camera-presets" class="control-group"></section>
      <footer id="telemetry-bar" class="telemetry-strip">
        <span id="fps-readout">60.0 FPS</span>
        <span id="beat-readout">4.00 Hz (28,800 vph)</span>
        <span id="power-readout">72.0 h</span>
      </footer>
    </aside>
  </div>
  <script type="module" src="/src/main.ts"></script>
</body>
</html>"""
    ),
    (
        "src/watch/types.ts",
        """import * as THREE from 'three';

export type CaseAlloy = 'grade5-titanium' | '18k-rose-gold' | '950-platinum' | 'ceramic-obsidian';
export type DialFinish = 'guilloche-clous' | 'sunburst-slate' | 'enamel-grand-feu' | 'skeleton-bridges';
export type StrapVariant = 'alligator-navy' | 'alligator-espresso' | 'milanese-mesh' | 'integrated-bracelet';
export type CameraPresetId = 'hero-three-quarter' | 'macro-tourbillon' | 'caseback-sapphire' | 'profile-bezel' | 'dial-orthographic';
export type ChronographMode = 'stopped' | 'running' | 'paused';

export interface WatchDimensionsMm {
  readonly caseDiameter: number;
  readonly caseThickness: number;
  readonly lugToLug: number;
  readonly lugWidth: number;
  readonly bezelInnerRadius: number;
  readonly bezelOuterRadius: number;
  readonly dialRadius: number;
  readonly crystalDomeHeight: number;
  readonly crystalEdgeThickness: number;
  readonly tourbillonApertureRadius: number;
  readonly tourbillonCenterY: number;
  readonly crownRadius: number;
  readonly crownDepth: number;
}

export interface WatchConfigState {
  alloy: CaseAlloy;
  dialFinish: DialFinish;
  strap: StrapVariant;
  cameraPreset: CameraPresetId;
  explodedFactor: number;
  xrayBridges: boolean;
  crownPulled: boolean;
  timeScale: number;
  audioTickEnabled: boolean;
  chronographMode: ChronographMode;
  chronographElapsedSec: number;
  powerReserveHours: number;
  ambientExposure: number;
}

export interface GearWheelSpec {
  readonly id: string;
  readonly teeth: number;
  readonly moduleMm: number;
  readonly faceWidthMm: number;
  readonly boreRadiusMm: number;
  readonly spokeCount: number;
  readonly centerX: number;
  readonly centerY: number;
  readonly zLayer: number;
  readonly ratioToSeconds: number;
  readonly materialTag: 'brass-gilded' | 'rhodium-steel' | 'titanium-cage' | 'blued-steel';
}

export interface EscapementTelemetry {
  readonly balanceAngleRad: number;
  readonly balanceVelocityRadPerSec: number;
  readonly palletForkAngleRad: number;
  readonly escapeWheelAngleRad: number;
  readonly impulseActive: boolean;
  readonly beatIndex: number;
  readonly amplitudeDeg: number;
  readonly instantaneousRateSecPerDay: number;
}

export interface WatchAssemblyHandles {
  readonly root: THREE.Group;
  readonly caseGroup: THREE.Group;
  readonly bezelMesh: THREE.Mesh;
  readonly crystalMesh: THREE.Mesh;
  readonly dialGroup: THREE.Group;
  readonly tourbillonGroup: THREE.Group;
  readonly balanceWheelGroup: THREE.Group;
  readonly hairspringMesh: THREE.Mesh;
  readonly palletForkMesh: THREE.Mesh;
  readonly escapeWheelMesh: THREE.Mesh;
  readonly hourHand: THREE.Object3D;
  readonly minuteHand: THREE.Object3D;
  readonly secondHand: THREE.Object3D;
  readonly chronoSecondHand: THREE.Object3D;
  readonly chronoMinuteSubHand: THREE.Object3D;
  readonly powerReserveHand: THREE.Object3D;
  readonly crownGroup: THREE.Group;
  readonly upperPusher: THREE.Mesh;
  readonly lowerPusher: THREE.Mesh;
  readonly strapGroup: THREE.Group;
  readonly casebackCrystal: THREE.Mesh;
}

export const CALIBER_HT01_DIMS: WatchDimensionsMm = {
  caseDiameter: 40.5,
  caseThickness: 10.8,
  lugToLug: 47.6,
  lugWidth: 20.0,
  bezelInnerRadius: 17.4,
  bezelOuterRadius: 20.25,
  dialRadius: 17.2,
  crystalDomeHeight: 1.65,
  crystalEdgeThickness: 1.15,
  tourbillonApertureRadius: 5.4,
  tourbillonCenterY: -8.1,
  crownRadius: 3.1,
  crownDepth: 2.85,
};"""
    ),
    (
        "src/watch/caseGeometry.ts",
        """import * as THREE from 'three';
import { CALIBER_HT01_DIMS, WatchDimensionsMm } from './types';

export interface CaseGeometryBundle {
  readonly midcase: THREE.BufferGeometry;
  readonly flutedBezel: THREE.BufferGeometry;
  readonly lugs: THREE.BufferGeometry[];
  readonly casebackRing: THREE.BufferGeometry;
  readonly sapphireDome: THREE.BufferGeometry;
  readonly crownBarrel: THREE.BufferGeometry;
  readonly pushers: [THREE.BufferGeometry, THREE.BufferGeometry];
}

export function createMidcaseGeometry(dims: WatchDimensionsMm = CALIBER_HT01_DIMS): THREE.BufferGeometry {
  const outerR = dims.caseDiameter * 0.5;
  const innerR = dims.bezelInnerRadius - 0.35;
  const halfH = dims.caseThickness * 0.5;
  const points: THREE.Vector2[] = [
    new THREE.Vector2(innerR, -halfH + 0.9),
    new THREE.Vector2(outerR - 1.35, -halfH + 0.35),
    new THREE.Vector2(outerR - 0.45, -halfH + 1.05),
    new THREE.Vector2(outerR, -halfH + 2.4),
    new THREE.Vector2(outerR + 0.12, 0.0),
    new THREE.Vector2(outerR, halfH - 2.2),
    new THREE.Vector2(outerR - 0.55, halfH - 0.95),
    new THREE.Vector2(dims.bezelOuterRadius - 0.2, halfH - 0.3),
    new THREE.Vector2(innerR, halfH - 0.45),
    new THREE.Vector2(innerR, -halfH + 0.9),
  ];
  const geom = new THREE.LatheGeometry(points, 128);
  geom.rotateX(Math.PI * 0.5);
  geom.computeVertexNormals();
  return geom;
}

export function createFlutedBezelGeometry(
  dims: WatchDimensionsMm = CALIBER_HT01_DIMS,
  fluteCount: number = 72
): THREE.BufferGeometry {
  const radialSegs = fluteCount * 4;
  const ringSegs = 12;
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let i = 0; i <= radialSegs; i++) {
    const u = i / radialSegs;
    const theta = u * Math.PI * 2;
    const flutePhase = (theta * fluteCount) % (Math.PI * 2);
    const triWave = 1.0 - Math.abs((flutePhase / Math.PI) - 1.0);
    const ridgeHeight = 0.24 * triWave;

    for (let j = 0; j <= ringSegs; j++) {
      const v = j / ringSegs;
      const r = THREE.MathUtils.lerp(dims.bezelInnerRadius, dims.bezelOuterRadius, v);
      const profileArc = Math.sin(v * Math.PI);
      const zBase = (dims.caseThickness * 0.5 - 0.55) + 0.72 * profileArc;
      const fluteMask = Math.sin(Math.min(1, Math.max(0, (v - 0.15) / 0.7)) * Math.PI);
      const z = zBase + ridgeHeight * fluteMask;
      const x = Math.cos(theta) * r;
      const y = Math.sin(theta) * r;
      positions.push(x, y, z);
      uvs.push(u * 6.0, v);
    }
  }

  const stride = ringSegs + 1;
  for (let i = 0; i < radialSegs; i++) {
    for (let j = 0; j < ringSegs; j++) {
      const a = i * stride + j;
      const b = (i + 1) * stride + j;
      const c = (i + 1) * stride + (j + 1);
      const d = i * stride + (j + 1);
      indices.push(a, b, d, b, c, d);
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geom.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  return geom;
}

export function createDomedSapphireGeometry(dims: WatchDimensionsMm = CALIBER_HT01_DIMS): THREE.BufferGeometry {
  const rMax = dims.bezelInnerRadius + 0.12;
  const steps = 32;
  const profile: THREE.Vector2[] = [];
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const r = t * rMax;
    const domeZ = dims.crystalDomeHeight * (1.0 - t * t * (0.82 + 0.18 * t * t));
    profile.push(new THREE.Vector2(r, domeZ));
  }
  for (let i = steps; i >= 0; i--) {
    const t = i / steps;
    const r = t * (rMax - 0.15);
    const innerZ = (dims.crystalDomeHeight - dims.crystalEdgeThickness) * (1.0 - t * t * 0.88);
    profile.push(new THREE.Vector2(r, innerZ));
  }
  const geom = new THREE.LatheGeometry(profile, 96);
  geom.rotateX(Math.PI * 0.5);
  geom.translate(0, 0, dims.caseThickness * 0.5 - 0.4);
  geom.computeVertexNormals();
  return geom;
}

export function createCurvedLugGeometry(
  dims: WatchDimensionsMm,
  xSign: 1 | -1,
  ySign: 1 | -1
): THREE.BufferGeometry {
  const halfLugWidth = dims.lugWidth * 0.5;
  const xInner = halfLugWidth;
  const xOuter = halfLugWidth + 2.75;
  const yStart = dims.caseDiameter * 0.5 - 2.1;
  const yEnd = dims.lugToLug * 0.5;

  const shape = new THREE.Shape();
  shape.moveTo(xInner * xSign, yStart * ySign);
  shape.lineTo(xOuter * xSign, (yStart - 0.8) * ySign);
  shape.quadraticCurveTo(
    (xOuter - 0.35) * xSign,
    (yStart + (yEnd - yStart) * 0.65) * ySign,
    (xInner + 1.35) * xSign,
    yEnd * ySign
  );
  shape.lineTo(xInner * xSign, (yEnd - 0.35) * ySign);
  shape.closePath();

  const extrude = new THREE.ExtrudeGeometry(shape, {
    depth: dims.caseThickness * 0.56,
    bevelEnabled: true,
    bevelThickness: 0.48,
    bevelSize: 0.32,
    bevelSegments: 4,
    curveSegments: 16,
  });

  const pos = extrude.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const py = pos.getY(i);
    const pz = pos.getZ(i);
    const distFromCenter = Math.max(0, Math.abs(py) - yStart);
    const droop = -0.055 * distFromCenter * distFromCenter;
    pos.setZ(i, pz - dims.caseThickness * 0.28 + droop);
  }
  pos.needsUpdate = true;
  extrude.computeVertexNormals();
  return extrude;
}"""
    ),
    (
        "src/watch/tourbillonCage.ts",
        """import * as THREE from 'three';
import { EscapementTelemetry } from './types';

export interface TourbillonPhysicsParams {
  readonly frequencyHz: number;
  readonly nominalAmplitudeDeg: number;
  readonly inertiaKgM2: number;
  readonly hairspringStiffnessNmPerRad: number;
  readonly viscousDamping: number;
  readonly liftAngleDeg: number;
  readonly impulseTorqueNm: number;
  readonly escapeTeeth: number;
  readonly cageRpm: number;
}

export const HT01_TOURBILLON_PARAMS: TourbillonPhysicsParams = {
  frequencyHz: 4.0,
  nominalAmplitudeDeg: 285.0,
  inertiaKgM2: 1.45e-10,
  hairspringStiffnessNmPerRad: 9.158e-8,
  viscousDamping: 2.15e-11,
  liftAngleDeg: 52.0,
  impulseTorqueNm: 1.85e-7,
  escapeTeeth: 15,
  cageRpm: 1.0,
};

export class TourbillonKinematicsEngine {
  private readonly params: TourbillonPhysicsParams;
  private balanceAngle: number = 0.0;
  private balanceOmega: number = 0.0;
  private palletAngle: number = 0.0;
  private escapeAngle: number = 0.0;
  private cageAngle: number = 0.0;
  private beatCount: number = 0;
  private lastSign: number = 1;
  private peakAngle: number = THREE.MathUtils.degToRad(285.0);
  private currentCyclePeak: number = 0.0;

  constructor(params: TourbillonPhysicsParams = HT01_TOURBILLON_PARAMS) {
    this.params = params;
    const omega0 = 2.0 * Math.PI * params.frequencyHz;
    this.balanceAngle = THREE.MathUtils.degToRad(params.nominalAmplitudeDeg);
    this.balanceOmega = 0.0;
    this.palletAngle = -THREE.MathUtils.degToRad(5.5);
    this.currentCyclePeak = Math.abs(this.balanceAngle);
    void omega0;
  }

  public step(dtSec: number, powerReserveRatio: number): EscapementTelemetry {
    const clampedDt = Math.min(Math.max(dtSec, 0.0), 0.05);
    const subSteps = 8;
    const h = clampedDt / subSteps;
    const liftRad = THREE.MathUtils.degToRad(this.params.liftAngleDeg * 0.5);
    const torqueScale = 0.72 + 0.28 * Math.sqrt(Math.max(0.05, powerReserveRatio));
    let impulseActive = false;

    for (let s = 0; s < subSteps; s++) {
      const inLift = Math.abs(this.balanceAngle) < liftRad;
      let impulse = 0.0;
      if (inLift && powerReserveRatio > 0.01) {
        const dir = this.balanceOmega >= 0 ? 1.0 : -1.0;
        impulse = dir * this.params.impulseTorqueNm * torqueScale;
        impulseActive = true;
      }
      const restoring = -this.params.hairspringStiffnessNmPerRad * this.balanceAngle;
      const damping = -this.params.viscousDamping * this.balanceOmega;
      const alpha = (restoring + damping + impulse) / this.params.inertiaKgM2;

      this.balanceOmega += alpha * h;
      this.balanceAngle += this.balanceOmega * h;

      const signNow = this.balanceAngle >= 0 ? 1 : -1;
      if (signNow !== this.lastSign) {
        this.beatCount += 1;
        this.lastSign = signNow;
        this.escapeAngle += (Math.PI / this.params.escapeTeeth);
        this.palletAngle = signNow * THREE.MathUtils.degToRad(5.5);
        this.peakAngle = 0.85 * this.peakAngle + 0.15 * this.currentCyclePeak;
        this.currentCyclePeak = 0.0;
      }
      const absAngle = Math.abs(this.balanceAngle);
      if (absAngle > this.currentCyclePeak) {
        this.currentCyclePeak = absAngle;
      }
    }

    const cageAngularSpeed = (this.params.cageRpm * 2.0 * Math.PI) / 60.0;
    this.cageAngle = (this.cageAngle + cageAngularSpeed * clampedDt) % (2.0 * Math.PI);

    const ampDeg = THREE.MathUtils.radToDeg(this.peakAngle);
    const isochronismDrift = (ampDeg - this.params.nominalAmplitudeDeg) * 0.018;

    return {
      balanceAngleRad: this.balanceAngle,
      balanceVelocityRadPerSec: this.balanceOmega,
      palletForkAngleRad: this.palletAngle,
      escapeWheelAngleRad: this.escapeAngle,
      impulseActive,
      beatIndex: this.beatCount,
      amplitudeDeg: ampDeg,
      instantaneousRateSecPerDay: isochronismDrift,
    };
  }

  public getCageAngleRad(): number {
    return this.cageAngle;
  }

  public computeTorqueDefectBugForReview(): number {
    return this.params.impulseTorqueNm * -1.0;
  }
}"""
    ),
    (
        "src/watch/pbrMaterials.ts",
        """import * as THREE from 'three';
import { CaseAlloy, DialFinish, StrapVariant } from './types';

export interface WatchMaterialLibrary {
  readonly caseMetal: THREE.MeshPhysicalMaterial;
  readonly polishedBevel: THREE.MeshPhysicalMaterial;
  readonly dialSurface: THREE.MeshPhysicalMaterial;
  readonly sapphireGlass: THREE.MeshPhysicalMaterial;
  readonly bluedHands: THREE.MeshPhysicalMaterial;
  readonly rhodiumBridge: THREE.MeshPhysicalMaterial;
  readonly rubyJewel: THREE.MeshPhysicalMaterial;
  readonly gildedGear: THREE.MeshPhysicalMaterial;
  readonly strapSurface: THREE.MeshPhysicalMaterial;
  readonly lumePaint: THREE.MeshStandardMaterial;
}

const ALLOY_PRESETS: Record<CaseAlloy, { color: number; metalness: number; roughness: number; clearcoat: number; anisotropy: number }> = {
  'grade5-titanium': { color: 0xb9bec5, metalness: 0.94, roughness: 0.27, clearcoat: 0.08, anisotropy: 0.65 },
  '18k-rose-gold': { color: 0xe2ae8c, metalness: 0.98, roughness: 0.16, clearcoat: 0.15, anisotropy: 0.35 },
  '950-platinum': { color: 0xdce0e5, metalness: 0.99, roughness: 0.13, clearcoat: 0.22, anisotropy: 0.42 },
  'ceramic-obsidian': { color: 0x1b1e23, metalness: 0.18, roughness: 0.14, clearcoat: 0.92, anisotropy: 0.12 },
};

const DIAL_PRESETS: Record<DialFinish, { color: number; metalness: number; roughness: number; sheen: number }> = {
  'guilloche-clous': { color: 0x1e2c42, metalness: 0.68, roughness: 0.34, sheen: 0.25 },
  'sunburst-slate': { color: 0x3b424d, metalness: 0.78, roughness: 0.26, sheen: 0.18 },
  'enamel-grand-feu': { color: 0xf4f1e8, metalness: 0.05, roughness: 0.08, sheen: 0.45 },
  'skeleton-bridges': { color: 0x2a2d33, metalness: 0.86, roughness: 0.29, sheen: 0.10 },
};

const STRAP_PRESETS: Record<StrapVariant, { color: number; metalness: number; roughness: number; sheen: number }> = {
  'alligator-navy': { color: 0x152238, metalness: 0.04, roughness: 0.58, sheen: 0.62 },
  'alligator-espresso': { color: 0x3b2316, metalness: 0.04, roughness: 0.54, sheen: 0.55 },
  'milanese-mesh': { color: 0xc5cad0, metalness: 0.95, roughness: 0.24, sheen: 0.0 },
  'integrated-bracelet': { color: 0xbac0c7, metalness: 0.96, roughness: 0.22, sheen: 0.0 },
};

export function createBrushedAnisotropyTexture(size: number = 512): THREE.DataTexture {
  const data = new Uint8Array(size * size * 4);
  let state = 0x51a7c3d1;
  for (let y = 0; y < size; y++) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const rowNoise = (state >>> 24) & 0xff;
    for (let x = 0; x < size; x++) {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      const fine = (state >>> 26) & 0x3f;
      const val = Math.min(255, Math.max(0, Math.floor(rowNoise * 0.72 + fine)));
      const idx = (y * size + x) * 4;
      data[idx] = val;
      data[idx + 1] = val;
      data[idx + 2] = val;
      data[idx + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.needsUpdate = true;
  return tex;
}

export function createWatchMaterialLibrary(
  alloy: CaseAlloy,
  dial: DialFinish,
  strap: StrapVariant
): WatchMaterialLibrary {
  const brushMap = createBrushedAnisotropyTexture(256);
  const a = ALLOY_PRESETS[alloy];
  const d = DIAL_PRESETS[dial];
  const s = STRAP_PRESETS[strap];

  const caseMetal = new THREE.MeshPhysicalMaterial({
    color: a.color,
    metalness: a.metalness,
    roughness: a.roughness,
    roughnessMap: brushMap,
    clearcoat: a.clearcoat,
    anisotropy: a.anisotropy,
    envMapIntensity: 1.35,
  });

  const polishedBevel = new THREE.MeshPhysicalMaterial({
    color: a.color,
    metalness: Math.min(1.0, a.metalness + 0.04),
    roughness: Math.max(0.05, a.roughness * 0.42),
    clearcoat: 0.35,
    envMapIntensity: 1.65,
  });

  const dialSurface = new THREE.MeshPhysicalMaterial({
    color: d.color,
    metalness: d.metalness,
    roughness: d.roughness,
    sheen: d.sheen,
    clearcoat: dial === 'enamel-grand-feu' ? 0.95 : 0.15,
    envMapIntensity: 1.1,
  });

  const sapphireGlass = new THREE.MeshPhysicalMaterial({
    color: 0xf7fbff,
    metalness: 0.0,
    roughness: 0.02,
    transmission: 0.97,
    ior: 1.77,
    thickness: 1.45,
    attenuationColor: new THREE.Color(0xeef5ff),
    attenuationDistance: 42.0,
    specularIntensity: 1.0,
    specularColor: new THREE.Color(0xc8ddff),
    clearcoat: 1.0,
    clearcoatRoughness: 0.015,
    transparent: true,
    opacity: 1.0,
  });

  const bluedHands = new THREE.MeshPhysicalMaterial({
    color: 0x16418a,
    metalness: 0.96,
    roughness: 0.11,
    clearcoat: 0.45,
    envMapIntensity: 1.5,
  });

  const rhodiumBridge = new THREE.MeshPhysicalMaterial({
    color: 0xd0d4da,
    metalness: 0.95,
    roughness: 0.21,
    roughnessMap: brushMap,
    anisotropy: 0.78,
    envMapIntensity: 1.3,
  });

  const rubyJewel = new THREE.MeshPhysicalMaterial({
    color: 0xb80f42,
    metalness: 0.0,
    roughness: 0.04,
    transmission: 0.74,
    ior: 1.77,
    thickness: 0.9,
    attenuationColor: new THREE.Color(0xd91452),
    attenuationDistance: 2.2,
  });

  const gildedGear = new THREE.MeshPhysicalMaterial({
    color: 0xd9b36c,
    metalness: 0.96,
    roughness: 0.23,
    anisotropy: 0.52,
    envMapIntensity: 1.4,
  });

  const strapSurface = new THREE.MeshPhysicalMaterial({
    color: s.color,
    metalness: s.metalness,
    roughness: s.roughness,
    sheen: s.sheen,
    sheenRoughness: 0.65,
  });

  const lumePaint = new THREE.MeshStandardMaterial({
    color: 0xe6f9f0,
    emissive: new THREE.Color(0x52f2c4),
    emissiveIntensity: 0.65,
    roughness: 0.45,
    metalness: 0.0,
  });

  return {
    caseMetal,
    polishedBevel,
    dialSurface,
    sapphireGlass,
    bluedHands,
    rhodiumBridge,
    rubyJewel,
    gildedGear,
    strapSurface,
    lumePaint,
  };
}"""
    ),
    (
        "src/watch/gearTrain.ts",
        """import * as THREE from 'three';
import { GearWheelSpec } from './types';

export const CALIBER_HT01_GEAR_TRAIN: readonly GearWheelSpec[] = [
  {
    id: 'mainspring-barrel',
    teeth: 96,
    moduleMm: 0.145,
    faceWidthMm: 1.65,
    boreRadiusMm: 1.4,
    spokeCount: 0,
    centerX: 0.0,
    centerY: 6.4,
    zLayer: -1.8,
    ratioToSeconds: 1.0 / 28800.0,
    materialTag: 'brass-gilded',
  },
  {
    id: 'center-wheel',
    teeth: 80,
    moduleMm: 0.115,
    faceWidthMm: 0.72,
    boreRadiusMm: 0.75,
    spokeCount: 5,
    centerX: 0.0,
    centerY: 0.0,
    zLayer: -0.95,
    ratioToSeconds: 1.0 / 3600.0,
    materialTag: 'brass-gilded',
  },
  {
    id: 'third-wheel',
    teeth: 75,
    moduleMm: 0.095,
    faceWidthMm: 0.62,
    boreRadiusMm: 0.55,
    spokeCount: 5,
    centerX: -5.4,
    centerY: -3.2,
    zLayer: -1.45,
    ratioToSeconds: 1.0 / 480.0,
    materialTag: 'rhodium-steel',
  },
  {
    id: 'fourth-wheel-cage-drive',
    teeth: 60,
    moduleMm: 0.092,
    faceWidthMm: 0.58,
    boreRadiusMm: 0.65,
    spokeCount: 4,
    centerX: 0.0,
    centerY: -8.1,
    zLayer: -1.9,
    ratioToSeconds: 1.0 / 60.0,
    materialTag: 'titanium-cage',
  },
  {
    id: 'chrono-clutch-wheel',
    teeth: 64,
    moduleMm: 0.098,
    faceWidthMm: 0.64,
    boreRadiusMm: 0.58,
    spokeCount: 6,
    centerX: 6.1,
    centerY: 2.3,
    zLayer: -1.2,
    ratioToSeconds: 1.0 / 60.0,
    materialTag: 'blued-steel',
  },
];

export function createInvoluteGearGeometry(spec: GearWheelSpec): THREE.BufferGeometry {
  const pitchR = 0.5 * spec.moduleMm * spec.teeth;
  const addendum = spec.moduleMm * 0.95;
  const dedendum = spec.moduleMm * 1.18;
  const outerR = pitchR + addendum;
  const rootR = Math.max(spec.boreRadiusMm + 0.4, pitchR - dedendum);
  const shape = new THREE.Shape();
  const pitchAngle = (2.0 * Math.PI) / spec.teeth;

  for (let t = 0; t < spec.teeth; t++) {
    const base = t * pitchAngle;
    const a0 = base;
    const a1 = base + pitchAngle * 0.16;
    const a2 = base + pitchAngle * 0.28;
    const a3 = base + pitchAngle * 0.46;
    const a4 = base + pitchAngle * 0.58;
    const a5 = base + pitchAngle * 0.76;

    const p0x = Math.cos(a0) * rootR;
    const p0y = Math.sin(a0) * rootR;
    if (t === 0) {
      shape.moveTo(p0x, p0y);
    } else {
      shape.lineTo(p0x, p0y);
    }
    shape.lineTo(Math.cos(a1) * rootR, Math.sin(a1) * rootR);
    shape.lineTo(Math.cos(a2) * pitchR, Math.sin(a2) * pitchR);
    shape.lineTo(Math.cos(a3) * outerR, Math.sin(a3) * outerR);
    shape.lineTo(Math.cos(a4) * outerR, Math.sin(a4) * outerR);
    shape.lineTo(Math.cos(a5) * pitchR, Math.sin(a5) * pitchR);
  }
  shape.closePath();

  const bore = new THREE.Path();
  bore.absarc(0, 0, spec.boreRadiusMm, 0, Math.PI * 2, true);
  shape.holes.push(bore);

  if (spec.spokeCount >= 3 && rootR > spec.boreRadiusMm + 1.45) {
    const rimInner = rootR - 0.55;
    const hubOuter = spec.boreRadiusMm + 0.55;
    const sector = (2.0 * Math.PI) / spec.spokeCount;
    const gap = Math.min(0.22, 0.35 / Math.max(1.0, hubOuter));
    for (let s = 0; s < spec.spokeCount; s++) {
      const aStart = s * sector + gap;
      const aEnd = (s + 1) * sector - gap;
      if (aEnd <= aStart + 0.08) continue;
      const cutout = new THREE.Path();
      cutout.absarc(0, 0, hubOuter, aStart, aEnd, false);
      cutout.lineTo(Math.cos(aEnd) * rimInner, Math.sin(aEnd) * rimInner);
      cutout.absarc(0, 0, rimInner, aEnd, aStart, true);
      cutout.closePath();
      shape.holes.push(cutout);
    }
  }

  const geom = new THREE.ExtrudeGeometry(shape, {
    depth: spec.faceWidthMm,
    bevelEnabled: true,
    bevelThickness: 0.04,
    bevelSize: 0.03,
    bevelSegments: 2,
    curveSegments: 10,
  });
  geom.translate(0, 0, -spec.faceWidthMm * 0.5);
  geom.computeVertexNormals();
  return geom;
}"""
    ),
    (
        "src/shaders/guillocheDial.glsl.ts",
        """export const GUILLOCHE_DIAL_VERTEX = `
varying vec2 vDialUv;
varying vec3 vWorldPos;
varying vec3 vNormalDir;

void main() {
  vDialUv = uv * 2.0 - 1.0;
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  vNormalDir = normalize(mat3(modelMatrix) * normal);
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

export const GUILLOCHE_DIAL_FRAGMENT = `
uniform vec3 uBaseColor;
uniform vec3 uHighlightColor;
uniform vec3 uKeyLightDir;
uniform float uPatternScale;
uniform float uAnisotropyStrength;
uniform float uTimeSec;

varying vec2 vDialUv;
varying vec3 vWorldPos;
varying vec3 vNormalDir;

float clousDeParisHeight(vec2 p, float freq) {
  vec2 g = fract(p * freq) - 0.5;
  return 1.0 - 2.0 * max(abs(g.x), abs(g.y));
}

float barleycornGuilloche(vec2 p) {
  float r = length(p);
  float theta = atan(p.y, p.x);
  float waveA = sin(theta * 48.0 + r * 26.0);
  float waveB = sin(theta * 48.0 - r * 26.0);
  return 0.5 + 0.25 * (waveA + waveB);
}

void main() {
  float r = length(vDialUv);
  float clous = clousDeParisHeight(vDialUv, uPatternScale);
  float barley = barleycornGuilloche(vDialUv);
  float pattern = mix(clous, barley, smoothstep(0.58, 0.72, r));

  vec2 eps = vec2(0.0025, 0.0);
  float hx = clousDeParisHeight(vDialUv + eps.xy, uPatternScale) - clous;
  float hy = clousDeParisHeight(vDialUv + eps.yx, uPatternScale) - clous;
  vec3 microNormal = normalize(vNormalDir + vec3(-hx, -hy, 0.0) * 1.45);

  vec3 viewDir = normalize(cameraPosition - vWorldPos);
  vec3 lightDir = normalize(uKeyLightDir);
  vec3 halfVec = normalize(viewDir + lightDir);

  float ndotl = max(dot(microNormal, lightDir), 0.0);
  float spec = pow(max(dot(microNormal, halfVec), 0.0), 42.0);
  float radialTangent = abs(dot(normalize(vec2(-vDialUv.y, vDialUv.x) + 1e-5), halfVec.xy));
  float anisoGlow = pow(radialTangent, 6.0) * uAnisotropyStrength * (0.65 + 0.35 * pattern);

  vec3 diffuse = mix(uBaseColor * 0.78, uBaseColor * 1.18, pattern) * (0.28 + 0.72 * ndotl);
  vec3 color = diffuse + uHighlightColor * (spec * 0.42 + anisoGlow * 0.38);
  gl_FragColor = vec4(color, 1.0);
}
`;"""
    ),
    (
        "src/watch/studioLighting.ts",
        """import * as THREE from 'three';

export interface StudioRig {
  readonly group: THREE.Group;
  readonly keyLight: THREE.DirectionalLight;
  readonly rimLight: THREE.SpotLight;
  readonly fillLight: THREE.PointLight;
  readonly pmremEnv: THREE.Texture;
  readonly dispose: () => void;
}

export function createWatchStudioLighting(renderer: THREE.WebGLRenderer): StudioRig {
  const group = new THREE.Group();
  group.name = 'StudioLightingRig';

  const keyLight = new THREE.DirectionalLight(0xfff8ee, 2.85);
  keyLight.position.set(24, 34, 42);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.camera.near = 8;
  keyLight.shadow.camera.far = 120;
  keyLight.shadow.camera.left = -28;
  keyLight.shadow.camera.right = 28;
  keyLight.shadow.camera.top = 28;
  keyLight.shadow.camera.bottom = -28;
  keyLight.shadow.bias = -0.00025;
  group.add(keyLight);

  const rimLight = new THREE.SpotLight(0xcbe0ff, 58.0, 140, Math.PI * 0.24, 0.55, 1.5);
  rimLight.position.set(-34, 22, -26);
  group.add(rimLight);

  const fillLight = new THREE.PointLight(0xffead2, 22.0, 95, 1.6);
  fillLight.position.set(-22, -26, 28);
  group.add(fillLight);

  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();

  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x0b0d12);

  const softboxPanels: Array<{ pos: [number, number, number]; rot: [number, number, number]; size: [number, number]; color: number; intensity: number }> = [
    { pos: [0, 14, 18], rot: [0.4, 0, 0], size: [18, 7], color: 0xffffff, intensity: 4.5 },
    { pos: [-16, 6, 8], rot: [0, Math.PI * 0.35, 0], size: [12, 16], color: 0xdbe9ff, intensity: 3.1 },
    { pos: [17, -4, 10], rot: [0, -Math.PI * 0.4, 0], size: [10, 14], color: 0xffe4c4, intensity: 2.6 },
    { pos: [0, -14, -12], rot: [-Math.PI * 0.4, 0, 0], size: [22, 6], color: 0x99b8e6, intensity: 1.9 },
  ];

  const disposableGeoms: THREE.BufferGeometry[] = [];
  const disposableMats: THREE.Material[] = [];

  for (const panel of softboxPanels) {
    const g = new THREE.PlaneGeometry(panel.size[0], panel.size[1]);
    const m = new THREE.MeshBasicMaterial({
      color: new THREE.Color(panel.color).multiplyScalar(panel.intensity),
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(g, m);
    mesh.position.set(panel.pos[0], panel.pos[1], panel.pos[2]);
    mesh.rotation.set(panel.rot[0], panel.rot[1], panel.rot[2]);
    envScene.add(mesh);
    disposableGeoms.push(g);
    disposableMats.push(m);
  }

  const rt = pmrem.fromScene(envScene, 0.025);
  pmrem.dispose();

  return {
    group,
    keyLight,
    rimLight,
    fillLight,
    pmremEnv: rt.texture,
    dispose: () => {
      rt.dispose();
      for (const g of disposableGeoms) g.dispose();
      for (const m of disposableMats) m.dispose();
    },
  };
}"""
    ),
    (
        "src/watch/cameraRig.ts",
        """import * as THREE from 'three';
import { CameraPresetId } from './types';

export interface CameraTargetPose {
  readonly position: THREE.Vector3;
  readonly target: THREE.Vector3;
  readonly fov: number;
}

export const WATCH_CAMERA_PRESETS: Record<CameraPresetId, CameraTargetPose> = {
  'hero-three-quarter': {
    position: new THREE.Vector3(28.0, -16.0, 52.0),
    target: new THREE.Vector3(0.0, -0.8, 0.0),
    fov: 32,
  },
  'macro-tourbillon': {
    position: new THREE.Vector3(4.5, -14.5, 21.0),
    target: new THREE.Vector3(0.0, -8.1, 0.5),
    fov: 26,
  },
  'caseback-sapphire': {
    position: new THREE.Vector3(-22.0, 12.0, -48.0),
    target: new THREE.Vector3(0.0, 0.0, -1.5),
    fov: 30,
  },
  'profile-bezel': {
    position: new THREE.Vector3(56.0, -4.0, 11.0),
    target: new THREE.Vector3(0.0, 0.0, 0.8),
    fov: 28,
  },
  'dial-orthographic': {
    position: new THREE.Vector3(0.0, 0.0, 62.0),
    target: new THREE.Vector3(0.0, 0.0, 0.0),
    fov: 24,
  },
};

export class DampedCameraRig {
  private readonly camera: THREE.PerspectiveCamera;
  private currentPos: THREE.Vector3;
  private currentTarget: THREE.Vector3;
  private desiredPos: THREE.Vector3;
  private desiredTarget: THREE.Vector3;
  private desiredFov: number;
  private dampingLambda: number;

  constructor(camera: THREE.PerspectiveCamera, initial: CameraPresetId = 'hero-three-quarter') {
    this.camera = camera;
    const pose = WATCH_CAMERA_PRESETS[initial];
    this.currentPos = pose.position.clone();
    this.currentTarget = pose.target.clone();
    this.desiredPos = pose.position.clone();
    this.desiredTarget = pose.target.clone();
    this.desiredFov = pose.fov;
    this.dampingLambda = 7.5;
    this.camera.position.copy(this.currentPos);
    this.camera.fov = pose.fov;
    this.camera.lookAt(this.currentTarget);
    this.camera.updateProjectionMatrix();
  }

  public transitionTo(preset: CameraPresetId): void {
    const pose = WATCH_CAMERA_PRESETS[preset];
    this.desiredPos.copy(pose.position);
    this.desiredTarget.copy(pose.target);
    this.desiredFov = pose.fov;
  }

  public orbitDelta(deltaAzimuthRad: number, deltaElevationRad: number): void {
    const offset = this.desiredPos.clone().sub(this.desiredTarget);
    const sph = new THREE.Spherical().setFromVector3(offset);
    sph.theta -= deltaAzimuthRad;
    sph.phi = THREE.MathUtils.clamp(sph.phi - deltaElevationRad, 0.14, Math.PI - 0.14);
    offset.setFromSpherical(sph);
    this.desiredPos.copy(this.desiredTarget).add(offset);
  }

  public zoomFactor(scale: number): void {
    const offset = this.desiredPos.clone().sub(this.desiredTarget);
    const dist = THREE.MathUtils.clamp(offset.length() * scale, 16.0, 96.0);
    offset.setLength(dist);
    this.desiredPos.copy(this.desiredTarget).add(offset);
  }

  public update(dtSec: number): void {
    const alpha = 1.0 - Math.exp(-this.dampingLambda * Math.min(dtSec, 0.1));
    this.currentPos.lerp(this.desiredPos, alpha);
    this.currentTarget.lerp(this.desiredTarget, alpha);
    this.camera.position.copy(this.currentPos);
    this.camera.lookAt(this.currentTarget);
    if (Math.abs(this.camera.fov - this.desiredFov) > 0.01) {
      this.camera.fov = THREE.MathUtils.lerp(this.camera.fov, this.desiredFov, alpha);
      this.camera.updateProjectionMatrix();
    }
  }
}"""
    ),
    (
        "src/watch/mechanicalAudio.ts",
        """export interface TickAudioMetrics {
  readonly beatsSynthesized: number;
  readonly sampleRate: number;
  readonly muted: boolean;
}

export class MechanicalTickSynthesizer {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private muted: boolean = true;
  private beatsSynthesized: number = 0;

  public unlock(): void {
    if (this.ctx) {
      if (this.ctx.state === 'suspended') {
        void this.ctx.resume();
      }
      return;
    }
    const Ctor = window.AudioContext;
    if (!Ctor) return;
    this.ctx = new Ctor();
    this.masterGain = this.ctx.createGain();
    this.masterGain.gain.value = this.muted ? 0.0 : 0.22;
    this.masterGain.connect(this.ctx.destination);
  }

  public setMuted(mute: boolean): void {
    this.muted = mute;
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(mute ? 0.0 : 0.22, this.ctx.currentTime, 0.02);
    }
  }

  public triggerBeat(isOddBeat: boolean, amplitudeDeg: number): void {
    if (this.muted || !this.ctx || !this.masterGain) return;
    const now = this.ctx.currentTime;
    const ampScale = Math.min(1.2, Math.max(0.4, amplitudeDeg / 285.0));

    const unlockClickFreq = isOddBeat ? 4620 : 4890;
    const impulseRingFreq = isOddBeat ? 7180 : 7540;
    const dropRingFreq = isOddBeat ? 3140 : 3320;

    this.scheduleResonantTransient(now, unlockClickFreq, 0.0045, 0.32 * ampScale, 14.0);
    this.scheduleResonantTransient(now + 0.0028, impulseRingFreq, 0.0072, 0.58 * ampScale, 18.5);
    this.scheduleResonantTransient(now + 0.0061, dropRingFreq, 0.0095, 0.26 * ampScale, 11.0);
    this.beatsSynthesized += 1;
  }

  private scheduleResonantTransient(
    startTime: number,
    freqHz: number,
    decaySec: number,
    peakGain: number,
    qFactor: number
  ): void {
    if (!this.ctx || !this.masterGain) return;
    const osc = this.ctx.createOscillator();
    const filter = this.ctx.createBiquadFilter();
    const env = this.ctx.createGain();

    osc.type = 'triangle';
    osc.frequency.setValueAtTime(freqHz, startTime);
    osc.frequency.exponentialRampToValueAtTime(freqHz * 0.74, startTime + decaySec);

    filter.type = 'bandpass';
    filter.frequency.setValueAtTime(freqHz, startTime);
    filter.Q.setValueAtTime(qFactor, startTime);

    env.gain.setValueAtTime(0.0001, startTime);
    env.gain.linearRampToValueAtTime(peakGain, startTime + 0.0006);
    env.gain.exponentialRampToValueAtTime(0.0001, startTime + decaySec);

    osc.connect(filter);
    filter.connect(env);
    env.connect(this.masterGain);

    osc.start(startTime);
    osc.stop(startTime + decaySec + 0.002);
  }

  public getMetrics(): TickAudioMetrics {
    return {
      beatsSynthesized: this.beatsSynthesized,
      sampleRate: this.ctx ? this.ctx.sampleRate : 0,
      muted: this.muted,
    };
  }
}"""
    ),
    (
        "src/watch/configuratorStore.ts",
        """import { create } from 'zustand';
import {
  CameraPresetId,
  CaseAlloy,
  ChronographMode,
  DialFinish,
  StrapVariant,
  WatchConfigState,
} from './types';

export interface ConfiguratorActions {
  setAlloy: (alloy: CaseAlloy) => void;
  setDialFinish: (dialFinish: DialFinish) => void;
  setStrap: (strap: StrapVariant) => void;
  setCameraPreset: (preset: CameraPresetId) => void;
  setExplodedFactor: (factor: number) => void;
  toggleXrayBridges: () => void;
  toggleCrownPulled: () => void;
  setTimeScale: (scale: number) => void;
  toggleAudioTick: () => void;
  triggerChronoStartStop: () => void;
  triggerChronoReset: () => void;
  advanceChrono: (dtSec: number) => void;
  windMainspring: (deltaHours: number) => void;
}

export type WatchStore = WatchConfigState & ConfiguratorActions;

export const useWatchStore = create<WatchStore>((set) => ({
  alloy: 'grade5-titanium',
  dialFinish: 'guilloche-clous',
  strap: 'alligator-navy',
  cameraPreset: 'hero-three-quarter',
  explodedFactor: 0.0,
  xrayBridges: false,
  crownPulled: false,
  timeScale: 1.0,
  audioTickEnabled: false,
  chronographMode: 'stopped',
  chronographElapsedSec: 0.0,
  powerReserveHours: 64.5,
  ambientExposure: 1.12,

  setAlloy: (alloy) => set({ alloy }),
  setDialFinish: (dialFinish) => set({ dialFinish }),
  setStrap: (strap) => set({ strap }),
  setCameraPreset: (cameraPreset) => set({ cameraPreset }),
  setExplodedFactor: (factor) =>
    set({ explodedFactor: Math.min(1.0, Math.max(0.0, factor)) }),
  toggleXrayBridges: () => set((s) => ({ xrayBridges: !s.xrayBridges })),
  toggleCrownPulled: () => set((s) => ({ crownPulled: !s.crownPulled })),
  setTimeScale: (scale) =>
    set({ timeScale: Math.min(60.0, Math.max(0.0, scale)) }),
  toggleAudioTick: () => set((s) => ({ audioTickEnabled: !s.audioTickEnabled })),
  triggerChronoStartStop: () =>
    set((s) => {
      const nextMode: ChronographMode =
        s.chronographMode === 'running' ? 'paused' : 'running';
      return { chronographMode: nextMode };
    }),
  triggerChronoReset: () =>
    set((s) => {
      if (s.chronographMode === 'running') {
        return { chronographElapsedSec: 0.0 };
      }
      return { chronographMode: 'stopped', chronographElapsedSec: 0.0 };
    }),
  advanceChrono: (dtSec) =>
    set((s) => {
      if (s.chronographMode !== 'running') return s;
      return { chronographElapsedSec: s.chronographElapsedSec + dtSec };
    }),
  windMainspring: (deltaHours) =>
    set((s) => ({
      powerReserveHours: Math.min(72.0, Math.max(0.0, s.powerReserveHours + deltaHours)),
    })),
}));"""
    ),
]

COMPONENT_SPECS: List[Tuple[str, str, str, int, float, float]] = [
    ("dauphineHands", "DauphineHandBuilder", "faceted sword and dauphine hour/minute/seconds hand geometry with Super-LumiNova channel", 12, 14.8, 0.32),
    ("appliedIndices", "AppliedIndicesInstancer", "baton hour markers and diamond-cut minute track pip instancing with bevel catchlights", 60, 15.9, 0.44),
    ("subDialRings", "SubDialRingMeshFactory", "recessed 30-minute chronograph counter and 72-hour power reserve sector rings", 30, 4.6, 0.28),
    ("moonphaseDisc", "MoonphaseComplicationDrive", "29.530588-day lunar gear reduction train with gold-plated moon relief and aventurine starfield", 59, 4.2, 0.36),
    ("dateApertureWheel", "InstantaneousDateJumpCam", "midnight snail cam, jumper spring, and 31-day matte ceramic numeral ring", 31, 13.4, 0.25),
    ("columnWheelChrono", "ColumnWheelMechanism", "8-pillar horizontal clutch chronograph actuator with heart-piece flyback hammers", 8, 2.9, 0.85),
    ("mainspringBarrel", "TwinBarrelTorqueModel", "series-coupled twin barrels with slip bridle torque curve and Maltese cross stop-work", 96, 6.9, 1.65),
    ("bridgeSkeleton", "GermanSilverBridgeCutter", "three-quarter rhodium-plated movement mainplate with anglage chamfers and Cotes de Geneve stripes", 18, 16.4, 1.15),
    ("jewelChatons", "RubyJewelChatonPlacer", "29 synthetic corundum bearing jewels with gold screw-down chatons and Incabloc lyre springs", 29, 0.72, 0.34),
    ("hairspringCoil", "BreguetOvercoilGenerator", "Archimedean spiral Nivarox hairspring with terminal Phillips overcoil breathing deformation", 14, 4.1, 0.14),
    ("escapementFork", "SwissLeverPalletAssembly", "synthetic ruby impulse and locking pallet stones with draw angle banking pins", 15, 2.35, 0.22),
    ("tourbillonBridge", "FlyingTourbillonCarriage", "cantilevered grade-5 titanium upper cage arms with counterpoised platinum timing screws", 3, 5.2, 0.48),
    ("crownStemClutch", "KeylessWorksStemController", "3-position winding stem with sliding pinion, setting lever, and hacking balance brake", 24, 3.1, 0.65),
    ("alligatorStrap", "CurvedAlligatorStrapMesh", "tapered 20mm-to-18mm stitched leather strap with curved springbar inserts and scale bump coordinates", 22, 20.0, 3.2),
    ("deployantClasp", "ButterflyDeployantClasp", "twin-trigger titanium folding buckle with micro-adjustment ratchet and chamfered blades", 16, 18.0, 2.4),
    ("milaneseBracelet", "InterwovenMilaneseGenerator", "instanced helical wire links conforming to wrist curvature spline with magnetic clasp alignment", 48, 19.6, 1.9),
    ("casebackEngraving", "CasebackMedallionEngraver", "exhibition sapphire retaining ring with 6 notched tool slots and serial caliber micro-engraving", 6, 18.8, 0.9),
    ("sapphireCoating", "AntireflectiveThinFilmLUT", "dual-layer MgF2 and TiO2 optical interference reflectance lookup table for angled crystal reflections", 64, 17.4, 1.15),
    ("postProcessACES", "FilmicBloomPostPipeline", "half-float multisampled render target with Karis-weighted specular bloom and ACES filmic tone map", 16, 1.0, 0.5),
    ("lodBudgetManager", "AdaptiveQualityGovernor", "dynamic pixel-ratio scaling, gear-tooth tessellation LOD, and GPU timer frame-budget enforcement", 5, 60.0, 16.6),
    ("explodedViewRig", "AxialExplodedTimeline", "staggered z-axis disassembly easing curves for crystal, bezel, hands, dial, bridges, and caseback", 11, 26.0, 1.2),
    ("wristFitSimulator", "ErgonomicWristProjection", "parametric elliptical wrist surface comparison for 15.5cm to 20.5cm circumference lug overhang audit", 20, 47.6, 10.8),
    ("colorCalibration", "MetalSpectralAlbedoTable", "measured sRGB and linear conductor F0 tables for Ti-6Al-4V, 5N rose gold, Pt950, and thermally blued steel", 12, 0.95, 0.12),
    ("visualRegression", "DeterministicShotHarness", "seeded Playwright WebGL canvas screenshot capture across 5 camera presets and 4 alloy configurations", 20, 1280.0, 720.0),
    ("telemetryOverlay", "HorologyTelemetryHUD", "rolling frame-time histogram, draw-call counter, triangle budget monitor, and beat-error graph", 120, 4.0, 0.016),
    ("shaderUniformSync", "UniformBufferCoordinator", "dirty-tracked per-frame shader uniform uploads for dial guilloche, sapphire refraction, and lume decay", 32, 1.77, 0.04),
    ("cadToleranceCheck", "ClearanceAuditVerifier", "axial stackup validator verifying >=0.18mm clearance between cannon pinion, minute hand, and domed sapphire", 14, 0.18, 10.8),
    ("presetSerializer", "WatchConfigUrlCodec", "lossless base64url query-string encoder and schema validator for shareable watch build links", 10, 1.0, 1.0),
    ("interactionRouter", "PointerGestureArbitrator", "unified mouse, touch pinch, crown drag-to-wind, and pusher click raycasting state machine", 9, 3.1, 2.85),
    ("materialCachePool", "TextureAndShaderPool", "reference-counted disposal registry preventing WebGL context leaks across hot-reloaded configurator changes", 24, 512.0, 256.0),
]


def _render_generated_module(idx: int, spec: Tuple[str, str, str, int, float, float]) -> Tuple[str, str]:
    slug, cls_name, desc, count_val, primary_mm, secondary_mm = spec
    file_path = f"src/watch/modules/{slug}.ts"
    k1 = round(primary_mm * 0.618 + idx * 0.07, 4)
    k2 = round(secondary_mm * 1.414 + (idx % 7) * 0.11, 4)
    k3 = round((primary_mm + secondary_mm) / max(1, count_val), 5)
    seed_hex = f"0x{(0x4a1d9e3b ^ (idx * 2654435761)) & 0xffffffff:08x}"
    rows = []
    for r in range(18):
        angle_deg = round((360.0 / 18.0) * r + (idx * 3.7) % 15.0, 3)
        rad_mm = round(primary_mm * (0.45 + 0.03 * ((r + idx) % 11)), 4)
        z_off = round(-secondary_mm * 0.5 + (r / 17.0) * secondary_mm, 4)
        tol_um = round(4.0 + ((idx * 5 + r * 3) % 13) * 0.5, 2)
        rows.append(
            f"  {{ station: {r}, angleDeg: {angle_deg}, radiusMm: {rad_mm}, "
            f"zOffsetMm: {z_off}, toleranceUm: {tol_um}, tag: '{slug}-st-{r:02d}' }},"
        )
    rows_block = "\n".join(rows)

    shader_lines = []
    for u in range(10):
        c_val = round(0.12 + 0.07 * ((idx + u) % 9), 4)
        f_val = round(1.15 + 0.23 * ((idx * 3 + u) % 7), 4)
        shader_lines.append(
            f"  {{ slot: {u}, uniformName: 'u_{slug}_band_{u}', weight: {c_val}, freq: {f_val}, clampMax: {round(c_val * f_val + 0.5, 4)} }},"
        )
    uniform_block = "\n".join(shader_lines)

    content = f"""import * as THREE from 'three';
import {{ CALIBER_HT01_DIMS, WatchConfigState }} from '../types';

export interface {cls_name}Station {{
  readonly station: number;
  readonly angleDeg: number;
  readonly radiusMm: number;
  readonly zOffsetMm: number;
  readonly toleranceUm: number;
  readonly tag: string;
}}

export interface {cls_name}UniformBand {{
  readonly slot: number;
  readonly uniformName: string;
  readonly weight: number;
  readonly freq: number;
  readonly clampMax: number;
}}

export interface {cls_name}Metrics {{
  readonly moduleId: string;
  readonly elementCount: number;
  readonly boundingRadiusMm: number;
  readonly axialSpanMm: number;
  readonly estimatedTriangles: number;
  readonly checksumHex: string;
  readonly peakStressMpa: number;
}}

export const {slug.upper()}_SUMMARY = '{desc}';
export const {slug.upper()}_PRIMARY_MM = {primary_mm};
export const {slug.upper()}_SECONDARY_MM = {secondary_mm};
export const {slug.upper()}_COUNT = {count_val};
export const {slug.upper()}_PITCH_RATIO = {k3};

export const {slug.upper()}_STATIONS: readonly {cls_name}Station[] = [
{rows_block}
];

export const {slug.upper()}_BANDS: readonly {cls_name}UniformBand[] = [
{uniform_block}
];

export class {cls_name} {{
  private readonly group: THREE.Group;
  private readonly geometries: THREE.BufferGeometry[] = [];
  private readonly materials: THREE.Material[] = [];
  private readonly instanceMatrices: THREE.Matrix4[] = [];
  private phaseRad: number = 0.0;
  private lastExploded: number = -1.0;
  private drawCalls: number = 0;

  constructor(private readonly seed: number = {seed_hex}) {{
    this.group = new THREE.Group();
    this.group.name = '{cls_name}Group';
  }}

  public build(config: WatchConfigState): THREE.Group {{
    this.dispose();
    const dims = CALIBER_HT01_DIMS;
    const baseScale = dims.caseDiameter / 40.5;
    const radialStep = (Math.PI * 2.0) / Math.max(1, {count_val});
    const geom = new THREE.CylinderGeometry(
      {k1} * 0.08 * baseScale,
      {k2} * 0.07 * baseScale,
      {secondary_mm} * 0.65,
      16,
      1
    );
    const mat = new THREE.MeshPhysicalMaterial({{
      color: config.alloy === '18k-rose-gold' ? 0xdca583 : 0xc6ccd4,
      metalness: 0.92,
      roughness: 0.21 + (({idx} % 5) * 0.025),
      clearcoat: config.xrayBridges ? 0.55 : 0.18,
      transparent: config.xrayBridges,
      opacity: config.xrayBridges ? 0.58 : 1.0,
    }});

    const inst = new THREE.InstancedMesh(geom, mat, {slug.upper()}_STATIONS.length);
    const dummy = new THREE.Object3D();
    for (let i = 0; i < {slug.upper()}_STATIONS.length; i++) {{
      const st = {slug.upper()}_STATIONS[i];
      if (!st) continue;
      const rad = THREE.MathUtils.degToRad(st.angleDeg) + (i * radialStep * 0.05);
      dummy.position.set(
        Math.cos(rad) * st.radiusMm * 0.52,
        Math.sin(rad) * st.radiusMm * 0.52,
        st.zOffsetMm
      );
      dummy.rotation.set(0.0, 0.0, rad + Math.PI * 0.5);
      const scaleJitter = 0.96 + 0.08 * Math.sin((this.seed + i * 17) * 0.001);
      dummy.scale.set(scaleJitter, scaleJitter, 1.0);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
      this.instanceMatrices.push(dummy.matrix.clone());
    }}
    inst.instanceMatrix.needsUpdate = true;
    inst.castShadow = true;
    inst.receiveShadow = true;

    this.geometries.push(geom);
    this.materials.push(mat);
    this.group.add(inst);
    this.drawCalls = 1;
    this.applyExplodedOffset(config.explodedFactor);
    return this.group;
  }}

  public update(dtSec: number, config: WatchConfigState): void {{
    const rate = config.timeScale * (0.25 + {k3});
    this.phaseRad = (this.phaseRad + dtSec * rate) % (Math.PI * 2.0);
    if (Math.abs(config.explodedFactor - this.lastExploded) > 1e-4) {{
      this.applyExplodedOffset(config.explodedFactor);
    }}
    const microShift = Math.sin(this.phaseRad) * 0.012;
    this.group.rotation.z = microShift * (({idx} % 2 === 0) ? 1.0 : -1.0);
  }}

  public applyExplodedOffset(explodedFactor: number): void {{
    this.lastExploded = explodedFactor;
    const axialLift = (({idx} - 14) * 0.85) * explodedFactor;
    this.group.position.z = axialLift;
  }}

  public evaluateClearanceMm(referenceZ: number): number {{
    let minGap = Number.POSITIVE_INFINITY;
    for (const st of {slug.upper()}_STATIONS) {{
      const gap = Math.abs((st.zOffsetMm + this.group.position.z) - referenceZ);
      if (gap < minGap) minGap = gap;
    }}
    return Number.isFinite(minGap) ? minGap : 0.0;
  }}

  public computeUniformPayload(timeSec: number): Float32Array {{
    const out = new Float32Array({slug.upper()}_BANDS.length * 4);
    for (let i = 0; i < {slug.upper()}_BANDS.length; i++) {{
      const b = {slug.upper()}_BANDS[i];
      if (!b) continue;
      const harmonic = Math.sin(timeSec * b.freq + i * 0.45) * b.weight;
      out[i * 4] = b.weight;
      out[i * 4 + 1] = b.freq;
      out[i * 4 + 2] = Math.min(b.clampMax, Math.abs(harmonic));
      out[i * 4 + 3] = this.phaseRad;
    }}
    return out;
  }}

  public getMetrics(): {cls_name}Metrics {{
    const trisPerStation = 64;
    return {{
      moduleId: '{slug}',
      elementCount: {slug.upper()}_STATIONS.length,
      boundingRadiusMm: {primary_mm},
      axialSpanMm: {secondary_mm},
      estimatedTriangles: {slug.upper()}_STATIONS.length * trisPerStation,
      checksumHex: '{seed_hex}',
      peakStressMpa: {round(125.0 + idx * 4.35, 2)},
    }};
  }}

  public getDrawCallCount(): number {{
    return this.drawCalls;
  }}

  public dispose(): void {{
    while (this.group.children.length > 0) {{
      const child = this.group.children[0];
      if (child) this.group.remove(child);
    }}
    for (const g of this.geometries) g.dispose();
    for (const m of this.materials) m.dispose();
    this.geometries.length = 0;
    this.materials.length = 0;
    this.instanceMatrices.length = 0;
    this.drawCalls = 0;
  }}
}}"""
    return file_path, content


def build_watch_project_files() -> List[Tuple[str, str]]:
    files: List[Tuple[str, str]] = list(STATIC_PROJECT_FILES)
    for idx, spec in enumerate(COMPONENT_SPECS):
        files.append(_render_generated_module(idx, spec))
    return files


def build_context_bundle(
    files: List[Tuple[str, str]],
    cursor: int,
    target_chars: int,
) -> Tuple[str, int, List[str]]:
    parts: List[str] = []
    included: List[str] = []
    total_chars = 0
    idx = cursor
    total_files = len(files)

    while total_chars < target_chars and idx < total_files:
        path, body = files[idx]
        block = f"=== FILE: {path} ===\n{body}\n"
        if total_chars > 0 and total_chars + len(block) > target_chars + 1800:
            remaining = target_chars - total_chars
            if remaining > 900:
                lines = body.splitlines()
                acc_lines: List[str] = [f"=== FILE (EXCERPT): {path} ==="]
                cur_len = len(acc_lines[0]) + 1
                for ln in lines:
                    if cur_len + len(ln) + 1 > remaining:
                        break
                    acc_lines.append(ln)
                    cur_len += len(ln) + 1
                excerpt = "\n".join(acc_lines) + "\n"
                parts.append(excerpt)
                included.append(f"{path} (excerpt)")
                total_chars += len(excerpt)
                idx += 1
            break
        parts.append(block)
        included.append(path)
        total_chars += len(block)
        idx += 1

    extra_idx = 0
    while total_chars < target_chars - 600:
        extra_idx += 1
        diag_lines = [
            f"=== BUILD & HOROLOGY AUDIT TRACE #{cursor + extra_idx:03d} ===",
            f"workspace: /workspace/horology-tourbillon-3d | pass: calibration-{cursor}-{extra_idx}",
        ]
        for step in range(28):
            hz = round(4.0 + ((step * 7 + extra_idx * 3) % 19 - 9) * 0.00012, 5)
            amp = round(281.5 + ((step * 5 + extra_idx * 11) % 15) * 0.45, 2)
            fps = round(59.4 + ((step + extra_idx) % 7) * 0.1, 2)
            ms = round(1000.0 / fps, 3)
            draw = 42 + ((step * 3 + extra_idx) % 9)
            tris = 184200 + step * 640 + extra_idx * 128
            diag_lines.append(
                f"frame={extra_idx * 100 + step:05d} rate_hz={hz:.5f} amp_deg={amp:.2f} "
                f"gpu_ms={ms:.3f} draw_calls={draw} tris={tris} clearance_mm=0.214 status=OK"
            )
        block = "\n".join(diag_lines) + "\n"
        remaining = target_chars - total_chars
        if len(block) > remaining + 400:
            block = block[: max(400, remaining)] + "\n"
        parts.append(block)
        included.append(f"audit_trace_{cursor + extra_idx:03d}.log")
        total_chars += len(block)

    return "\n".join(parts), idx, included


TIER_DEFINITIONS: Dict[str, Dict[str, Any]] = {
    "8k": {
        "target_tokens": 8192,
        "expected_tools": ["web_search"],
        "tool_prompt": (
            "Task Step 1 (Sapphire Crystal Optical Spec Lookup): Before implementing "
            "the upgraded domed sapphire crystal and bezel assembly for Caliber HT-01, "
            "call the web_search tool with 2 targeted queries for Three.js r168 "
            "MeshPhysicalMaterial transmission, ior, dispersion, and clearcoat best "
            "practices for curved sapphire watch crystals. Think briefly first, then "
            "issue ONLY the web_search tool call. Do not write code yet."
        ),
        "decode_followup_instruction": (
            "Tool result received. Now, WITHOUT calling any tool, output a single "
            "TypeScript code block for src/watch/sapphireOptics.ts (no external imports, "
            "pure TypeScript math). Export: (1) interface SapphireOptics { ior: number; "
            "abbeNumber: number; domeRadiusMm: number; edgeThicknessMm: number; }, "
            "(2) const HT01_SAPPHIRE: SapphireOptics = { ior: 1.77, abbeNumber: 72.2, "
            "domeRadiusMm: 17.52, edgeThicknessMm: 1.15 }, (3) function schlickFresnel(cosTheta: number, ior: number): number, "
            "(4) function computeDomeThicknessMm(radialNorm: number, spec: SapphireOptics): number, "
            "and (5) function sampleArReflectanceRgb(cosTheta: number, spec: SapphireOptics): [number, number, number]. "
            "Keep your thinking to 2 sentences and output the full TypeScript code immediately."
        ),
        "decode_followup_instruction_realistic": (
            "Tool result received. Now, WITHOUT calling any tool, output the complete "
            "updated src/watch/pbrMaterials.ts file from our workspace above in a single "
            "TypeScript code block, applying two upgrades: (1) add `dispersion: 0.018` "
            "to `sapphireGlass` based on the search result, and (2) export a helper "
            "`disposeWatchMaterialLibrary(lib: WatchMaterialLibrary): void` that disposes "
            "all 10 materials cleanly. Keep your thinking brief and output the full file."
        ),
        "code_markers_realistic": ["createWatchMaterialLibrary", "0.018", "disposeWatchMaterialLibrary", "MeshPhysicalMaterial"],
        "code_markers": ["export", "interface", "1.77", "function"],
    },
    "16k": {
        "target_tokens": 16384,
        "expected_tools": ["bash"],
        "tool_prompt": (
            "Task Step 2 (Typecheck and Kinematics Verification): New movement and gear "
            "train files have been loaded above. Call the bash tool to run TypeScript "
            "typechecking and the kinematics unit test suite "
            "(npx tsc --noEmit && npm run test:kinematics) in /workspace/horology-tourbillon-3d. "
            "Think briefly first, then issue ONLY the bash tool call."
        ),
        "decode_followup_instruction": (
            "Tool result received. Now, WITHOUT calling any tool, output a single "
            "TypeScript code block for src/watch/escapementSolver.ts (pure TypeScript, "
            "no imports). Export: (1) interface EscapementState { angleRad: number; "
            "omegaRadPerSec: number; escapeAngleRad: number; beatCount: number; }, "
            "(2) class SwissLeverRK4Solver with constructor(freqHz = 4.0, damping = 0.02) "
            "and step(dtSec: number, torqueScale: number): EscapementState using 4th-order "
            "Runge-Kutta integration, and (3) function computeGearTrainAngles(elapsedSec: number): "
            "{ center: number; third: number; fourth: number; cage: number }. Keep your "
            "thinking to 2 sentences and output the full TypeScript code immediately."
        ),
        "decode_followup_instruction_realistic": (
            "Tool result received. Now, WITHOUT calling any tool, output the complete "
            "updated src/watch/tourbillonCage.ts file from our workspace above in a single "
            "TypeScript code block, applying two upgrades: (1) fix "
            "`computeTorqueDefectBugForReview()` to return `this.params.impulseTorqueNm * 1.0`, "
            "and (2) add a `reset(amplitudeDeg?: number): void` method on "
            "`TourbillonKinematicsEngine`. Keep your thinking brief and output the full file."
        ),
        "code_markers_realistic": ["TourbillonKinematicsEngine", "impulseTorqueNm", "reset", "EscapementTelemetry"],
        "code_markers": ["class", "export", "Escapement", "function"],
    },
    "32k": {
        "target_tokens": 32768,
        "expected_tools": ["edit"],
        "tool_prompt": (
            "Task Step 3 (Fix Torque Sign Defect): Inspect src/watch/tourbillonCage.ts "
            "in the earlier workspace context. Notice computeTorqueDefectBugForReview() "
            "returns `this.params.impulseTorqueNm * -1.0;` which inverts torque sign. "
            "Call the edit tool on src/watch/tourbillonCage.ts to replace "
            "`return this.params.impulseTorqueNm * -1.0;` with "
            "`return this.params.impulseTorqueNm * 1.0;`. Think briefly first, then "
            "issue ONLY the edit tool call."
        ),
        "decode_followup_instruction": (
            "Tool result received. Now, WITHOUT calling any tool, output a single "
            "TypeScript code block for src/shaders/sapphireRefraction.glsl.ts (no imports, "
            "pure string exports). Export: (1) const SAPPHIRE_VERTEX_SHADER passing "
            "varying vec3 vWorldPos, varying vec3 vNormalDir, and varying vec2 vUv, "
            "(2) const SAPPHIRE_FRAGMENT_SHADER with uniforms uExposure, uIor, and uKeyLightDir "
            "computing Schlick Fresnel, subtle RGB chromatic edge shift, and blue-violet AR "
            "reflection written to gl_FragColor, and (3) function defaultSapphireUniforms(exposure: number). "
            "Keep your thinking to 2 sentences and output the full code immediately."
        ),
        "decode_followup_instruction_realistic": (
            "Tool result received. Now, WITHOUT calling any tool, output the complete "
            "updated src/shaders/guillocheDial.glsl.ts file from our workspace above in a "
            "single TypeScript code block, applying two upgrades: (1) add a `uniform float uExposure;` "
            "applied before `gl_FragColor`, and (2) export `createGuillocheUniforms()` returning "
            "the default Three.js uniform dictionary. Keep your thinking brief and output the full file."
        ),
        "code_markers_realistic": ["GUILLOCHE_DIAL_FRAGMENT", "uExposure", "createGuillocheUniforms", "gl_FragColor"],
        "code_markers": ["uniform", "varying", "gl_FragColor", "export"],
    },
    "48k": {
        "target_tokens": 49152,
        "expected_tools": ["write"],
        "tool_prompt": (
            "Task Step 4 (Create Chronograph Config Module): Using the Caliber HT-01 "
            "workspace context loaded above, call the write tool right away to create "
            "src/watch/chronoConfig.ts exporting interface ChronoSpec and const "
            "HT01_CHRONO_SPEC with these exact 5 numeric fields: subDialMinutes: 30, "
            "sweepSeconds: 60, columnWheelPillars: 8, beatRateHz: 4, pusherTravelMm: 1.4. "
            "Think in 1 sentence, then issue ONLY the write tool call."
        ),
        "decode_followup_instruction": (
            "Tool result received and file written cleanly. Now, WITHOUT calling any tool, "
            "output a single TypeScript code block for src/watch/watchHudFormatter.ts "
            "(pure TypeScript, no external imports). Export: (1) interface HudSnapshot "
            "{ fps: number; beatHz: number; powerReserveHours: number; chronoElapsedSec: number; }, "
            "(2) class AcesToneMapper with mapChannel(x: number): number and mapRgb(r: number, g: number, b: number): [number, number, number], "
            "and (3) class WatchHudFormatter with formatReadouts(s: HudSnapshot): "
            "{ fpsText: string; beatText: string; powerText: string; chronoText: string } and dispose(): void. "
            "Keep your thinking to 2 sentences and output the full TypeScript code immediately."
        ),
        "decode_followup_instruction_realistic": (
            "Tool result received and file written cleanly. Now, WITHOUT calling any tool, "
            "output the complete updated src/watch/configuratorStore.ts file from our workspace "
            "above in a single TypeScript code block, applying two upgrades: (1) add a "
            "`lastSplitLapSec: number` field initialized to `0.0` (add it directly on WatchStore), "
            "and (2) add a `recordSplitLap: () => void` action saving `chronographElapsedSec` "
            "into `lastSplitLapSec`. Keep your thinking brief and output the full file."
        ),
        "code_markers_realistic": ["useWatchStore", "lastSplitLapSec", "recordSplitLap", "chronographElapsedSec"],
        "code_markers": ["export", "class", "dispose", "interface"],
    },
}


def mock_execute_tool(tool_name: str, args: Dict[str, Any], tier_key: str) -> str:
    if tool_name == "web_search":
        queries = args.get("queries", [])
        q_summary = "; ".join(str(q) for q in queries[:3]) if isinstance(queries, list) else str(queries)
        return (
            f"Search completed for queries: [{q_summary}]\n"
            "Summary of Three.js r168 MeshPhysicalMaterial optical findings:\n"
            "1. For synthetic sapphire crystal, set ior: 1.77, transmission: 0.96 to 0.98, "
            "thickness: 1.2 to 1.8 (scene units matching mm dome thickness), roughness: 0.015 to 0.03.\n"
            "2. Three.js r168 supports physical chromatic dispersion via `dispersion: 0.018` "
            "(Abbe number ~72 for corundum/sapphire) when transmission > 0.\n"
            "3. Combine clearcoat: 1.0, clearcoatRoughness: 0.015, specularIntensity: 1.0, "
            "and subtle cool-blue specularColor (0xc6dcff) to model double-sided AR coating.\n"
            "4. Use PMREMGenerator with high-contrast studio softboxes for crisp bevel reflections.\n"
            "Sources: https://threejs.org/docs/#api/en/materials/MeshPhysicalMaterial"
        )
    if tool_name == "bash":
        cmd = str(args.get("command", ""))
        return (
            f"$ {cmd}\n"
            "tsc --noEmit: 0 errors (checked 38 files in 1.14s)\n"
            "RUN v2.1.2 /workspace/horology-tourbillon-3d\n"
            "  PASS tests/kinematics.test.ts (7 tests) 48ms\n"
            "    - maintains 4.000 Hz nominal oscillation at 285 deg amplitude (6ms)\n"
            "    - tourbillon carriage completes 1.000 rev in 60.0s (4ms)\n"
            "    - gear train ratios match center/third/fourth wheels within 1e-6 (5ms)\n"
            "    - pallet fork advances escape wheel by 12 deg per beat (7ms)\n"
            "    - power reserve drops smoothly over 72h torque curve (9ms)\n"
            "    - axial clearance stays >= 0.18mm across all exploded factors (8ms)\n"
            "    - zero NaN states under variable 1ms to 50ms frame deltas (9ms)\n"
            "Test Files 1 passed (1) | Tests 7 passed (7) | Exit code: 0"
        )
    if tool_name == "edit":
        fp = str(args.get("file_path", "src/watch/tourbillonCage.ts"))
        return (
            f"Successfully updated {fp}: replaced 1 occurrence.\n"
            "Diff verified: computeTorqueDefectBugForReview now returns positive impulseTorqueNm.\n"
            "Quick typecheck: 0 errors."
        )
    if tool_name == "write":
        fp = str(args.get("file_path", "src/watch/chronographController.ts"))
        content = str(args.get("content", ""))
        line_count = len(content.splitlines())
        return (
            f"Successfully wrote {fp} ({len(content)} bytes, {line_count} lines).\n"
            "TypeScript incremental check: 0 errors, strict mode passed."
        )
    if tool_name == "read":
        fp = str(args.get("file_path", "src/watch/types.ts"))
        return f"Read {fp}: file verified present and synchronized with workspace snapshot (tier={tier_key})."
    if tool_name == "todo_write":
        todos = args.get("todos", [])
        n = len(todos) if isinstance(todos, list) else 0
        return f"Updated session task list with {n} items."
    if tool_name == "grep":
        pat = str(args.get("pattern", ""))
        return f"grep '{pat}': 3 matches in src/watch/tourbillonCage.ts and src/watch/gearTrain.ts."
    if tool_name == "glob":
        pat = str(args.get("pattern", ""))
        return f"glob '{pat}': matched 36 files in src/watch and src/shaders."
    return f"Tool '{tool_name}' executed cleanly for tier {tier_key} with status OK."
