import { useEffect, useRef, useState } from 'react';
import * as tf from '@tensorflow/tfjs';
import { buildModel, EpochLog, evaluate, predictChip, trainModel } from './sim/model';
import { buildChipSet, CHIP, chipToImageData, CLASSES, PlatformClass, renderChip } from './sim/synth';

type Phase = 'untrained' | 'training' | 'trained';

interface Contact {
  cls: PlatformClass;
  chip: Float32Array;
  gx: number;
  gy: number;
}

const SCENE_COLS = 5;
const SCENE_ROWS = 3;
const CELL = 104;

export default function App() {
  const [phase, setPhase] = useState<Phase>('untrained');
  const [logs, setLogs] = useState<EpochLog[]>([]);
  const [matrix, setMatrix] = useState<number[][] | null>(null);
  const [testAcc, setTestAcc] = useState<number | null>(null);
  const [backend, setBackend] = useState('');
  const [params, setParams] = useState(0);
  const modelRef = useRef<tf.LayersModel>();
  const [contacts, setContacts] = useState<Contact[]>([]);
  const sceneRef = useRef<HTMLCanvasElement>(null);
  const chipCanvas = useRef<HTMLCanvasElement>(document.createElement('canvas'));

  useEffect(() => {
    tf.ready().then(() => setBackend(tf.getBackend()));
    chipCanvas.current.width = CHIP;
    chipCanvas.current.height = CHIP;
    regenScene();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const regenScene = () => {
    const cs: Contact[] = [];
    let idx = 0;
    for (let gy = 0; gy < SCENE_ROWS; gy++) {
      for (let gx = 0; gx < SCENE_COLS; gx++) {
        const cls = CLASSES[Math.floor(Math.random() * CLASSES.length)];
        cs.push({ cls, chip: renderChip(cls), gx, gy });
        idx++;
      }
    }
    setContacts(cs);
  };

  const train = async () => {
    setPhase('training');
    setLogs([]);
    setMatrix(null);
    setTestAcc(null);
    await new Promise((r) => setTimeout(r, 30));
    const trainDs = buildChipSet(300);
    const valDs = buildChipSet(60);
    const model = buildModel();
    modelRef.current = model;
    let p = 0;
    model.weights.forEach((w) => (p += w.shape.reduce((a: number, b) => a * (b ?? 1), 1)));
    setParams(p);
    await trainModel(model, trainDs, valDs, 12, (l) => setLogs((prev) => [...prev, l]));
    const testDs = buildChipSet(120);
    const { matrix: m, acc } = evaluate(model, testDs);
    setMatrix(m);
    setTestAcc(acc);
    setPhase('trained');
  };

  // Render the scene + classifier output.
  useEffect(() => {
    const canvas = sceneRef.current;
    if (!canvas) return;
    const W = SCENE_COLS * CELL;
    const H = SCENE_ROWS * CELL;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    canvas.style.width = '100%';
    canvas.style.aspectRatio = `${W} / ${H}`;
    const ctx = canvas.getContext('2d')!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#060a12';
    ctx.fillRect(0, 0, W, H);
    ctx.imageSmoothingEnabled = false;

    const cctx = chipCanvas.current.getContext('2d')!;
    const model = modelRef.current;

    for (const c of contacts) {
      cctx.putImageData(chipToImageData(c.chip), 0, 0);
      const px = c.gx * CELL;
      const py = c.gy * CELL;
      const pad = 10;
      ctx.drawImage(chipCanvas.current, px + pad, py + pad, CELL - 2 * pad, CELL - 2 * pad - 14);

      if (model) {
        const probs = predictChip(model, c.chip);
        let best = 0;
        for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
        const pred = CLASSES[best];
        const correct = pred === c.cls;
        const conf = probs[best];
        ctx.strokeStyle = correct ? '#4ade80' : '#f87171';
        ctx.lineWidth = 2;
        ctx.strokeRect(px + pad, py + pad, CELL - 2 * pad, CELL - 2 * pad - 14);
        ctx.font = '11px ui-monospace, monospace';
        ctx.fillStyle = correct ? '#4ade80' : '#f87171';
        ctx.fillText(`${pred} ${(conf * 100).toFixed(0)}%`, px + pad, py + CELL - pad - 2);
      } else {
        ctx.strokeStyle = '#334155';
        ctx.lineWidth = 1;
        ctx.strokeRect(px + pad, py + pad, CELL - 2 * pad, CELL - 2 * pad - 14);
        ctx.font = '10px ui-monospace, monospace';
        ctx.fillStyle = '#64748b';
        ctx.fillText('unclassified', px + pad, py + CELL - pad - 2);
      }
    }
  }, [contacts, phase]);

  const sceneAcc = (() => {
    const model = modelRef.current;
    if (!model || contacts.length === 0) return null;
    let correct = 0;
    for (const c of contacts) {
      const p = predictChip(model, c.chip);
      let best = 0;
      for (let i = 1; i < p.length; i++) if (p[i] > p[best]) best = i;
      if (CLASSES[best] === c.cls) correct++;
    }
    return correct / contacts.length;
  })();

  const last = logs[logs.length - 1];

  return (
    <div className="app">
      <header>
        <div>
          <h1>ARGUS</h1>
          <span className="subtitle">Automatic Target Recognition — browser-trained CNN on overhead imagery</span>
        </div>
        <div className="hstat">
          <Stat label="BACKEND" value={backend || '…'} />
          <Stat label="PARAMS" value={params ? params.toLocaleString() : '—'} />
          <Stat label="TEST ACC" value={testAcc !== null ? `${(testAcc * 100).toFixed(1)}%` : '—'} highlight />
          <Stat label="CLASSES" value={String(CLASSES.length)} />
        </div>
      </header>

      <div className="layout">
        <div className="left">
          <section>
            <div className="sec-head">
              <h2>Contact scene — live recognition</h2>
              <button onClick={regenScene}>↻ New scene</button>
            </div>
            <canvas ref={sceneRef} className="scene" />
            <p className="hint">
              {phase === 'trained'
                ? `Each detected chip is classified by the CNN — green box = correct, red = miss. Scene accuracy: ${sceneAcc !== null ? (sceneAcc * 100).toFixed(0) : '—'}%.`
                : 'Train the model, then every contact chip is classified in real time with predicted class + confidence.'}
            </p>
          </section>
        </div>

        <aside>
          <section>
            <div className="sec-head">
              <h2>Training</h2>
              <button className="primary" disabled={phase === 'training'} onClick={train}>
                {phase === 'training' ? 'Training…' : phase === 'trained' ? 'Retrain' : 'Train model'}
              </button>
            </div>
            <p className="hint">
              Renders ~1,800 synthetic overhead chips across {CLASSES.length} platform classes (randomized rotation,
              scale, clutter, noise) and trains a 2D CNN entirely in your browser.
            </p>
            <TrainChart logs={logs} />
            {last && (
              <div className="epoch">epoch {last.epoch}/12 · val-acc <b>{(last.valAcc * 100).toFixed(1)}%</b></div>
            )}
          </section>
          <section>
            <h2>Confusion matrix</h2>
            {matrix ? <Confusion matrix={matrix} /> : <p className="hint">Train to evaluate per-class recall.</p>}
          </section>
          <section>
            <h2>Classes</h2>
            <ul className="classes">
              {CLASSES.map((c) => (
                <li key={c}><b>{c}</b> — {classInfo(c)}</li>
              ))}
            </ul>
          </section>
        </aside>
      </div>
      <footer>
        Synthetic, unclassified overhead imagery for portfolio demonstration — procedural silhouettes, not real
        platform signatures. Built by Ryan Welch.
      </footer>
    </div>
  );
}

function classInfo(c: PlatformClass): string {
  const map: Record<PlatformClass, string> = {
    Tank: 'boxy hull + turret + gun',
    APC: 'sloped hull, no main gun',
    Artillery: 'hull + long barrel',
    Aircraft: 'fuselage + swept wings',
    Ship: 'elongated hull + superstructure',
    Truck: 'small cab + bed',
  };
  return map[c];
}

function Stat({ label, value, highlight }: { label: string; value: string; highlight?: boolean }) {
  return (
    <div className="stat">
      <span className="stat-label">{label}</span>
      <span className="stat-value" style={highlight ? { color: '#4ade80' } : undefined}>{value}</span>
    </div>
  );
}

function TrainChart({ logs }: { logs: EpochLog[] }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext('2d')!;
    const w = c.width;
    const h = c.height;
    ctx.fillStyle = '#060a12';
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = 'rgba(80,110,150,0.15)';
    ctx.fillStyle = '#475569';
    ctx.font = '9px ui-monospace, monospace';
    for (let g = 0; g <= 4; g++) {
      const y = h - (g / 4) * (h - 16) - 8;
      ctx.beginPath();
      ctx.moveTo(26, y);
      ctx.lineTo(w, y);
      ctx.stroke();
      ctx.fillText(`${g * 25}%`, 2, y + 3);
    }
    if (!logs.length) return;
    const px = (e: number) => 26 + ((e - 1) / 11) * (w - 32);
    const py = (v: number) => h - v * (h - 16) - 8;
    const line = (key: 'acc' | 'valAcc', color: string) => {
      ctx.beginPath();
      logs.forEach((l, i) => {
        const x = px(l.epoch);
        const y = py(l[key]);
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      });
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.8;
      ctx.stroke();
    };
    line('acc', '#38bdf8');
    line('valAcc', '#4ade80');
    ctx.fillStyle = '#38bdf8';
    ctx.fillText('train', 32, 12);
    ctx.fillStyle = '#4ade80';
    ctx.fillText('val', 70, 12);
  }, [logs]);
  return <canvas className="train-chart" ref={ref} width={300} height={140} />;
}

function Confusion({ matrix }: { matrix: number[][] }) {
  const sums = matrix.map((r) => r.reduce((a, b) => a + b, 0));
  return (
    <table className="confusion">
      <thead>
        <tr>
          <th></th>
          {CLASSES.map((c) => (
            <th key={c}>{c.slice(0, 4)}</th>
          ))}
        </tr>
      </thead>
      <tbody>
        {matrix.map((row, i) => (
          <tr key={i}>
            <th>{CLASSES[i].slice(0, 4)}</th>
            {row.map((v, j) => {
              const frac = sums[i] ? v / sums[i] : 0;
              const bg = i === j ? `rgba(74,222,128,${0.15 + frac * 0.7})` : `rgba(248,113,113,${frac * 0.7})`;
              return (
                <td key={j} style={{ background: v > 0 ? bg : 'transparent' }}>
                  {v > 0 ? (frac * 100).toFixed(0) : ''}
                </td>
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
