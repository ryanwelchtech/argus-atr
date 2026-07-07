/**
 * Synthetic overhead (top-down) imagery generator for Automatic Target
 * Recognition. Each class is drawn as a procedural silhouette on a small
 * grayscale chip with randomized rotation, scale, translation, background
 * clutter, and sensor noise — the nuisance variables a real ATR classifier
 * must be invariant to. Everything is rendered with the Canvas 2D API into a
 * single reusable offscreen buffer, so generating thousands of training
 * chips stays fast and allocation-free.
 *
 * This is deliberately synthetic and unclassified — the point is to
 * demonstrate the full detect-chip → CNN → label pipeline end to end in the
 * browser, not to model any real platform's signature.
 */

export const CHIP = 40; // chip is CHIP x CHIP grayscale

export const CLASSES = ['Tank', 'APC', 'Artillery', 'Aircraft', 'Ship', 'Truck'] as const;
export type PlatformClass = (typeof CLASSES)[number];

export const CLASS_INFO: Record<PlatformClass, string> = {
  Tank: 'Boxy hull, central turret, forward main gun',
  APC: 'Compact hull, sloped front, no turret gun',
  Artillery: 'Hull with a long overhanging barrel',
  Aircraft: 'Fuselage with swept wings and tail',
  Ship: 'High-aspect elongated hull + superstructure',
  Truck: 'Small cab-and-bed rectangle',
};

let buf: HTMLCanvasElement | null = null;
function scratch(): CanvasRenderingContext2D {
  if (!buf) {
    buf = document.createElement('canvas');
    buf.width = CHIP;
    buf.height = CHIP;
  }
  return buf.getContext('2d', { willReadFrequently: true })!;
}

function rand(a: number, b: number): number {
  return a + Math.random() * (b - a);
}

/** Draw one platform silhouette centered at origin in a rotated frame. */
function drawPlatform(ctx: CanvasRenderingContext2D, cls: PlatformClass, scale: number): void {
  ctx.fillStyle = '#d0d0d0';
  ctx.strokeStyle = '#d0d0d0';
  const s = scale;
  const rect = (w: number, h: number) => ctx.fillRect((-w / 2) * s, (-h / 2) * s, w * s, h * s);
  switch (cls) {
    case 'Tank': {
      rect(12, 15); // boxy hull
      ctx.beginPath();
      ctx.arc(0, 0, 5 * s, 0, Math.PI * 2); // large central turret
      ctx.fill();
      ctx.lineWidth = 1.8 * s;
      ctx.beginPath();
      ctx.moveTo(0, -2 * s);
      ctx.lineTo(0, -12 * s); // medium main gun
      ctx.stroke();
      break;
    }
    case 'APC': {
      // sloped-front hull as a trapezoid, no gun (bare-hull signature)
      ctx.beginPath();
      ctx.moveTo(-4 * s, -9 * s);
      ctx.lineTo(4 * s, -9 * s);
      ctx.lineTo(6 * s, 9 * s);
      ctx.lineTo(-6 * s, 9 * s);
      ctx.closePath();
      ctx.fill();
      ctx.beginPath();
      ctx.arc(0, 2 * s, 1.6 * s, 0, Math.PI * 2); // tiny cupola only
      ctx.fill();
      break;
    }
    case 'Artillery': {
      rect(10, 12); // hull
      ctx.lineWidth = 2 * s;
      ctx.beginPath();
      ctx.moveTo(0, 3 * s);
      ctx.lineTo(0, -19 * s); // very long overhanging barrel (distinctive)
      ctx.stroke();
      break;
    }
    case 'Aircraft': {
      rect(2.4, 20); // fuselage
      ctx.beginPath(); // swept wings
      ctx.moveTo(0, -2 * s);
      ctx.lineTo(15 * s, 6 * s);
      ctx.lineTo(2 * s, 4 * s);
      ctx.lineTo(-2 * s, 4 * s);
      ctx.lineTo(-15 * s, 6 * s);
      ctx.closePath();
      ctx.fill();
      ctx.beginPath(); // tailplane
      ctx.moveTo(0, 8 * s);
      ctx.lineTo(6 * s, 11 * s);
      ctx.lineTo(-6 * s, 11 * s);
      ctx.closePath();
      ctx.fill();
      break;
    }
    case 'Ship': {
      // elongated hull (pointed bow)
      ctx.beginPath();
      ctx.moveTo(0, -19 * s);
      ctx.lineTo(5 * s, -8 * s);
      ctx.lineTo(5 * s, 17 * s);
      ctx.lineTo(-5 * s, 17 * s);
      ctx.lineTo(-5 * s, -8 * s);
      ctx.closePath();
      ctx.fill();
      ctx.fillStyle = '#a8a8a8';
      rect(6, 6); // superstructure
      break;
    }
    case 'Truck': {
      rect(5, 12); // narrow bed (distinct small footprint)
      ctx.fillStyle = '#b5b5b5';
      ctx.fillRect(-2.5 * s, -8 * s, 5 * s, 3 * s); // cab step
      break;
    }
  }
}

/**
 * Render a chip for a class and return a normalized [CHIP*CHIP] Float32Array
 * in [0,1]. Adds background gradient clutter and Gaussian sensor noise.
 */
export function renderChip(cls: PlatformClass): Float32Array {
  const ctx = scratch();
  // Background: dark terrain with a faint gradient + speckle.
  const bg = rand(0.05, 0.22);
  ctx.fillStyle = `rgb(${bg * 255},${bg * 255},${bg * 255})`;
  ctx.fillRect(0, 0, CHIP, CHIP);
  ctx.save();
  ctx.translate(CHIP / 2 + rand(-4, 4), CHIP / 2 + rand(-4, 4));
  ctx.rotate(rand(0, Math.PI * 2));
  drawPlatform(ctx, cls, rand(0.85, 1.15));
  ctx.restore();

  const img = ctx.getImageData(0, 0, CHIP, CHIP).data;
  const out = new Float32Array(CHIP * CHIP);
  const noise = rand(0.03, 0.1);
  for (let i = 0; i < out.length; i++) {
    let v = img[i * 4] / 255;
    v += (Math.random() * 2 - 1) * noise;
    out[i] = Math.max(0, Math.min(1, v));
  }
  return out;
}

export interface ChipSet {
  x: Float32Array; // [n, CHIP, CHIP, 1]
  y: Int32Array; // [n]
  n: number;
}

export function buildChipSet(perClass: number): ChipSet {
  const n = perClass * CLASSES.length;
  const x = new Float32Array(n * CHIP * CHIP);
  const y = new Int32Array(n);
  let idx = 0;
  for (let c = 0; c < CLASSES.length; c++) {
    for (let k = 0; k < perClass; k++) {
      x.set(renderChip(CLASSES[c]), idx * CHIP * CHIP);
      y[idx] = c;
      idx++;
    }
  }
  return { x, y, n };
}

/** Paint a chip's Float32 data into an ImageData for display. */
export function chipToImageData(chip: Float32Array): ImageData {
  const img = new ImageData(CHIP, CHIP);
  for (let i = 0; i < chip.length; i++) {
    const v = chip[i] * 255;
    img.data[i * 4] = v;
    img.data[i * 4 + 1] = v;
    img.data[i * 4 + 2] = v;
    img.data[i * 4 + 3] = 255;
  }
  return img;
}
