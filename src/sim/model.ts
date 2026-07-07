import * as tf from '@tensorflow/tfjs';
import { CHIP, CLASSES, ChipSet } from './synth';

/**
 * Compact 2D CNN for chip classification (Automatic Target Recognition).
 *
 * Input:  [batch, 40, 40, 1] grayscale overhead chips
 * Output: [batch, 6] softmax over platform classes
 *
 * Two conv/pool blocks learn orientation-tolerant shape features, then a
 * dense head classifies. Small enough (~90k params) to train to strong
 * accuracy in-browser in well under a minute.
 */
export function buildModel(): tf.LayersModel {
  // Flatten (not global pooling) after three conv/pool blocks: distinguishing
  // a tank's turret+gun from an APC's bare hull or artillery's long barrel is
  // a *spatial* judgment, so we keep the feature-map layout for the dense head
  // rather than averaging it away.
  const m = tf.sequential();
  m.add(tf.layers.conv2d({ inputShape: [CHIP, CHIP, 1], filters: 16, kernelSize: 3, padding: 'same', activation: 'relu' }));
  m.add(tf.layers.maxPooling2d({ poolSize: 2 })); // 40 -> 20
  m.add(tf.layers.conv2d({ filters: 32, kernelSize: 3, padding: 'same', activation: 'relu' }));
  m.add(tf.layers.maxPooling2d({ poolSize: 2 })); // 20 -> 10
  m.add(tf.layers.conv2d({ filters: 64, kernelSize: 3, padding: 'same', activation: 'relu' }));
  m.add(tf.layers.maxPooling2d({ poolSize: 2 })); // 10 -> 5
  m.add(tf.layers.flatten());
  m.add(tf.layers.dense({ units: 96, activation: 'relu' }));
  m.add(tf.layers.dropout({ rate: 0.3 }));
  m.add(tf.layers.dense({ units: CLASSES.length, activation: 'softmax' }));
  m.compile({ optimizer: tf.train.adam(0.001), loss: 'categoricalCrossentropy', metrics: ['accuracy'] });
  return m;
}

function toTensors(ds: ChipSet): { xs: tf.Tensor4D; ys: tf.Tensor2D } {
  const xs = tf.tensor4d(ds.x, [ds.n, CHIP, CHIP, 1]);
  const ys = tf.oneHot(tf.tensor1d(ds.y, 'int32'), CLASSES.length) as tf.Tensor2D;
  return { xs, ys };
}

export interface EpochLog {
  epoch: number;
  acc: number;
  valAcc: number;
  loss: number;
}

export async function trainModel(
  model: tf.LayersModel,
  train: ChipSet,
  val: ChipSet,
  epochs: number,
  onEpoch: (l: EpochLog) => void,
): Promise<void> {
  const { xs, ys } = toTensors(train);
  const { xs: vx, ys: vy } = toTensors(val);
  try {
    await model.fit(xs, ys, {
      epochs,
      batchSize: 64,
      validationData: [vx, vy],
      shuffle: true,
      callbacks: {
        onEpochEnd: async (epoch, logs) => {
          onEpoch({
            epoch: epoch + 1,
            acc: (logs?.acc ?? logs?.accuracy ?? 0) as number,
            valAcc: (logs?.val_acc ?? logs?.val_accuracy ?? 0) as number,
            loss: logs?.loss ?? 0,
          });
          await tf.nextFrame();
        },
      },
    });
  } finally {
    xs.dispose();
    ys.dispose();
    vx.dispose();
    vy.dispose();
  }
}

export function predictChip(model: tf.LayersModel, chip: Float32Array): Float32Array {
  return tf.tidy(() => {
    const x = tf.tensor4d(chip, [1, CHIP, CHIP, 1]);
    return (model.predict(x) as tf.Tensor).dataSync() as Float32Array;
  });
}

export function evaluate(model: tf.LayersModel, ds: ChipSet): { matrix: number[][]; acc: number } {
  return tf.tidy(() => {
    const n = CLASSES.length;
    const matrix = Array.from({ length: n }, () => new Array(n).fill(0));
    const xs = tf.tensor4d(ds.x, [ds.n, CHIP, CHIP, 1]);
    const preds = (model.predict(xs) as tf.Tensor).argMax(1).dataSync();
    let correct = 0;
    for (let k = 0; k < ds.n; k++) {
      matrix[ds.y[k]][preds[k]]++;
      if (ds.y[k] === preds[k]) correct++;
    }
    return { matrix, acc: correct / ds.n };
  });
}
