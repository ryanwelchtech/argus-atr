# ARGUS — Automatic Target Recognition (browser-trained CNN)

A browser-based Automatic Target Recognition demo: synthetic overhead imagery of military platforms is generated on the fly, a 2D convolutional neural network is **trained live in your browser** to classify them, and the trained model labels every contact in a scene in real time with predicted class and confidence — green box for a correct call, red for a miss.

**Live demo:** https://argus-atr.vercel.app

![ARGUS demo](docs/demo.gif)

> Synthetic, unclassified procedural silhouettes — not real platform signatures. Portfolio demonstration only.

---

## Why this exists

Automatic Target Recognition — turning a sensor chip into a platform label — is the perception task at the heart of modern autonomous ISR (it's what Anduril's sentry towers and Ghost do). The pipeline is always the same: detect candidate objects, extract chips, and classify each with a CNN. This project implements the classify stage end to end as a network you can watch train, on data generated in the page, so the whole thing is inspectable and reproducible with zero downloads.

## High-level architecture

```mermaid
flowchart LR
    subgraph Gen["Synthetic imagery (Canvas 2D)"]
        CLS[Class + random pose] --> DRAW[Procedural silhouette<br/>rotation · scale · offset]
        DRAW --> AUG[Background clutter +<br/>sensor noise]
        AUG --> CHIP[40×40 grayscale chip]
    end
    subgraph Model["2D CNN (TensorFlow.js)"]
        CHIP --> C1[Conv 16 + Pool] --> C2[Conv 32 + Pool] --> C3[Conv 64 + Pool]
        C3 --> FL[Flatten] --> D1[Dense 96 + Dropout] --> OUT[Dense 6 softmax]
    end
    subgraph UI["Live UI (React + Canvas)"]
        OUT --> CURVE[Training curves]
        OUT --> CONF[Confusion matrix]
        OUT --> SCENE[Contact scene<br/>per-chip class + confidence boxes]
    end
```

### Module map

| Module | Responsibility |
|---|---|
| [`src/sim/synth.ts`](src/sim/synth.ts) | Procedural overhead-chip generation for 6 platform classes with pose/clutter/noise augmentation |
| [`src/sim/model.ts`](src/sim/model.ts) | 2D CNN definition, training loop, per-chip inference, confusion-matrix evaluation |
| [`src/App.tsx`](src/App.tsx) | Training controls, accuracy curves, confusion matrix, live contact-scene classification |

## Low-level technical detail

### 1. Synthetic overhead imagery

Six platform classes — **Tank, APC, Artillery, Aircraft, Ship, Truck** — are drawn as procedural top-down silhouettes with the Canvas 2D API into a reusable 40×40 offscreen buffer. Each class has a deliberately distinct signature (a tank's boxy hull + central turret + gun; artillery's long overhanging barrel; an aircraft's swept wings; a ship's high-aspect hull + superstructure), and each rendered chip randomizes the **nuisance variables** a real classifier must be invariant to: full 360° rotation, ±15% scale, sub-pixel translation, background clutter level, and additive Gaussian sensor noise. Because generation is free, there's no fixed dataset to overfit — fresh train/val/test chips are drawn each run.

### 2. The network — flatten, not global-pool

Distinguishing a tank (turret + gun) from an APC (bare hull) from artillery (long barrel) is a **spatial** judgment: *where* the bright pixels sit relative to the hull matters. An early version used global average pooling and collapsed all the vehicle classes together at ~30% accuracy, because averaging throws away exactly that spatial layout. Switching to three conv/pool blocks followed by a **flatten** into the dense head — preserving the 5×5 feature-map geometry — took accuracy from ~30% to ~90%. It's a compact ~180k-parameter model that trains in-browser in under a minute.

### 3. Training and results

Standard `model.fit` with Adam, categorical cross-entropy, batch 64, 12 epochs, yielding to the event loop each epoch so the live accuracy curve animates. Typical result: **~90% test accuracy across 6 classes** (chance = 17%). The confusion matrix tells an honest story — Aircraft, Ship, Artillery, Tank, and Truck are near-perfectly separable by their distinctive footprints, while the **APC is the hardest class** (its bare, gun-less hull is the classic ATR confusion with other boxy vehicles), exactly the kind of error a real recognizer makes.

### 4. The contact scene

The headline view renders a grid of "detected" contacts — each a fresh synthetic chip — and runs the trained CNN on every one, drawing a bounding box (green = correct, red = miss) with the predicted class and confidence. This is the operational output of an ATR stage: not a benchmark number, but a labeled scene. Regenerate scenes to watch the classifier hold up across poses and clutter, and note where it stumbles.

## Running locally

```bash
npm install
npm run dev
npm run build
```

**Things to try:** train the model, then cycle scenes and watch the boxes turn green · find the APC misclassifications in the confusion matrix · retrain and confirm the accuracy curve climbs the same way from a fresh random init and fresh data.

## Honest scope

Deliberate simplifications with clear upgrade paths: synthetic silhouettes rather than real EO/IR/SAR imagery, classification only (detection is assumed — a real system adds a region proposer or sliding-window detector), 6 classes, and a compact CNN rather than a ResNet/EfficientNet backbone. The chip → CNN → label interface is exactly where a real detector and a deeper backbone would slot in.

## License

MIT — © Ryan Welch
