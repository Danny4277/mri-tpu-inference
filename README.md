# Which chip should run brain-MRI AI? TPU vs GPU vs CPU

> We ran the same brain-MRI AI models on three kinds of computer chip and measured how fast
> each one is, what it costs, and whether it gives the same answer.

| Google TPU v6e | NVIDIA A100 GPU | Apple M4 Pro CPU |
|:---:|:---:|:---:|
| Google's chip built for AI<br/>*the chip under study* | The most common AI chip<br/>*the GPU reference* | An ordinary laptop processor<br/>*the CPU reference* |

---

## The problem

AI can outline the structures of the brain in a 3D MRI scan automatically. Hospitals and
researchers have to choose which hardware runs these models, but most benchmarks are about
chatbots and photos, not 3D medical scans.

Chips also cut corners on arithmetic to go faster. Nobody checks how much that changes a
medical result. So this project asks: **for 3D brain MRI, which chip is fastest and cheapest,
and does the choice change the answer?**

## Methods

```mermaid
flowchart LR
    S["3D brain MRI scans<br/>6 people, public data"] --> M["Same AI models,<br/>same weights everywhere"]
    M --> T["Google TPU v6e"]
    M --> G["NVIDIA A100 GPU"]
    M --> C["Apple M4 Pro CPU"]
    T --> R["Compare speed, cost<br/>and accuracy"]
    G --> R
    C --> R
    REF["Full-precision<br/>reference answer"] --> R
```

* **Two models.**
  * A small test network, made bigger step by step (1x to 8x wider).
  * A real one, MONAI's UNesT, which labels every 3D pixel of the brain as one of 133
    structures.
* **Two programming frameworks.** Google's JAX and Meta's PyTorch, so a result reflects the chip,
  not one piece of software.
* **Three measurements.** Speed, cost per hour, and how many 3D pixels change compared with a
  full-precision reference answer.

## Expected results

| We expected... | Result |
|---|---|
| AI chips to be far faster than a laptop CPU | **Confirmed** |
| Google's TPU to match or beat the GPU | **Only for larger models** |
| Google's software (JAX) to run best on Google's chip | **Confirmed** |
| The TPU's speed shortcuts to change more of the brain map | **Confirmed** |

## Key findings

### 1. AI chips are about 50x faster than a laptop
The same job takes **2.6 s on the CPU** and about **0.05 s** on either AI chip.

### 2. Which chip wins depends on model size
```mermaid
xychart-beta
    title "Time to run the test model (ms, lower is better)"
    x-axis "Model size (width)" ["1x", "2x", "4x", "8x"]
    y-axis "Milliseconds" 0 --> 300
    line [46.4, 52.8, 61.7, 90.6]
    line [39.6, 63.5, 120.4, 273.2]
```
*Flat line: TPU. Steep line: GPU.*

* The GPU is slightly faster on the smallest model.
* The TPU barely slows down as the model grows. At 8x it is **3x faster**, and **8x faster** at
  full precision.

### 3. Speed shortcuts change the brain map, and one setting fixes it
* **Default settings:** the TPU changes **0.22%** of the brain's 3D pixels compared with the
  full-precision answer, and the GPU changes **0.02%**, about **12x** fewer.
* **The TPU's `high` setting:** cuts the change to **0.002%** on all six brains, for **1.5x**
  the time.

### 4. On the real model, the GPU is still ahead
* **Whole brain:** the GPU takes **3.2 s per brain** and the TPU **8.1 s**. The GPU run is
  being repeated with the same settings as the TPU's.
* **Six different brain-segmentation models:** the TPU takes almost the same time whatever their
  size, using only about **3%** of its peak power.

So today's medical models leave most of the TPU idle.

## Future work

1. Run the six segmentation models on the GPU, to find out whether that limit is the TPU's or
   the models'.
2. Compare cost per scan at equal accuracy. GPU runs at matched settings are queued on USC's
   CARC cluster.
3. Profile the TPU to find what holds it back, and report the software issues found to Google.

---

**[Full details](docs/DETAILS.md)** has every result, the method, the sources behind each
number, and how to run the code. Raw results are in [`results/`](results/).
