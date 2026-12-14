# Improving Neural Shape Representations with Local Latent Fields

**Project type**: Bring your own method

**Goal:** represent a shape with as few numbers as possible, e.g. as design variables in shape optimization.
A neural signed distance function (SDF) does this with latent codes on a lattice and one decoder shared by all shapes. This is the method of our previous work [\[1\]](https://www.aimsciences.org/article/doi/10.3934/acse.2026013) and should serve as the baseline here.

**This project** asks how the accuracy can be improved without more latent variables per shape.

Two variants are studied: a quantum circuit as decoder, and an adaptive lattice whose nodes move with the codes.

**Result:** at the same number of latent variables, the adaptive lattice lowers the Chamfer error on unseen MPEG-7 test shapes by 23–36 % against the baseline. The quantum decoder reaches the accuracy of the baseline but does not improve on it.

![One test shape at growing budgets](docs/figures/teaser.png)

*Figure 1: One unseen MPEG-7 shape at growing numbers of latent variables (code length 4), Chamfer distance bottom left, black = true contour.*

| | |
| --- | --- |
| **Metric** | mean Chamfer distance between reconstructed and true contour (for every point on one contour the distance to the nearest point on the other, averaged in both directions, lower is better), MPEG-7 test subset (70 shapes, one per class), same number of latent variables for all variants |
| **Target** | best variant at least 20 % below the baseline |
| **Achieved** | adaptive lattice: **−23 … −36 %** at every budget from 64 to 324 variables (code length 4, mean of 2 seeds), e.g. 7.38 vs 9.60 ×10⁻³ at 100 variables |

## 1. Project proposal (Assignment 1)

The original proposal, unchanged.

<details>
<summary>Show the proposal</summary>

### Motivation and Baseline

Many engineering workflows require a compact representation of shapes. One example is numerical shape optimization, such as minimizing the drag of a body in a flow in aerospace applications.
The use of neural signed distance functions (SDFs) is a promising approach for these kinds of problems.
Ideally, the representation of geometry should:

* represent different shapes using few variables,

* reproduce sharp features (edges and corners) as well as smooth regions,

* generalize to new shapes without retraining the network.

As part of my doctoral studies, in a previous work [\[1\]](https://www.aimsciences.org/article/doi/10.3934/acse.2026013), we proposed a representation with the following components:

* Latent field: Latent control vectors are placed on a fixed lattice in space and interpolated into a continuous latent vector field.

* Decoder: A DeepSDF-style ReLU multilayer perceptron (MLP) [\[2\]](https://ieeexplore.ieee.org/document/8954065) maps a local latent code and local coordinates to an SDF value.

* Training: The decoder is trained once on generated scenes of simple primitive shapes (spheres, boxes, cylinders).

* Reconstruction: A previously unseen shape is reconstructed by optimizing only its latent control vectors.

**This geometry representation method should serve as the baseline for this project.** The central question is how the baseline method can be modified to improve the accuracy of the shape representation. To keep the experimental scope manageable, all experiments are conducted in **2D**.

### Project Idea and Approach

The objective is to improve reconstruction quality without increasing the number of latent variables. Two modifications of the baseline will be studied:

| #  | Variant                     | What changes                                                           |
| -- | --------------------------- | ---------------------------------------------------------------------- |
| V0 | **Baseline**                | fixed regular lattice, ReLU MLP decoder                                |
| V1 | **Quantum Decoder (QML)**   | the decoder is a variational quantum circuit with *data re-uploading*  |
| V2 | **Network-Adapted Lattice** | the lattice nodes move, driven by the latent codes and the MLP decoder |

Smaller improvements, such as other activation functions, decoder size, or learning-rate
schedules, are explored as part of the fine-tuning (Assignment 2) and applied to all
variants.

**V1: Quantum Decoder**

This variant is inspired by Quantum Visual Fields [\[3\]](https://4dqv.mpi-inf.mpg.de/QVF/), which demonstrates quantum-based representations of 3D signed distance fields. Here, the classical MLP decoder is replaced with a variational quantum circuit. The local latent code and local coordinates are encoded as rotation angles and re-uploaded across circuit layers. A measured expectation value is linearly rescaled to predict the SDF. The circuit uses a small number of qubits, is simulated in PyTorch, and is compared against the baseline and a parameter-matched classical MLP.

**V2: Network-Adapted Lattice**

In the baseline, the lattice is fixed and regular. Here, each node's displacement is predicted from its own latent code by a small learned map, trained jointly with the decoder. The latent field and the geometric map share the same interpolation basis, so the mapping is isoparametric. The expected benefit is that the lattice aligns with features of the shape, so latent variables are spent where the geometry needs them.

### Datasets

| Purpose              | Data                                                                                                                                                                                             | Source                                                                                  |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------- |
| Training             | Self-generated 2D scenes of primitives (polygons, ellipses, their unions and differences) with analytic SDF values                                                                               | generated (as in [\[1\]](https://www.aimsciences.org/article/doi/10.3934/acse.2026013)) |
| Test (unseen shapes) | [MPEG-7 CE-Shape-1](https://cis.temple.edu/~latecki/TestData/mpeg7shapeB.tar.gz): 1400 binary silhouettes in 70 classes; a fixed subset of these shapes (one per class) converted to SDF samples | public                                                                                  |

### Error Metric and Target

* **Metric:** Mean Chamfer distance between the reconstructed and the target contour over the
  MPEG-7 test subset, at a fixed budget of latent variables. The budget is the same for all
  variants.

* **Secondary metrics:**

  * IoU (Intersection over Union) of the inside regions,

  * number of disconnected components.

* **Target:** at least **20% lower Chamfer distance than the baseline** at equal budget for the
  best variant. In addition, error-vs-variables curves for all variants.

### Work Breakdown Structure

| #         | Task                                                                                                                             | Hours  |
| --------- | -------------------------------------------------------------------------------------------------------------------------------- | ------ |
| 1         | **Dataset collection:** primitive scene generator; converting MPEG-7 subset to SDF samples                                       | 6      |
| 2         | **Network design and implementation:** baseline                                                                                  | 4      |
| 3         | **Network design and implementation:** quantum decoder                                                                           | 10     |
| 4         | **Network design and implementation:** network-adapted lattice                                                                   | 10     |
| 5         | **Training and fine-tuning:** all variants                                                                                       | 8      |
| 6         | **Evaluation:** reconstruction benchmark, error-vs-variables curves, figures                                                     | 3      |
| 7         | **Application:** Choose a shape, a variant, and a variable budget; show the reconstruction, lattice, and error map side by side. | 4      |
| 8         | **Final report**                                                                                                                 | 6      |
| 9         | **Presentation**                                                                                                                 | 4      |
| **Total** | <br />                                                                                                                           | **55** |

</details>

## 2. Method

All variants use the same data: the decoder is trained only on generated scenes of rectangles and ellipses, but evaluated on MPEG-7 silhouettes of animals, tools and other objects.

![Training scenes and MPEG-7 test shapes](docs/figures/data.png)

This works because the decoder never sees a whole shape: it only gets the interpolated code and the position inside one lattice cell.
Inside a cell an MPEG-7 contour consists of the same pieces as the scenes (straight edges, arcs, corners), and the codes of the surrounding nodes tell the decoder which piece and where.

Four models are compared. The name in brackets is the label used in the figures and tables, and the config to train it (`model=<name>`).

### Baseline: latent field SDF (`baseline`)

![Latent field SDF](docs/figures/method_latent_field.png)

A shape is stored as a signed distance function (SDF): it returns the distance to the contour, negative inside and positive outside, and the contour is where it is zero.
Instead of one global latent vector per shape as in DeepSDF [\[2\]](https://ieeexplore.ieee.org/document/8954065), the codes are local: a grid of n × n nodes covers the domain and every node holds a short code (here 4 numbers), so a shape costs n² · code length numbers.
For a query point the codes of the surrounding nodes are interpolated, and one small MLP shared by all shapes maps this code plus the position inside the grid cell to the distance.

* **Training:** the MLP and the codes of 100 generated shapes are trained together (auto-decoder, as in DeepSDF).
* **Reconstruction:** for a new shape the MLP is frozen and only its codes are optimized. These codes are the variables a shape optimization would change.
* **Mixed tilings:** the training scenes use lattices with 4 … 9 nodes per side, so one model per variant serves every budget in the results.

### Quantum decoder (`quantum`)

![Quantum decoder](docs/figures/method_quantum.png)

Inspired by Quantum Visual Fields [\[3\]](https://4dqv.mpi-inf.mpg.de/QVF/), the MLP is replaced by a small simulated quantum circuit with trainable rotation angles. Everything else is the same as for the baseline.
Each input number is written into its own qubit as a rotation angle (code length 4 + 2 for the cell position = 6 qubits). This is repeated in every block ("data re-uploading"), which makes the circuit more expressive.
After the last block one qubit is measured, and its expected value, scaled and shifted, is the predicted distance. The circuit is simulated with PennyLane.

### Adaptive lattice (`adaptive`)

![Adaptive lattice](docs/figures/method_adaptive_diagram.png)

On a fixed grid many nodes sit in empty space, and corners of the shape rarely fall on a node.
Here every node can also move. Its shift is computed from its own code by a learned linear map, so moving costs no extra variables.
The decoder still works on the regular grid: a query point is first mapped back onto it with a few Newton steps, because the map is only known in the forward direction.

* **Edge cut:** everything outside the moved grid is empty. Where a grid edge lies on a straight edge of the shape, that edge comes out exactly straight.
* **No folding:** a penalty keeps grid cells from flipping over, so the mapping stays invertible.
* **Start:** all shifts start at zero, so training starts from the baseline.
* **Ablation (`adaptive_explicit`):** instead of the learned map, 2 of the 4 code numbers directly *are* the node shift, and only the other 2 go to the decoder.

### B-spline reference (`spline`)

To check that the network is worth it, the same number of variables is also used without any network: the n² numbers are the coefficients of a quadratic B-spline that directly represents the distance field.
They are fitted to the same SDF samples with the same loss and optimizer, so the reference shows what a classical representation achieves with the same budget.

## 3. Results

All numbers are on the **MPEG-7 test subset** (70 shapes, one per class), used only for these final runs. Hyperparameters were tuned on a disjoint validation subset.
All runs use code length 4 (4 numbers per node). Each configuration was trained with 2 seeds: lines show the mean, bands the range.

![Error vs latent variables](docs/figures/error_by_code_length.png)

| variant | 64 | 100 | 144 | 196 | 256 | 324 |
|---|---|---|---|---|---|---|
| baseline | 16.35 | 9.60 | 8.07 | 5.74 | 4.96 | 4.04 |
| quantum | 15.51 (−5 %) | 10.19 (+6 %) | 8.07 (±0 %) | 5.91 (+3 %) | 4.98 (±0 %) | 4.20 (+4 %) |
| adaptive | **12.25 (−25 %)** | **7.38 (−23 %)** | **5.20 (−36 %)** | **4.21 (−27 %)** | **3.26 (−34 %)** | **2.64 (−35 %)** |
| adaptive_explicit | 13.67 (−16 %) | 8.16 (−15 %) | 6.67 (−17 %) | 5.04 (−12 %) | 3.96 (−20 %) | 3.16 (−22 %) |

*Mean Chamfer distance ×10⁻³, in brackets the change against the baseline. Columns: latent variables per shape (n = 4 … 9 nodes per side).*

* **Target met** at every budget. The ablation adaptive_explicit, where two of the code numbers directly *are* the node shift, gains only about half of that: how the shift is derived from the code matters, not only that the nodes move.
* All network variants are below the **B-spline reference** at the same budget (100 variables: spline 12.7, baseline 9.6, adaptive 7.4 ×10⁻³).
* **IoU** at 100 variables 0.909 (baseline) vs 0.931 (adaptive). The topology error is about 1 per shape for all variants.

### Reconstructions

![Reconstructions at 100 latent variables](docs/figures/reconstructions.png)

*100 variables (n = 5, code length 4, seed 2), Chamfer bottom left. watch-9 and device5-13 are from the validation subset.*

### Quantum decoder

The quantum decoder gives results comparable to the baseline at every budget (−5 … +6 %, within the seed spread), but it does not improve on them.
Because the simulated circuit cannot be compiled, one training run takes about 1 h instead of a few minutes.

### Adaptive lattice

The adaptive lattice learns to put lattice lines and its boundary on straight edges of the shape and nodes on its corners. Together with the edge cut this gives exact straight edges and sharp corners, which a smooth decoder on a fixed lattice cannot produce.
It also contracts around the shape, which covers about 1.7× more area in u than in x, so thin parts get thicker for the decoder.

## 4. Reproduce

Requires [uv](https://docs.astral.sh/uv/), Python 3.12 is installed automatically.

```bash
uv sync                                          # environment
uv run ruff format --check . && uv run ruff check . && uv run pytest   # same checks as the CI
```

**Data.** The training scenes are generated from a seed (`shapes.py`): unions of 1–4 random rectangles and ellipses, some with a hole, with exact signed distances. 100 scenes are used for training and 50 others as a held-out check.
The MPEG-7 silhouettes for validation and test are downloaded once (`data/` is not tracked):

```bash
mkdir -p data/mpeg7
curl -L https://cis.temple.edu/~latecki/TestData/mpeg7shapeB.tar.gz | tar xz -C data/mpeg7
```

`train` takes Hydra overrides (`key=value`), because an experiment is composed from the config files. The tools that work with existing results (`reconstruct`, `report`, `tune`) take a few named arguments, `--help` lists them.

### Reconstruct with the pretrained decoders

The trained decoders of all final runs (2 seeds per variant) are in the [GitHub release](https://github.com/lfreinberger/11916883_neural-geometry-representation/releases/tag/a2) (`decoders.tar.gz`), one folder per run with `model.pt` and `config.yaml`.
A new shape is reconstructed by fitting only its latent codes. The decoder stays fixed, and the settings come from the run's `config.yaml`:

```bash
mkdir -p outputs && tar xzf decoders.tar.gz -C outputs   # creates outputs/final/<variant>_s<seed>/
uv run python -m neural_geometry.reconstruct --decoder outputs/final/adaptive_s2 --eval-on mpeg7_test --eval-n-ctrl 5
```

Codes, per-shape metrics (Chamfer, IoU, topology) and a picture of every reconstruction (`reconstructions_<set>_n<n>.png`) are written next to the decoder, existing results are only replaced with `--overwrite`. Without options both MPEG-7 subsets are reconstructed at n = 4 … 9. On the CPU add `--no-compile` and better reconstruct a single budget (e.g. `--eval-n-ctrl 5`), it is much slower there.

![First row of a reconstruction picture](docs/figures/reconstruct_example.png)

On a GPU one subset takes a few minutes per decoder, for the quantum decoder about 1 h.
The reconstruction is deterministic, but the numbers in the results section were reconstructed inside the training process: the baseline gives exactly the same values, for the adaptive lattice a few shapes end in another local minimum and the means differ by up to 5 %.
To recompute the numbers and figures of the results section from the decoders:

```bash
for d in outputs/final/*_s?; do uv run python -m neural_geometry.reconstruct --decoder $d; done
# B-spline reference, fitted directly
for n in 8 10 12 15 18 22; do
  uv run python -m neural_geometry.train model=spline model.n_ctrl=$n hydra.run.dir=outputs/final/spline_n$n \
      eval_every=0 'eval_at=[]' 'eval_on=[mpeg7_val,mpeg7_test]' "eval_n_ctrl=[$n]"
done
uv run python -m neural_geometry.report --runs outputs/final --out docs/figures
```

### Training

The variant is chosen with `model=` (names as in the method section), every setting in `configs/train.yaml` can be overridden:

```bash
uv run python -m neural_geometry.train model=adaptive
uv run python -m neural_geometry.train model=adaptive seed=3 'train.tilings=[3,4,5,6,7,8]'
```

After training, the shapes in `eval_on` are reconstructed at every n in `eval_n_ctrl`. A run writes `model.pt` and `config.yaml` (the decoder for `reconstruct`), the codes and per-shape metrics (Chamfer, IoU, topology) to `outputs/<date>/<time>/` and logs to MLflow (`uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`).
`train.compile` only pays off on a GPU. On the CPU add `train.compile=false reconstruct.compile=false`.

### Hyperparameter search

One Optuna study (TPE, median pruning) per model and code length, search space in `configs/tune.yaml`, objective: geometric mean of the validation Chamfer at n = 5 and 8 after 32k steps. The best settings are in `configs/tuned/`.

```bash
uv run python -m neural_geometry.tune --model adaptive --code-length 4 &   # first worker alone, it creates the experiment
uv run python -m neural_geometry.tune --model adaptive --code-length 4 &   # after ~30 s more workers, same command
uv run python -m neural_geometry.tune --model adaptive --code-length 4 --export   # when all are done -> configs/tuned/
```

### Final runs

The six baseline and adaptive runs took 27 min together on one RTX 4090, the two quantum runs took 4 h together on one GPU, because the circuit cannot be compiled.

```bash
final=(experiment=final train.steps=32000 eval_every=0 'eval_at=[]'
       'eval_on=[heldout,mpeg7_val,mpeg7_test]' 'eval_n_ctrl=[4,5,6,7,8,9]')
for seed in 1 2; do
  uv run python -m neural_geometry.train +tuned=baseline_cl4 \
      seed=$seed hydra.run.dir=outputs/final/baseline_s$seed "${final[@]}"
  uv run python -m neural_geometry.train +tuned=adaptive_cl4 \
      seed=$seed hydra.run.dir=outputs/final/adaptive_s$seed "${final[@]}"
  uv run python -m neural_geometry.train +tuned=adaptive_cl4 model.explicit_shift=true \
      seed=$seed hydra.run.dir=outputs/final/adaptive_explicit_s$seed "${final[@]}"
  uv run python -m neural_geometry.train +tuned=quantum_cl4 \
      seed=$seed hydra.run.dir=outputs/final/quantum_s$seed "${final[@]}"
done

# B-spline reference with n² coefficients, nothing to train
for n in 8 10 12 15 18 22; do
  uv run python -m neural_geometry.train model=spline model.n_ctrl=$n hydra.run.dir=outputs/final/spline_n$n \
      eval_every=0 'eval_at=[]' 'eval_on=[mpeg7_val,mpeg7_test]' "eval_n_ctrl=[$n]"
done

uv run python -m neural_geometry.report --runs outputs/final --out docs/figures
```

### Repository layout

```
configs/                train.yaml, model/*.yaml (one per variant), tune.yaml, tuned/*.yaml
src/neural_geometry/
    shapes.py           generated primitive scenes, signed distances, point sampling
    mpeg7.py            MPEG-7 silhouettes to polygons, fixed val/test split
    model.py            B-spline latent field, MLP decoder, LatentSDF
    adaptive.py         adaptive lattice: node map, Newton inversion, fold barrier
    quantum.py          quantum decoder (PennyLane)
    fit.py              training and reconstruction (auto-decoder)
    evaluate.py         Chamfer, IoU and topology error on a grid
    reconstruct.py      reconstruction with a trained decoder (only the codes are fitted)
    train.py            training entry point (Hydra, MLflow)
    tune.py             hyperparameter search (Optuna)
    report.py           figures and results table
tests/                  pytest, including a tiny training run and a reconstruction from a saved decoder on the CPU
```

### Changes against the proposal

* **SiLU instead of ReLU**: with ReLU, runs often started with dead units and never left them.
* **Bilinear lattice** for all network variants, because the adaptive node map is bilinear (the B-spline reference uses degree 2).
* **Mixed tilings**: one model per variant covers n = 4 … 9.
* **Adaptive lattice**: shared offset field, edge cut and the explicit-shift ablation added.
* **Topology error** (wrong number of parts plus holes) instead of the number of components, and the **B-spline reference** was added.

## 5. Time spent

| # | Task | Issue | Estimated (h) | Spent (h) |
| --- | --- | --- | --- | --- |
| – | Project setup: uv, ruff, CI, tests | #3 | – | 1 |
| 1 | Dataset: scene generator, MPEG-7 to SDF samples | #4 | 6 | 4 |
| 2 | Network: baseline | #5 | 4 | 3 |
| 3 | Network: quantum decoder | #9 | 10 | 4 |
| 4 | Network: adaptive lattice | #8 | 10 | 15 |
| 5 | Training and fine-tuning, all variants | #10 | 8 | 14 |
| 6 | Evaluation: benchmark, curves, figures | #11 | 3 | 8 |
| – | Summary and model release | #15 | – | 4 |
| | **Assignment 2** | | **41** | **53** |
| 7 | Application (Assignment 3) | #12 | 4 | |
| 8 | Final report (Assignment 3) | #13 | 6 | |
| 9 | Presentation (Assignment 3) | #14 | 4 | |

## References

[\[1\]](https://www.aimsciences.org/article/doi/10.3934/acse.2026013) L. Freinberger, K. Key, M. Kofler, D. Breinl, W\.-G. Drossel, M. Büttner, K. Roder, S. Elgeti.
*Shape optimization using a neural implicit geometry representation.* Advances in Computational
Science and Engineering 9 (2026), 97–124. doi:10.3934/acse.2026013

[\[2\]](https://ieeexplore.ieee.org/document/8954065) J. J. Park, P. Florence, J. Straub, R. Newcombe, S. Lovegrove. *DeepSDF: Learning Continuous Signed
Distance Functions for Shape Representation.* CVPR 2019.

[\[3\]](https://4dqv.mpi-inf.mpg.de/QVF/) S. Wang, C. Theobalt, V. Golyanik. *Quantum Visual Fields with Neural Amplitude Encoding.* NeurIPS 2025.