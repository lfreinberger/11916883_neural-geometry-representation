"""Optuna hyper parameter tuning, settings in configs/tune.yaml.

uv run python -m neural_geometry.tune --model adaptive --code-length 4
uv run python -m neural_geometry.tune --model adaptive --code-length 4 --export
    # -> configs/tuned/adaptive_cl4.yaml
"""

import argparse
import logging
from pathlib import Path

import mlflow
import optuna
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.study import MaxTrialsCallback
from optuna.trial import FixedTrial, Trial, TrialState

from neural_geometry.train import run

CONFIG_DIR = str(Path(__file__).resolve().parents[2] / "configs")
OUT = Path("outputs/tune")

SPACE = OmegaConf.load(Path(CONFIG_DIR) / "tune.yaml")
FIXED = [f"{k}={v}" for k, v in SPACE.fixed.items()]
RUN = [f"{k}={v}" for k, v in SPACE.run.items()]
DONE = (TrialState.COMPLETE, TrialState.PRUNED)


def suggest(trial: Trial, model: str) -> list[str]:
    # shared space plus the one of the model family, same names replace shared ones
    space = dict(SPACE.search) | dict(SPACE.get(f"search_{model.split('_')[0]}", {}))
    overrides = []
    for name, p in space.items():
        if "choices" in p:
            value = trial.suggest_categorical(name, list(p.choices))
        elif isinstance(p.low, int):
            value = trial.suggest_int(name, p.low, p.high)
        else:
            value = trial.suggest_float(name, p.low, p.high, log=p.get("log", False))
        overrides.append(f"{p.key}={value}")
    return overrides


def objective(trial: Trial, model: str, code_length: int) -> float:
    # without the reset, dynamo hits its recompile limit in the second trial of a worker
    torch._dynamo.reset()
    name = f"{model}_cl{code_length}"
    overrides = [
        f"model={model}",
        *FIXED,
        f"model.code_length={code_length}",
        *suggest(trial, model),
        *RUN,
        f"experiment=tune-{name}",
        f"model.name=trial{trial.number}",
    ]
    with initialize_config_dir(CONFIG_DIR, version_base="1.3"):
        cfg = compose("train", overrides=overrides)
    out_dir = OUT / name / f"trial{trial.number}"
    out_dir.mkdir(parents=True, exist_ok=True)

    def report(step: int, value: float) -> None:
        trial.report(value, step)
        if trial.should_prune():
            raise optuna.TrialPruned()

    return run(cfg, out_dir, report)


def export(study: optuna.Study, model: str, code_length: int) -> Path:
    """Best trial as configs/tuned/<study>.yaml, for train.py +tuned=<study>."""
    values = [
        *FIXED,
        f"model.code_length={code_length}",
        *suggest(FixedTrial(study.best_params), model),
    ]
    header = f"# @package _global_\ndefaults:\n  - override /model: {model}\n"
    path = Path(CONFIG_DIR) / "tuned" / f"{study.study_name}.yaml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(header + OmegaConf.to_yaml(OmegaConf.from_dotlist(values)))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=["baseline", "adaptive", "adaptive_explicit", "quantum"],
        help="model config to tune",
    )
    parser.add_argument("--code-length", type=int, required=True)
    parser.add_argument("--export", action="store_true", help="write the best trial to configs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    name = f"{args.model}_cl{args.code_length}"
    trials = SPACE.get(f"trials_{args.model.split('_')[0]}", SPACE.trials)
    OUT.mkdir(parents=True, exist_ok=True)
    path = str(OUT / f"{name}.journal")
    # file lock instead of sqlite, works on nfs
    storage = JournalStorage(JournalFileBackend(path, JournalFileOpenLock(path)))
    if args.export:
        # load_study only reads, create_study would append to the journal
        study = optuna.load_study(study_name=name, storage=storage)
        print(export(study, args.model, args.code_length))
        return
    study = optuna.create_study(
        study_name=name,
        storage=storage,
        load_if_exists=True,
        # unseeded, so every worker starts with other random trials
        sampler=optuna.samplers.TPESampler(constant_liar=True),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8),
    )
    # workers starting together on a fresh mlflow db race here, start the first one alone
    mlflow.set_experiment(f"tune-{name}")
    # MaxTrialsCallback only stops after a trial, a late worker would add one more
    if len(study.get_trials(deepcopy=False, states=DONE)) >= trials:
        return
    study.optimize(
        lambda trial: objective(trial, args.model, args.code_length),
        callbacks=[MaxTrialsCallback(trials, states=DONE)],
        # nan or out of memory fails the trial, not the worker
        catch=(RuntimeError,),
    )


if __name__ == "__main__":
    main()
