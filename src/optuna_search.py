"""Подбор параметров ранжировщика и проверка победителя на дне 2."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

from pack_submission import CANDIDATE_KEY, align_predictions
from src.evaluation import paired_intervals
from src.metric import ndcg_by_search
from src.train import run_split


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_config(folder: Path, config: dict, params: dict) -> Path:
    path = folder / "config.json"
    setup = config | {"model_parameters": config["model_parameters"] | params}
    folder.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read_json(path) != setup:
            raise ValueError(f"Конфигурация уже зафиксирована: {path}")
    else:
        with path.open("x", encoding="utf-8") as file:
            json.dump(setup, file, ensure_ascii=False, indent=2)
            file.write("\n")
    return path


def compare_winner(config: dict, winner: Path, day: int) -> dict:
    folder = winner / f"day-{day}"
    metrics = read_json(folder / "metrics.json")
    baseline_folder = Path(config["baseline_artifacts"]) / f"day-{day}"
    original = read_json(baseline_folder / "metrics.json")
    for field in ("training_days", "train_rows", "evaluated_searches"):
        if metrics[field] != original[field]:
            raise ValueError(f"Разбиения победителя и E007 не совпали на дне {day}")
    rows = pd.read_parquet(
        Path(config["prepared_train"]) / f"day-{day}.parquet",
        columns=[*CANDIDATE_KEY, "target"],
    )
    results = {}
    for name, source in [("candidate", folder), ("baseline", baseline_folder)]:
        saved = pd.read_parquet(source / "predictions.parquet")
        aligned = align_predictions(rows[CANDIDATE_KEY], saved)
        results[name] = ndcg_by_search(rows.assign(score=aligned["score"]))
    frame = pd.DataFrame(results)
    if not np.allclose(
        frame.mean(), [metrics["ndcg_at_10"], original["ndcg_at_10"]],
        rtol=0, atol=1e-12,
    ):
        raise ValueError(f"Метрики не воспроизвелись на дне {day}")
    interval = paired_intervals(
        frame, [("candidate", "baseline")],
        seed=config["model_parameters"]["random_seed"],
        bootstrap_samples=config["bootstrap_samples"],
    ).iloc[0]
    return metrics | {"lower_95": float(interval.lower_95), "upper_95": float(interval.upper_95)}


def run_search(config_path: Path) -> None:
    config = read_json(config_path)
    root = config_path.parent
    settings = config["optuna"]
    baseline = read_json(Path(config["baseline_artifacts"]) / "config.json")
    if config["features"] != baseline["features"] or config["splits"] != baseline["splits"]:
        raise ValueError("Для Optuna зафиксированы признаки и разбиения E007")
    transfer_day = settings["transfer_day"]
    baseline_transfer = Path(config["baseline_artifacts"]) / f"day-{transfer_day}" / "metrics.json"
    if read_json(baseline_transfer)["trees"] != 200:
        raise ValueError("Контрольный E007 должен содержать 200 деревьев")
    day = config["selection_day"]
    pilot = write_config(root / "pilot-check", config, {
        "depth": max(settings["depths"]), "learning_rate": settings["learning_rate"][1],
    })
    if not (pilot.parent / "pilot" / f"day-{day}" / "metrics.json").exists():
        run_split(pilot, day, pilot=True)

    sampler = optuna.samplers.TPESampler(seed=config["model_parameters"]["random_seed"])
    study = optuna.create_study(
        study_name=config["experiment_id"], direction="maximize", sampler=sampler,
        storage=f"sqlite:///{(root / 'study.sqlite3').resolve().as_posix()}",
        load_if_exists=True,
    )
    # Один процесс на исследование. Незавершённую пробу возвращаем в очередь.
    for trial in study.get_trials(states=(optuna.trial.TrialState.RUNNING,)):
        study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
        study.enqueue_trial(trial.params)
    if not study.trials:
        for depth in settings["depths"]:
            study.enqueue_trial({"depth": depth, "learning_rate": 0.05})

    def objective(trial: optuna.Trial) -> float:
        params = {
            "depth": trial.suggest_categorical("depth", settings["depths"]),
            "learning_rate": trial.suggest_float("learning_rate", *settings["learning_rate"]),
        }
        folder = root / "trials" / f"trial-{trial.number:03d}"
        trial_config = write_config(folder, config, params)
        run_split(trial_config, day, pilot=False)
        metrics = read_json(folder / f"day-{day}" / "metrics.json")
        trial.set_user_attr("trees", metrics["trees"])
        trial.set_user_attr("training_seconds", metrics["training_seconds"])
        return metrics["ndcg_at_10"]

    complete = optuna.trial.TrialState.COMPLETE
    remaining = settings["trials"] - len(study.get_trials(states=(complete,)))
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)
    all_trials = study.get_trials(states=(complete,))
    if len(all_trials) != settings["trials"]:
        raise RuntimeError("Число завершённых проб отличается от заданного")

    best = min(all_trials, key=lambda trial: (-trial.value, trial.user_attrs["trees"], trial.number))
    winner = root / "trials" / f"trial-{best.number:03d}"
    selection = {"trial": best.number, **best.params, "trees": best.user_attrs["trees"]}
    selection_path = root / "winner.json"
    if not selection_path.exists():
        selection_path.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    elif read_json(selection_path) != selection:
        raise ValueError("Ранее сохранён другой победитель")
    if not (winner / f"day-{transfer_day}" / "metrics.json").exists():
        run_split(winner / "config.json", transfer_day, pilot=False)

    days = {value: compare_winner(config, winner, value) for value in (day, transfer_day)}
    for metrics in days.values():
        if metrics["trees"] != selection["trees"]:
            raise ValueError("Число деревьев победителя изменилось")
    summary = {
        **selection, "trials": len(all_trials), "artifact_path": winner.as_posix(),
        "days": days, "keep_candidate": all(metrics["lower_95"] > 0 for metrics in days.values()),
    }
    with (root / "trials.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["trial", "depth", "learning_rate", "trees", "ndcg_at_10", "training_seconds"])
        for trial in all_trials:
            writer.writerow([
                trial.number, trial.params["depth"], trial.params["learning_rate"],
                trial.user_attrs["trees"], trial.value, trial.user_attrs["training_seconds"],
            ])
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    run_search(parser.parse_args().config)


if __name__ == "__main__":
    main()
