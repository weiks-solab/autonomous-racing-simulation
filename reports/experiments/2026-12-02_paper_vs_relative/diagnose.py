"""單場診斷：每次決策記錄攻方對前車 d 的預測（+0.5、+1.0 s）與實際值、雙車 d、車距、目標 d。

    python diagnose.py <episode> <paper|relative>     輸出 diagnose_<episode>_<策略>.json 與 .png
"""

import json
import sys
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stdout
import io

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
import main  # noqa: E402
from core.track_geometry import track_length, world_to_track  # noqa: E402

import numpy as np  # noqa: E402


def run(episode: str, strategy: str) -> None:
    scenario = next(s for s in ev.scenarios(track_length(main.create_demo_track())) if s["episode"] == episode)
    records = []
    original = main.StrategyManager

    class Recording(original):
        def update(self, observations, track, time_seconds):
            result = super().update(observations, track, time_seconds)
            decision = result[ev.ATTACKER]
            snapshot = decision.candidate_snapshot
            if snapshot is None or abs(snapshot.evaluated_at - time_seconds) > 1e-9:
                return result
            # relative_overtake 與 paper_rollout_overtake 由 main 的工廠直接建立，策略物件本身就保存預測。
            strategy_object = self.strategies[ev.ATTACKER]
            prediction = strategy_object.last_other_predictions.get(ev.DEFENDER)
            predicted = {}
            if prediction is not None:
                for horizon in (0.5, 1.0):
                    index = int(np.argmin(np.abs(np.asarray(prediction.times) - horizon)))
                    predicted[str(horizon)] = world_to_track(prediction.states[index], track).d
            rear, front = observations[ev.ATTACKER], observations[ev.DEFENDER]
            records.append({"t": round(time_seconds, 3), "rear_d": rear.track_position.d,
                            "front_d": front.track_position.d, "target_d": decision.target_d,
                            "speed_limit": decision.speed_limit, "mode": str(decision.mode),
                            "predicted_front_d": predicted, "details": list(decision.details)})
            return result

    patches = ev.patches_for(strategy, scenario)
    patches["StrategyManager"] = Recording
    with patch.multiple(main, **patches), patch("main.SimulationVisualizer") as visualizer, \
            redirect_stdout(io.StringIO()):
        main.run_simulation()
    track = visualizer.call_args.args[0]
    trajectories = visualizer.return_value.update_vehicles.call_args.kwargs["trajectories"]
    dt = main.MODEL_CONFIG.time_step
    front_d = [world_to_track(state, track).d for state in trajectories[ev.DEFENDER]]
    gaps = ev.relative_gaps(trajectories[ev.ATTACKER], trajectories[ev.DEFENDER], track, scenario["initial_gap"])
    for record in records:
        step = round(record["t"] / dt)
        record["gap"] = gaps[step]
        record["actual_front_d"] = {str(h): front_d[step + round(h / dt)] for h in (0.5, 1.0)
                                    if step + round(h / dt) < len(front_d)}
    out = HERE / f"diagnose_{episode}_{strategy}.json"
    out.write_text(json.dumps({"scenario": scenario, "strategy": strategy, "records": records}) + "\n",
                   encoding="utf-8")
    errors = [abs(r["predicted_front_d"]["1.0"] - r["actual_front_d"]["1.0"]) for r in records
              if "1.0" in r["predicted_front_d"] and "1.0" in r["actual_front_d"] and r["gap"] > -2.0]
    print(f"{episode} {strategy}: decisions {len(records)}, +1 s front d MAE (gap > -2 m) "
          f"{np.mean(errors):.3f} m over {len(errors)}")
    plot(records, gaps, dt, episode, strategy)


def plot(records, gaps, dt, episode, strategy) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    surface, ink, muted, grid = "#fcfcfb", "#1f1f1d", "#6b6a63", "#e4e3de"
    figure = Figure(figsize=(11, 6), layout="constrained", facecolor=surface)
    FigureCanvasAgg(figure)
    top, bottom = figure.subplots(2, 1, sharex=True)
    t = [r["t"] for r in records]
    top.plot(t, [r["rear_d"] for r in records], color="#1baf7a", label="attacker d")
    top.plot(t, [r["front_d"] for r in records], color="#2a78d6", label="front d (actual, now)")
    top.step(t, [r["target_d"] for r in records], where="post", color="#1baf7a", alpha=0.45, linestyle="--",
             label="attacker target d")
    pred = [(r["t"] + 1.0, r["predicted_front_d"].get("1.0")) for r in records if r["predicted_front_d"]]
    top.scatter([p[0] for p in pred], [p[1] for p in pred], s=6, color="#eb6834",
                label="front d predicted 1 s earlier")
    top.set_ylabel("d (m)", color=muted)
    top.legend(frameon=False, fontsize=8, ncol=4, labelcolor=ink, loc="upper right")
    bottom.plot(np.arange(len(gaps)) * dt, gaps, color=ink)
    bottom.axhline(0.6, color=muted, linewidth=0.8, linestyle=":")
    bottom.axhline(0.0, color=muted, linewidth=0.8)
    bottom.set_ylabel("front s − attacker s (m)", color=muted)
    bottom.set_xlabel("t (s)", color=muted)
    for axis in (top, bottom):
        axis.set_facecolor(surface)
        axis.grid(True, color=grid, linewidth=0.8)
        axis.tick_params(colors=muted, labelsize=8)
        for spine in axis.spines.values():
            spine.set_visible(False)
    top.set_title(f"{episode} · {strategy}", color=ink, fontsize=10, loc="left")
    figure.savefig(HERE / f"diagnose_{episode}_{strategy}.png", dpi=140, facecolor=surface)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
