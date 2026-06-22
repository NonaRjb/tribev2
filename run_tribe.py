import argparse
import matplotlib
matplotlib.use("Agg")  # non-interactive — avoids the display/kernel crash

import matplotlib.pyplot as plt
from pathlib import Path

from tribev2.demo_utils import TribeModel
from tribev2.plotting.cortical import PlotBrainNilearn as PlotBrain

SCRATCH_CACHE = Path("/scratch/decoding-syn-aug/.cache")
CACHE_FOLDER = Path(__file__).parent / "cache"


def setup_cache():
    SCRATCH_CACHE.mkdir(parents=True, exist_ok=True)
    if CACHE_FOLDER.is_symlink():
        if CACHE_FOLDER.resolve() != SCRATCH_CACHE.resolve():
            raise RuntimeError(
                f"{CACHE_FOLDER} is a symlink but does not point to {SCRATCH_CACHE}"
            )
    elif CACHE_FOLDER.exists():
        raise RuntimeError(
            f"{CACHE_FOLDER} already exists and is not a symlink to {SCRATCH_CACHE}. "
            "Remove or rename it before proceeding."
        )
    else:
        CACHE_FOLDER.symlink_to(SCRATCH_CACHE, target_is_directory=True)


def main():
    parser = argparse.ArgumentParser(
        description="Run TRIBE v2 and save brain surface visualizations to cache/results/."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--audio", metavar="PATH", help=".mp3 / .wav / .flac audio file")
    group.add_argument("--video", metavar="PATH", help=".mp4 / .avi / .mkv video file")
    group.add_argument("--text",  metavar="PATH", help=".txt file (converted to TTS then predicted)")
    parser.add_argument(
        "--n-timesteps", type=int, default=15,
        help="number of timesteps to visualize (default: 15)",
    )
    parser.add_argument(
        "--output-name", metavar="NAME", default=None,
        help="output filename stem; defaults to the input file's stem",
    )
    args = parser.parse_args()

    setup_cache()

    results_dir = CACHE_FOLDER / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    model = TribeModel.from_pretrained("facebook/tribev2", cache_folder=CACHE_FOLDER)
    plotter = PlotBrain(mesh="fsaverage5")

    if args.audio:
        df = model.get_events_dataframe(audio_path=args.audio)
        stem = args.output_name or Path(args.audio).stem
    elif args.video:
        df = model.get_events_dataframe(video_path=args.video)
        stem = args.output_name or Path(args.video).stem
    else:
        df = model.get_events_dataframe(text_path=args.text)
        stem = args.output_name or Path(args.text).stem

    preds, segments = model.predict(events=df)
    print(f"Predictions shape: {preds.shape}  (n_timesteps, n_vertices)")

    n = min(args.n_timesteps, len(preds))
    fig = plotter.plot_timesteps(
        preds[:n],
        segments=segments[:n],
        cmap="fire",
        norm_percentile=99,
        vmin=0.6,
        alpha_cmap=(0, 0.2),
        show_stimuli=True,
    )

    out_path = results_dir / f"{stem}_brain.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
