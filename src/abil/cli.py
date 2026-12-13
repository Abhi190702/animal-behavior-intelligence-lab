"""Local command-line workflows. Exit codes: 0 success, 2 input, 3 extra, 1 failure."""

import argparse
import importlib
import importlib.metadata
import json
import logging
import platform
import tempfile
from pathlib import Path

from pydantic import ValidationError

from abil.config import AnalysisConfig, load_config
from abil.errors import InputValidationError, OptionalDependencyError

LOG = logging.getLogger("abil")


def _print(value):
    from abil.reporting import json_text

    print(json_text(value))


def doctor() -> dict:
    """Check installed capabilities and local writes; never access the network."""
    core, optional = {}, {}
    for module in ("numpy", "pandas", "scipy", "pydantic", "streamlit", "plotly", "yaml"):
        try:
            imported = importlib.import_module(module)
            core[module] = {
                "available": True,
                "version": getattr(imported, "__version__", "unknown"),
            }
        except ImportError as exc:
            core[module] = {"available": False, "error": str(exc)}
    for module, extra in (("h5py", "poseio"), ("cv2", "video"), ("sklearn", "ml")):
        try:
            imported = importlib.import_module(module)
            optional[extra] = {"available": True, "version": imported.__version__}
        except ImportError:
            optional[extra] = {"available": False, "install": f'python -m pip install ".[{extra}]"'}
    with tempfile.TemporaryDirectory(prefix=".abil-doctor-", dir=Path.cwd()) as directory:
        Path(directory, "write-probe").write_text("ok", encoding="utf-8")
    load_config()
    result = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "core": core,
        "optional": optional,
        "workspace_writable": True,
        "bundled_defaults_valid": True,
        "ok": all(item["available"] for item in core.values()),
    }
    return result


def _input_options(parser):
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument(
        "--format", choices=["canonical", "dlc-csv", "sleap-h5"], default="canonical"
    )
    parser.add_argument(
        "--fps", type=float, help="Required when timestamps are absent; never guessed"
    )
    parser.add_argument("--frame-origin", type=int, choices=[0, 1], default=None)
    parser.add_argument(
        "--frame-offset", type=int, default=None, help="Added after origin normalization"
    )
    parser.add_argument(
        "--mapping", type=Path, help="JSON object mapping canonical column names to source names"
    )
    parser.add_argument(
        "--normalize-order",
        action="store_true",
        help="Explicitly sort only unambiguous frame/time rows",
    )
    parser.add_argument("--scorer", help="DLC scorer, required when multiple exist")
    parser.add_argument(
        "--layout", choices=["matlab", "standard"], help="Explicit legacy SLEAP axes"
    )
    parser.add_argument(
        "--identity-confirmed",
        action="store_true",
        help="Confirm SLEAP track slots have stable temporal identity",
    )
    parser.add_argument("--recording-id", help="Select one recording for analysis")
    parser.add_argument("--animal", help="Select one animal/track for analysis")
    parser.add_argument(
        "--keypoint", help="Select one analysis landmark; defaults to center only if present"
    )


def build_parser():
    parser = argparse.ArgumentParser(
        prog="abil", description="Animal Behavior Intelligence Lab — reproducible movement analysis"
    )
    parser.add_argument("--verbose", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Offline dependency and workspace checks")
    demo = commands.add_parser(
        "demo", help="Generate explicitly synthetic observations and separate truth"
    )
    demo.add_argument("--output", type=Path, required=True)
    demo.add_argument("--seed", type=int, default=42)
    for name in ("validate", "analyze", "sensitivity"):
        command = commands.add_parser(name)
        _input_options(command)
        command.add_argument(
            "--config", type=Path, help="Safe YAML; defaults to conservative installed preset"
        )
        if name != "validate":
            command.add_argument("--output", type=Path, required=True)
        if name == "analyze":
            command.add_argument(
                "--overwrite",
                action="store_true",
                help="Explicitly replace an owned completed export",
            )
        if name == "sensitivity":
            command.add_argument(
                "--truth", type=Path, help="Separate clean synthetic ground-truth CSV"
            )
            command.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 0.8, 0.95])
            command.add_argument(
                "--gaps", nargs="+", default=["off", "0.2"], help="Bounding seconds or off"
            )
            command.add_argument("--windows", type=float, nargs="+", default=[0, 0.1, 0.3])
    video = commands.add_parser("video-info", help="Inspect a local video [video extra]")
    video.add_argument("--input", type=Path, required=True)
    overlay = commands.add_parser(
        "overlay", help="Annotate video from a verified completed analysis [video extra]"
    )
    overlay.add_argument("--video", type=Path, required=True)
    overlay.add_argument("--analysis", type=Path, required=True)
    overlay.add_argument("--output", type=Path, required=True)
    overlay.add_argument(
        "--alignment",
        type=Path,
        required=True,
        help="JSON explicit CFR/correspondence and transform declarations",
    )
    overlay.add_argument("--codec", default="mp4v")
    md = commands.add_parser(
        "ml-demo", help="Generate multiple labeled synthetic recordings [ml workflow]"
    )
    md.add_argument("--output", type=Path, required=True)
    md.add_argument("--seed", type=int, default=42)
    for name in ("ml-features", "ml-train", "ml-predict"):
        ml = commands.add_parser(
            name, help="Grouped supervised-learning software workflow [ml extra]"
        )
        ml.add_argument("--collection", type=Path, required=True)
        ml.add_argument("--config", type=Path)
        ml.add_argument("--output", type=Path, required=True)
        if name in ("ml-train", "ml-predict"):
            ml.add_argument(
                "--registry",
                type=Path,
                default=None,
                help="Local trusted registry; default .abil/models",
            )
        if name == "ml-train":
            ml.add_argument(
                "--group-by", choices=["recording_id", "subject_id"], default="recording_id"
            )
        if name == "ml-predict":
            ml.add_argument(
                "--model-id",
                required=True,
                help="Registered ID; arbitrary serialized model paths are forbidden",
            )
    evaluation = commands.add_parser(
        "ml-evaluate", help="Inspect saved grouped evaluation of a registered model"
    )
    evaluation.add_argument("--model-id", required=True)
    evaluation.add_argument("--registry", type=Path)
    return parser


def _dataset(args, limits=None):
    from abil.io import load_tracking

    kwargs = {"metadata": args.metadata, "fps": args.fps, "frame_origin": args.frame_origin}
    if limits is not None:
        kwargs["limits"] = limits
    if args.frame_offset is not None:
        kwargs["frame_offset"] = args.frame_offset
    if args.format == "canonical":
        kwargs["normalize_order"] = args.normalize_order
        if args.mapping:
            kwargs["mapping"] = json.loads(args.mapping.read_text(encoding="utf-8-sig"))
    elif args.format == "dlc-csv":
        kwargs["scorer"] = args.scorer
    elif args.format == "sleap-h5":
        kwargs.update(layout=args.layout, identity_confirmed=args.identity_confirmed)
    return load_tracking(args.input, format=args.format, **kwargs)


def execute(args) -> int:
    command = args.command
    if command == "doctor":
        result = doctor()
        _print(result)
        return 0 if result["ok"] else 1
    if command == "demo":
        from abil.demo import generate_demo

        print(generate_demo(args.output, args.seed))
    elif command in ("validate", "analyze", "sensitivity"):
        cfg = load_config(args.config).model_dump()
        for field, value in (
            ("recording_id", args.recording_id),
            ("animal_id", args.animal),
            ("keypoint", args.keypoint),
        ):
            if value is not None:
                cfg["selection"][field] = value
        config = AnalysisConfig.model_validate(cfg)
        dataset = _dataset(args, config.limits)
        if command == "validate":
            _print(
                {
                    "valid": True,
                    "rows": len(dataset.samples),
                    "recordings": dataset.samples.recording_id.unique().tolist(),
                    "animals": dataset.samples.animal_id.unique().tolist(),
                    "keypoints": dataset.samples.keypoint.unique().tolist(),
                    "metadata": dataset.metadata.model_dump(),
                    "warnings": dataset.warnings,
                    "provenance": dataset.provenance,
                }
            )
        elif command == "analyze":
            from abil.pipeline import run_analysis
            from abil.reporting import export_result

            result = run_analysis(dataset, config)
            output = export_result(result, args.output, overwrite=args.overwrite)
            _print(
                {
                    "output": str(output),
                    "analysis_id": result.analysis_id,
                    "summary": result.summary,
                    "units": result.units,
                }
            )
        else:
            from abil.experiments import export_sensitivity, run_sensitivity
            from abil.io import load_tracking

            truth = load_tracking(args.truth, metadata=args.metadata) if args.truth else None
            try:
                gaps = [None if g == "off" else float(g) for g in args.gaps]
            except ValueError as exc:
                raise InputValidationError(
                    "Sensitivity gaps must be positive seconds or 'off'"
                ) from exc
            experiment = run_sensitivity(
                dataset,
                config,
                truth,
                thresholds=args.thresholds,
                gaps=gaps,
                windows=args.windows,
                progress=lambda p: LOG.info("Sensitivity %.0f%%", p * 100),
            )
            print(export_sensitivity(experiment, args.output))
    elif command == "video-info":
        from abil.io.video import inspect_video

        _print(inspect_video(args.input))
    elif command == "overlay":
        from abil.io.video import VideoAlignment, export_overlay

        alignment = VideoAlignment.model_validate_json(
            args.alignment.read_text(encoding="utf-8-sig")
        )
        _print(
            export_overlay(
                args.video,
                args.analysis,
                args.output,
                alignment,
                codec=args.codec,
                progress=lambda count, total: LOG.info("Video %s / %s frames", count, total),
            )
        )
    elif command == "ml-demo":
        from abil.ml import generate_ml_demo

        print(generate_ml_demo(args.output, args.seed))
    elif command == "ml-features":
        from abil.ml import extract_collection

        result = extract_collection(args.collection, args.config, output=args.output)
        _print(
            {
                "output": str(args.output),
                "feature_rows": len(result.features),
                "excluded_windows": len(result.excluded),
            }
        )
    elif command == "ml-train":
        from abil.ml import train_collection

        _print(
            train_collection(
                args.collection,
                args.config,
                group_by=args.group_by,
                output=args.output,
                registry=args.registry,
            )
        )
    elif command == "ml-predict":
        from abil.ml import predict_collection

        result = predict_collection(
            args.model_id, args.collection, args.config, registry=args.registry, output=args.output
        )
        _print({"output": str(args.output), "prediction_rows": len(result)})
    elif command == "ml-evaluate":
        from abil.ml import evaluate_registered_model

        _print(evaluate_registered_model(args.model_id, registry=args.registry))
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s: %(message)s"
    )
    try:
        return execute(args)
    except OptionalDependencyError as exc:
        LOG.error("%s", exc)
        return 3
    except (InputValidationError, ValidationError, FileNotFoundError, json.JSONDecodeError) as exc:
        LOG.error("%s", exc)
        return 2
    except Exception:
        LOG.exception("Unexpected execution failure")
        return 1
