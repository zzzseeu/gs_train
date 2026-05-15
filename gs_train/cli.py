from __future__ import annotations

import argparse
import textwrap
from pathlib import Path



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified training framework using YAML config files with optional CLI overrides.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """\
            YAML fields:
              task.type              ml | dl
              task.model             lightgbm | lightgbm_binary | lightgbm_multiclass | rrblup | gblup | ridge | elasticnet | random_forest | mlp | gxe_cross_attention
              data.format            single_task_feature_label | multitask_gxe_prebuilt
              data.features          path to feature csv/parquet
              data.labels            path to label csv/parquet
              data.genotype_features path to multitask genotype csv/parquet
              data.phenotype_table   path to prebuilt multitask phenotype csv/parquet
              data.splits            path to sample split csv/parquet
              data.heldout_cv_fold   outer CV fold held out for evaluation
              data.traits            multitask trait names
              data.environment_columns
                                     multitask environment feature columns
              model.params           model-specific parameters
              tuning.enabled         true | false
              tuning.param_grid      grid search space
              tuning.resources_per_trial
                                     per-trial resources, e.g. {cpu: 2}
              tuning.max_concurrent_trials
                                     max number of concurrent Ray trials
              runtime.seed           random seed
              runtime.ray_num_cpus   total CPUs Ray can use
              output.dir             output directory

            Example:
              python train.py --config configs/lightgbm_example.yaml
              python train.py --config configs/mlp_example.yaml --output-dir ./runs/debug_mlp --disable-tuning
              python train.py --config configs/base.yaml --manifest task_manifest.csv --output-dir ./runs/batch
            """
        ),
    )
    parser.add_argument("--config", required=True, help="Path to the YAML config file.")

    task_group = parser.add_argument_group("Task Overrides")
    task_group.add_argument("--task-type", choices=["ml", "dl"], help="Override task.type from YAML.")
    task_group.add_argument(
        "--model",
        choices=[
            "lightgbm",
            "lightgbm_binary",
            "lightgbm_multiclass",
            "rrblup",
            "gblup",
            "ridge",
            "elasticnet",
            "random_forest",
            "mlp",
            "gxe_cross_attention",
        ],
        help="Override task.model from YAML.",
    )

    runtime_group = parser.add_argument_group("Runtime Overrides")
    runtime_group.add_argument("--seed", type=int, help="Override runtime.seed.")
    runtime_group.add_argument("--output-dir", help="Override output.dir.")
    runtime_group.add_argument(
        "--disable-tuning",
        action="store_true",
        help="Disable tuning.enabled even if YAML sets it to true.",
    )

    manifest_group = parser.add_argument_group("Manifest Batch Runs")
    manifest_group.add_argument(
        "--manifest",
        help="Optional task manifest CSV. When set, each selected manifest row runs as one task.",
    )
    manifest_group.add_argument(
        "--task-id",
        action="append",
        help="Run only the selected task_id. May be repeated or comma-separated.",
    )
    manifest_group.add_argument(
        "--manifest-fail-fast",
        action="store_true",
        help="Stop manifest execution after the first failed task.",
    )

    reporting_group = parser.add_argument_group("Reporting Overrides")
    reporting_group.add_argument(
        "--generate-report",
        action="store_true",
        help="Generate a training report after a successful run.",
    )
    reporting_group.add_argument(
        "--no-generate-report",
        action="store_true",
        help="Disable report generation even if YAML enables it.",
    )
    reporting_group.add_argument(
        "--report-format",
        choices=["html", "pdf", "all"],
        help="Override reporting.format from YAML.",
    )
    reporting_group.add_argument(
        "--report-output-dir",
        help="Override reporting.output_dir from YAML.",
    )
    return parser


def load_yaml_config(path: str | Path) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def main() -> None:
    args = build_parser().parse_args()

    from gs_train.runners import merge_config_overrides, run_from_config, run_manifest_from_config

    config = load_yaml_config(args.config)
    config["config_path"] = str(Path(args.config))
    config = merge_config_overrides(
        config,
        {
            "task_type": args.task_type,
            "model": args.model,
            "seed": args.seed,
            "output_dir": args.output_dir,
            "disable_tuning": args.disable_tuning,
            "generate_report": args.generate_report,
            "no_generate_report": args.no_generate_report,
            "report_format": args.report_format,
            "report_output_dir": args.report_output_dir,
        },
    )
    if args.manifest:
        run_manifest_from_config(
            base_config=config,
            manifest_path=args.manifest,
            task_ids=args.task_id,
            output_dir=args.output_dir or config.get("output", {}).get("dir"),
            fail_fast=args.manifest_fail_fast,
        )
        return
    run_from_config(config)


if __name__ == "__main__":
    main()
