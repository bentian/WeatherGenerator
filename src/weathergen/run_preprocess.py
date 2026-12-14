# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import argparse
import time
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

import weathergen.common.config as config
from weathergen.datasets.data_reader_anemoi import DataReaderAnemoi
from weathergen.datasets.multi_stream_data_sampler import MultiStreamDataSampler
from weathergen.train.utils import (
    TRAIN,
    VAL,
    cfg_keys_to_filter,
    filter_config_by_enabled,
    get_active_stage_config,
)


def preprocess() -> None:
    """Entry point for CPU-only data preprocessing."""
    args = _get_parser().parse_args()
    run_preprocessing(args)


def _get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Load and preprocess data batches without initializing a model.",
    )
    private_config_group = parser.add_mutually_exclusive_group()
    private_config_group.add_argument(
        "--private-config",
        type=Path,
        default=None,
        help="Path to a private config file.",
    )
    private_config_group.add_argument(
        "--no-private-config",
        action="store_true",
        help="Skip private config loading when the supplied configs contain all required paths.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        nargs="*",
        default=[],
        help="Experiment config files in ascending order of precedence.",
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        default=None,
        help="Base config file; defaults to config/default_config.yml.",
    )
    parser.add_argument(
        "--options",
        nargs="+",
        default=[],
        help="Config overrides in parent.nested=value syntax.",
    )
    parser.add_argument("--stage", choices=["train", "val"], default="train")
    parser.add_argument(
        "--max-batches",
        type=_positive_int,
        default=1,
        help="Maximum number of batches to preprocess (default: 1).",
    )
    parser.add_argument(
        "--num-workers",
        type=_nonnegative_int,
        default=0,
        help="DataLoader worker processes (default: 0).",
    )
    return parser


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError("must be an integer") from e
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _nonnegative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError("must be an integer") from e
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def _load_config(args: Namespace, cli_overwrite):
    load_args = (
        args.private_config,
        None,
        None,
        args.base_config,
        *args.config,
        cli_overwrite,
    )
    if not args.no_private_config:
        return config.load_merge_configs(*load_args)

    # The shared loader requires private config even when the experiment config is self-contained.
    with patch.object(config, "_load_private_conf", return_value=OmegaConf.create()):
        return config.load_merge_configs(*load_args)


def _iter_batches_with_date_diagnostics(data_loader):
    original_get = DataReaderAnemoi._get

    def get_with_date_diagnostics(reader, idx, channels_idx):
        try:
            return original_get(reader, idx, channels_idx)
        except AssertionError as error:
            if "datetimes for data points violate window" in str(error):
                indices, window = reader._get_dataset_idxs(idx)
                dates = (
                    reader.ds.dates[indices[0] : indices[-1] + 1]
                    if reader.ds is not None and len(indices)
                    else []
                )
                print(
                    f"Reader date mismatch in stream {reader.stream_info['name']}: "
                    f"idx={idx}, requested [{window.start}, {window.end}), "
                    f"data_start={reader.data_start_time}, period={reader.period}, "
                    f"indices={indices}, selected dates {dates}."
                )
            raise

    with patch.object(DataReaderAnemoi, "_get", get_with_date_diagnostics):
        yield from data_loader


def run_preprocessing(args: Namespace) -> None:
    """Load configured data and preprocess up to the requested number of batches."""
    cli_overwrite = config.from_cli_arglist(args.options)
    cf = _load_config(args, cli_overwrite)

    if "rng_seed" not in cf.data_loading or OmegaConf.is_missing(cf.data_loading, "rng_seed"):
        cf.data_loading.rng_seed = int(time.time())

    cf.streams = config.load_streams(Path(cf.streams_directory))
    cf.rank = 0
    cf.world_size = 1
    cf.local_rank = 0
    cf.with_ddp = False
    cf.data_loading.num_workers = args.num_workers

    training_cfg = filter_config_by_enabled(cf.training_config, cfg_keys_to_filter)
    if args.stage == "val":
        mode_cfg = get_active_stage_config(
            training_cfg, cf.get("validation_config", {}), cfg_keys_to_filter
        )
        stage = VAL
    else:
        mode_cfg = training_cfg
        stage = TRAIN

    dataset = MultiStreamDataSampler(cf, mode_cfg, stage=stage)
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=None,
        batch_sampler=None,
        shuffle=False,
        num_workers=args.num_workers,
    )

    batch_count = 0
    for batch_count, batch in enumerate(
        _iter_batches_with_date_diagnostics(data_loader), start=1
    ):
        print(
            f"Preprocessed batch {batch_count}: "
            f"{len(batch.source_samples)} source samples, "
            f"{len(batch.target_samples)} target samples."
        )
        if batch_count >= args.max_batches:
            break

    if batch_count == 0:
        raise RuntimeError("The data sampler produced no batches to preprocess.")

    print(f"Finished preprocessing {batch_count} batch(es) on CPU.")


if __name__ == "__main__":
    preprocess()
