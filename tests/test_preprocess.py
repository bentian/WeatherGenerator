from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

import weathergen.run_preprocess as run_preprocess


def test_preprocess_parser_defaults():
    args = run_preprocess._get_parser().parse_args([])

    assert args.stage == "train"
    assert args.max_batches == 1
    assert args.num_workers == 0
    assert not args.no_private_config


def test_preprocess_parser_rejects_nonpositive_batch_limit():
    parser = run_preprocess._get_parser()

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--max-batches", "0"])
    assert exc_info.value.code == 2


def test_run_preprocessing_limits_batches_and_uses_cpu_defaults(monkeypatch, capsys):
    cf = OmegaConf.create(
        {
            "streams_directory": ".",
            "data_loading": {"num_workers": 4},
            "training_config": {
                "losses": {},
                "model_input": {"input": {"enabled": True}},
                "target_input": {},
            },
        }
    )
    monkeypatch.setattr(run_preprocess.config, "from_cli_arglist", lambda _options: {})
    monkeypatch.setattr(run_preprocess.config, "load_merge_configs", lambda *args: cf)
    monkeypatch.setattr(run_preprocess.config, "load_streams", lambda _path: {"test": {}})

    sampler_args = {}

    class FakeSampler:
        def __init__(self, config, mode_cfg, stage):
            sampler_args.update(config=config, mode_cfg=mode_cfg, stage=stage)

    batches = [
        SimpleNamespace(source_samples=[1], target_samples=[1]),
        SimpleNamespace(source_samples=[1, 2], target_samples=[1]),
    ]
    monkeypatch.setattr(run_preprocess, "MultiStreamDataSampler", FakeSampler)
    monkeypatch.setattr(
        run_preprocess.torch.utils.data,
        "DataLoader",
        lambda *_args, **_kwargs: iter(batches),
    )
    args = run_preprocess._get_parser().parse_args(
        ["--max-batches", "1", "--no-private-config"]
    )

    run_preprocess.run_preprocessing(args)

    output = capsys.readouterr().out
    assert "Preprocessed batch 1: 1 source samples, 1 target samples." in output
    assert "Finished preprocessing 1 batch(es) on CPU." in output
    assert cf.rank == 0
    assert cf.world_size == 1
    assert cf.data_loading.num_workers == 0
    assert sampler_args["stage"] == "train"


def test_no_private_config_does_not_resolve_private_repo(monkeypatch):
    base_config = OmegaConf.create({})
    monkeypatch.setattr(
        run_preprocess.config, "_load_base_conf", lambda _base_config: base_config
    )
    monkeypatch.setattr(
        run_preprocess.config, "_sanitize_time_keys", lambda loaded_config: loaded_config
    )
    monkeypatch.setattr(
        run_preprocess.config,
        "get_wg_private_path",
        lambda: pytest.fail("private repo should not be resolved"),
    )
    args = run_preprocess._get_parser().parse_args(["--no-private-config"])

    loaded_config = run_preprocess._load_config(args, {})

    assert loaded_config.from_run_id is None
