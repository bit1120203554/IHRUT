import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader

import methods
import utils


MODEL_SPECS = {
    "ihrut": {
        "model_type": "IHRUT",
        "prior_type": "4.24",
        "default_stages": 5,
        "valid_stages": tuple(range(3, 8)),
        "sharing": False,
        "needs_checkpoint": True,
    },
    "inv": {
        "model_type": "INV",
        "prior_type": "",
        "default_stages": 0,
        "valid_stages": (0,),
        "sharing": False,
        "needs_checkpoint": False,
    },
    "fft": {
        "model_type": "FFT",
        "prior_type": "",
        "default_stages": 0,
        "valid_stages": (0,),
        "sharing": False,
        "needs_checkpoint": False,
    },
    "drunet": {
        "model_type": "FFT",
        "prior_type": "ResUNet",
        "default_stages": 1,
        "valid_stages": (1,),
        "sharing": False,
        "prior_nc": [64, 128, 256, 512],
        "prior_nb": 4,
        "needs_checkpoint": True,
    },
    "restormer": {
        "model_type": "FFT",
        "prior_type": "Restormer",
        "default_stages": 1,
        "valid_stages": (1,),
        "sharing": False,
        "needs_checkpoint": True,
    },
    "scunet": {
        "model_type": "FFT",
        "prior_type": "SCUNet",
        "default_stages": 1,
        "valid_stages": (1,),
        "sharing": False,
        "needs_checkpoint": True,
    },
    "sst": {
        "model_type": "FFT",
        "prior_type": "SST",
        "default_stages": 1,
        "valid_stages": (1,),
        "sharing": False,
        "needs_checkpoint": True,
    },
    "sert": {
        "model_type": "FFT",
        "prior_type": "SERT",
        "default_stages": 1,
        "valid_stages": (1,),
        "sharing": False,
        "needs_checkpoint": True,
    },
    "gapnet": {
        "model_type": "GAPNet",
        "prior_type": "",
        "default_stages": 0,
        "valid_stages": (0,),
        "sharing": False,
        "needs_checkpoint": True,
    },
    "padut": {
        "model_type": "PADUT",
        "prior_type": "",
        "default_stages": 5,
        "valid_stages": (3, 5, 7),
        "sharing": False,
        "needs_checkpoint": True,
    },
    "rdluf": {
        "model_type": "mixs2",
        "prior_type": "",
        "default_stages": 3,
        "valid_stages": (3, 5, 7),
        "sharing": False,
        "needs_checkpoint": True,
    },
    "maun": {
        "model_type": "MAUN",
        "prior_type": "",
        "default_stages": 7,
        "valid_stages": (3, 4, 5, 6, 7),
        "sharing": False,
        "needs_checkpoint": True,
    },
}

CHECKPOINTS = {
    ("ihrut", 5): "ISR_IHRUT_4.24_5_hsod-train_1740034733",
    ("ihrut", 7): "ISR_IHRUT_4.24_7_hsod-train_1740139801_hsod-train_1740363592",
    ("drunet", 1): "ISR_FFT_ResUNet_1_hsod-train_1736827951",
    ("restormer", 1): "ISR_FFT_Restormer_1_hsod-train_1736828046",
    ("scunet", 1): "ISR_FFT_SCUNet_1_hsod-train_1736826913",
    ("sst", 1): "ISR_FFT_SST_1_hsod-train_1736913233",
    ("sert", 1): "ISR_FFT_SERT_1_hsod-train_1736777233",
    ("gapnet", 0): "ISR_GAPNet__0_hsod-train_1736913451",
    ("padut", 3): "ISR_PADUT__3_hsod-train_1737479649_hsod-train_1737516860",
    ("padut", 5): "ISR_PADUT__5_hsod-train_1736827842",
    ("rdluf", 3): "ISR_mixs2__3_hsod-train_1736925658",
    ("maun", 3): "ISR_MAUN__3_hsod-train_1737605539",
    ("maun", 5): "ISR_MAUN__5_hsod-train_1737113390_hsod-train_1737462413",
    ("maun", 6): "ISR_MAUN__6_hsod-train_1737882963",
    ("maun", 7): "ISR_MAUN__7_hsod-train_1737167242_hsod-train_1737466149_hsod-train_1737535689",
}


def run_demo(config, dataset, degradation, gain, load_weights=True):
    model = methods.IHRFramework(config, dataset.intf_template, dataset.spec_template)
    if load_weights:
        checkpoint = Path(config.result_path) / "checkpoints" / config.model_name
        utils.load_checkpoint(checkpoint, model.model)
    model.model.to(model.device).eval()

    with TemporaryDirectory(prefix="ihrut-demo-") as directory:
        target = dataset.spec_template.copy()
        target.filename = str(Path(directory) / "gradient.tiff")
        spectral = np.linspace(0.25, 0.9, len(target.channels))[:, None, None]
        spatial = np.linspace(0.15, 0.85, 32)
        target.data = np.rint(
            spectral * (spatial[:, None] + spatial[None, :]) / 2 * target.level
        ).astype(np.uint16)
        target.save()

        samples = methods.ISRSet(
            "demo", True, degradation, [None], [target.filename],
            dataset.intf_template, dataset.spec_template, gain=gain,
        )
        batch = samples.batch(*next(iter(DataLoader(samples, batch_size=1))))
        batch.to(model.device)
        with torch.inference_mode():
            output = model(batch)

        if output.shape != batch.label.shape or not torch.isfinite(output).all():
            raise RuntimeError("The demo produced an invalid reconstruction.")
        metrics = model.eval_single(output[0], batch.label[0])
        print(
            f"{config.model_type} (stages={config.num_stages}) on {model.device}: "
            f"{tuple(batch.src.shape)} -> {tuple(output.shape)}"
        )
        print(f"Synthetic demo PSNR {metrics['psnr']:.2f} dB, SSIM {metrics['ssim']:.4f}")


def run_calibrate(config, dataset, mode="ZZ"):
    degradation = methods.DegregationModel()
    degradation.calibration(config, dataset, mode=mode)


def run_complexity(config, dataset, degradation, gain, height, width):
    from thop import profile

    model = methods.IHRFramework(config, dataset.intf_template, dataset.spec_template)
    model.model.to(model.device).eval()

    with TemporaryDirectory(prefix="ihrut-complexity-") as directory:
        target = dataset.spec_template.copy()
        target.filename = str(Path(directory) / "dummy.tiff")
        target.data = np.zeros((len(target.channels), height, width), dtype=np.uint16)
        target.save()

        samples = methods.ISRSet(
            "complexity", True, degradation, [None], [target.filename],
            dataset.intf_template, dataset.spec_template, gain=gain,
        )
        batch = samples.batch(*next(iter(DataLoader(samples, batch_size=1))))
        batch.to(model.device)
        batch.src = batch.src - batch.D

        total_params = sum(p.numel() for p in model.model.parameters())
        with torch.inference_mode():
            macs, thop_params = profile(model.model, inputs=(batch.src, batch.__dict__), verbose=False)

    print(
        f"{config.model_type} (stages={config.num_stages}, input={height}x{width}): "
        f"Params={total_params / 1e6:.2f} M (thop: {thop_params / 1e6:.2f} M), "
        f"MACs(thop)={macs / 1e9:.2f} G"
    )


def run_eval_traditional(config, dataset, set_name, scene_names=None, max_w=None, device_name="auto"):
    hsi_set = dataset.paths.get("test", {}).get("HSI", {}).get(set_name, {})
    hsi_dir = Path(dataset.root) / "test" / "HSI" / set_name
    if not hsi_set:
        raise FileNotFoundError(f"No prepared HSI samples found in {hsi_dir}.")

    trad_dir = Path(config.result_path) / "output" / set_name / "traditional"
    if not trad_dir.is_dir():
        raise FileNotFoundError(f"No traditional outputs found in {trad_dir}.")

    names = sorted(hsi_set) if scene_names is None else scene_names
    missing = sorted(set(names) - hsi_set.keys())
    if missing:
        raise FileNotFoundError(f"Missing HSI scenes in {hsi_dir}: {', '.join(missing)}")

    trad_files = sorted(trad_dir.glob("*.tiff")) + sorted(trad_dir.glob("*.tif"))
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)

    rows = []
    for name in names:
        candidates = [p for p in trad_files if p.stem == name]
        if not candidates:
            candidates = [p for p in trad_files if f"_{name}_" in p.stem or f"_{name}+" in p.stem]
        if len(candidates) != 1:
            raise FileNotFoundError(
                f"Expected 1 traditional TIFF matching '{name}' in {trad_dir}, found {len(candidates)}."
            )
        gt = dataset.spec_template.template_load(hsi_set[name]).to_tensor().to(torch.float32)
        pred = dataset.spec_template.template_load(str(candidates[0])).to_tensor().to(torch.float32)
        width = gt.shape[-1] if max_w is None else min(max_w, gt.shape[-1], pred.shape[-1])
        pred = torch.clamp(pred[..., :width].to(device), 0, 1)
        gt = gt[..., :width].to(device)
        m = {k: float(v) for k, v in methods.IHRFramework.eval_single(pred, gt).items()}
        rows.append(m)
        print(f"{name}: PSNR {m['psnr']:.2f} dB, SSIM {m['ssim']:.4f}, SAM {m['sam']:.4f}")

    avg_psnr = float(np.mean([r["psnr"] for r in rows]))
    avg_ssim = float(np.mean([r["ssim"] for r in rows]))
    print(f"Average ({len(rows)} scenes, width={max_w or 'full'}): PSNR {avg_psnr:.2f} dB, SSIM {avg_ssim:.4f}")


def main():
    base_common = argparse.ArgumentParser(add_help=False)
    base_common.add_argument("--config", default="config.json", help="Experiment configuration JSON")
    base_common.add_argument("--device", choices=("auto", "cpu", "cuda"), help="Compute device")

    model_common = argparse.ArgumentParser(add_help=False, parents=[base_common])
    model_common.add_argument(
        "--model", choices=tuple(MODEL_SPECS.keys()), default="ihrut",
        help="Model architecture to run (default: ihrut)",
    )
    model_common.add_argument(
        "--stages", type=int, default=None,
        help="Number of unfolding stages (defaults per model, e.g., 5 for ihrut, 7 for maun)",
    )
    model_common.add_argument("--gain", type=int, choices=range(1, 6), default=4)
    model_common.add_argument(
        "--calibration", type=Path, help="Path to calibrated degradation parameters"
    )
    model_common.add_argument(
        "--checkpoint", help="Run directory name inside results/checkpoints"
    )

    parser = argparse.ArgumentParser(description="IHRUT interferometric hyperspectral reconstruction")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", parents=[model_common], help="Reconstruct a generated scene")
    train = commands.add_parser("train", parents=[model_common], help="Train on prepared HSI patches")
    train.add_argument("--dataset", default="hsod-train", help="Name under train/HSI")
    train.add_argument(
        "--paired", action="store_true", help="Read precomputed training interferograms"
    )
    evaluate = commands.add_parser("eval", parents=[model_common], help="Evaluate a model")
    evaluate.add_argument("--dataset", default="Houston", help="Name under test/HSI")
    evaluate.add_argument("--scenes", nargs="+", help="HSI file stems to evaluate")
    evaluate.add_argument(
        "--online-simulation", action="store_true", help="Simulate test interferograms from HSI"
    )
    evaluate.add_argument(
        "--save-output", action="store_true", help="Write reconstructed TIFFs and RGB previews"
    )
    calibrate = commands.add_parser(
        "calibrate", parents=[base_common],
        help="Fit physical degradation parameters from datasets/my_dataset2/calibration",
    )
    calibrate.add_argument("--mode", default="ZZ", help="Calibration mode prefix (default: ZZ)")
    complexity = commands.add_parser(
        "complexity", parents=[model_common],
        help="Measure parameter count and thop MACs on a synthetic input",
    )
    complexity.add_argument("--height", type=int, default=256)
    complexity.add_argument("--width", type=int, default=256)
    eval_trad = commands.add_parser(
        "eval-traditional", parents=[base_common],
        help="Evaluate precomputed traditional TIFF outputs under results/output/<dataset>/traditional",
    )
    eval_trad.add_argument("--dataset", default="hsod-test1", help="Name under test/HSI")
    eval_trad.add_argument("--scenes", nargs="+", help="HSI file stems to evaluate")
    eval_trad.add_argument(
        "--max-w", type=int, default=2048,
        help="Number of detector columns to evaluate (default: 2048, matching Table 2)",
    )
    args = parser.parse_args()

    try:
        config = methods.Config(args.config)
        if args.device is not None:
            config.device = args.device
        dataset = methods.MyDataset2(config)

        if args.command == "calibrate":
            run_calibrate(config, dataset, mode=args.mode)
            return
        if args.command == "eval-traditional":
            run_eval_traditional(
                config, dataset, args.dataset, scene_names=args.scenes,
                max_w=args.max_w, device_name=config.device,
            )
            return

        spec = MODEL_SPECS[args.model]
        stages = spec["default_stages"] if args.stages is None else args.stages
        if stages not in spec["valid_stages"]:
            valid = ", ".join(str(s) for s in spec["valid_stages"])
            parser.error(f"--stages must be one of [{valid}] for model '{args.model}'")

        load_weights = spec["needs_checkpoint"]
        checkpoint = args.checkpoint
        if args.command == "eval" or args.command == "demo":
            if load_weights:
                checkpoint = checkpoint or CHECKPOINTS.get((args.model, stages))
                if checkpoint is None:
                    parser.error(
                        f"--checkpoint is required for model '{args.model}' with {stages} stages"
                    )
            else:
                checkpoint = checkpoint or f"ISR_{spec['model_type']}__0"
        elif args.command == "complexity" and checkpoint is None:
            checkpoint = f"ISR_{spec['model_type']}_{spec['prior_type']}_{stages}"

        config.set_model_params(
            model_type=spec["model_type"],
            model_name=checkpoint,
            loss_type=config.loss,
            num_stages=stages,
            sharing=spec["sharing"],
            prior_type=spec["prior_type"],
            prior_nc=spec.get("prior_nc", 128),
            prior_nb=spec.get("prior_nb", 17),
        )
        degradation = methods.DegregationModel()
        calibration = args.calibration or (
            Path(config.result_path) / "calibration" / "ZZ_1733764060.pkl"
        )
        degradation.load(calibration)
        if args.command == "demo":
            run_demo(config, dataset, degradation, args.gain, load_weights=load_weights)
        elif args.command == "complexity":
            run_complexity(config, dataset, degradation, args.gain, args.height, args.width)
        elif args.command == "train":
            methods.train(
                config, degradation, dataset, args.dataset, gains=[args.gain],
                online_simulation=not args.paired,
            )
        else:
            methods.test(
                config, degradation, dataset, args.dataset, gains=[args.gain],
                online_simulation=args.online_simulation, save_model_out=args.save_output,
                scene_names=args.scenes, load_weights=load_weights,
            )
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"IHRUT: {error}\n")


if __name__ == "__main__":
    main()
