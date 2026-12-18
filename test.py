import GLPAD_lib
import torch
import torch.nn.functional as F
import argparse
from dataset import Dataset
from utils.logger import get_logger
from utils.training_utils import setup_glocal_refiner, normalize_glocal_layers, setup_global_voter
from utils.analysis import get_classification_from_segmentation, analyze_classification_distribution
from utils.visualization import visualize_anomaly_results
from utils.metrics import compute_metrics
from scipy.ndimage import gaussian_filter
from tqdm import tqdm
import numpy as np
import json
import os
import random
from utils.transforms import get_transform


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'


def _has_voter_metric(eval_metrics):
    return "voter" in eval_metrics or "mix" in eval_metrics


def _resize_for_pixel_metrics(gt_mask, anomaly_map, size):
    """Resample a (GT mask, anomaly map) pair to ``size`` for pixel-level metrics.

    The anomaly map is resized bilinearly, the binary GT mask with nearest
    neighbour so that it stays {0, 1}. Both inputs/outputs are ``[1, H, W]``.
    """
    mask = F.interpolate(
        gt_mask.unsqueeze(0).float(), size=(size, size), mode="nearest",
    ).squeeze(0)
    amap = F.interpolate(
        anomaly_map.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False,
    ).squeeze(0)
    return mask, amap


def test(args):
    logger = get_logger(args.save_path)
    device = torch.device(args.device)

    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    args.backbone = checkpoint.get("backbone", "ViT-L/14@336px")
    args.image_size = checkpoint.get("image_size", 518)
    args.glocal_layers = normalize_glocal_layers(checkpoint["glocal_layers"])
    args.glocal_dims = checkpoint["glocal_dims"]
    args.update_eps_global_init = checkpoint.get("update_eps_global_init", 0.1)
    args.update_eps_local_init = checkpoint.get("update_eps_local_init", 0.1)
    args.update_use_projection = checkpoint.get("update_use_projection", True)
    args.update_use_eps_global = checkpoint.get("update_use_eps_global", True)
    args.update_use_eps_local = checkpoint.get("update_use_eps_local", True)
    args.update_lrs = checkpoint.get("update_lrs", None)
    args.use_update = checkpoint.get("use_update", True)
    args.use_learnable_layer_fusion = checkpoint.get("use_learnable_layer_fusion", False)

    # Global Voter config from checkpoint
    voter_state = checkpoint.get("global_voter", None)
    if voter_state is not None:
        args.voter_layers = checkpoint.get("voter_layers", [24])
        args.voter_mapper_dims = checkpoint.get("voter_mapper_dims", None)
        args.voter_temperature = checkpoint.get("voter_temperature", 1.0)
        args.voter_use_fusion = checkpoint.get("voter_use_fusion", False)
        args.voter_epochs = checkpoint.get("voter_epochs", 0)

    eval_metrics = args.eval_metrics
    need_voter = voter_state is not None and _has_voter_metric(eval_metrics)

    preprocess, target_transform = get_transform(args)

    if args.backbone.startswith("dinov2"):
        from dinov2_adapter import DINOv2Wrapper
        model = DINOv2Wrapper(model_name_or_path=args.backbone, device=device)
    elif args.backbone.startswith("radio"):
        from radio_adapter import RADIOWrapper
        model = RADIOWrapper(
            model_name_or_path=args.backbone,
            device=device,
            image_size=args.image_size,
        )
    else:
        model, _ = GLPAD_lib.load(args.backbone, device=device)
    model.eval()
    model.to(device)

    glocal_refiner = setup_glocal_refiner(
        args.glocal_layers,
        args.glocal_dims,
        device,
        input_dim=model.visual.embed_dim,
        update_eps_global_init=args.update_eps_global_init,
        update_eps_local_init=args.update_eps_local_init,
        update_use_projection=args.update_use_projection,
        update_use_eps_global=args.update_use_eps_global,
        update_use_eps_local=args.update_use_eps_local,
        use_learnable_layer_fusion=args.use_learnable_layer_fusion,
        use_update=args.use_update,
    )
    glocal_refiner.load_state_dict(checkpoint["glocal_refiner"], strict=False)
    glocal_refiner.eval()

    # ---- Global Voter ---------------------------------------------------------
    global_voter = None
    if need_voter:
        global_voter = setup_global_voter(args, device, input_dim=model.visual.embed_dim)
        global_voter.load_state_dict(voter_state, strict=False)
        global_voter.eval()
        logger.info("Global Voter loaded from checkpoint")

    # ViT out layers
    vit_out_layers = sorted(set(args.glocal_layers))
    if need_voter:
        vit_out_layers = sorted(set(vit_out_layers) | set(args.voter_layers))

    test_data = Dataset(
        root=args.test_data_path,
        transform=preprocess,
        target_transform=target_transform,
        dataset_name=args.test_dataset,
    )
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=1, shuffle=False)
    obj_list = test_data.obj_list

    results = {obj: {'gt_sp': [], 'pr_sp': [], 'imgs_masks': [], 'anomaly_maps': []} for obj in obj_list}

    # Per-class voter & mix scores (collected across all images)
    voter_scores: dict[str, list[float]] = {} if need_voter else None
    mix_scores: dict[str, list[float]] = {} if voter_scores is not None else None
    if voter_scores is not None:
        for obj in obj_list:
            voter_scores[obj] = []
            mix_scores[obj] = []

    all_original_images = []
    all_anomaly_maps = []
    all_gt_masks = []
    all_cls_names = []
    all_anomaly_labels = []
    all_img_paths = []

    fusion_lambda = args.voter_fusion_lambda

    for items in tqdm(test_dataloader):
        image = items['img'].to(device)
        cls_name = items['cls_name'][0]
        gt_mask = items['img_mask']
        gt_mask[gt_mask > 0.5], gt_mask[gt_mask <= 0.5] = 1, 0

        results[cls_name]['gt_sp'].extend(items['anomaly'].detach().cpu())

        with torch.no_grad():
            vision_output = model.encode_image(image, vit_out_layers)
            patch_tokens_by_layer = vision_output['patch_tokens_by_layer']
            cls_tokens_by_layer = vision_output['cls_tokens_by_layer']

            # Glocal Refiner forward
            anomaly_map_list = glocal_refiner(
                patch_tokens_by_layer, cls_tokens_by_layer, args.image_size,
            )

            final_anomaly_map = glocal_refiner.fuse_anomaly_maps(anomaly_map_list).cpu()
            filtered_map = gaussian_filter(final_anomaly_map[0].numpy(), sigma=args.sigma)
            final_anomaly_map = torch.from_numpy(filtered_map).unsqueeze(0)

            # Pixel-level (mask, map) pair.  Optionally resampled to
            # --pixel_eval_size so that pixel metrics can be reported on a
            # common resolution across backbones (e.g. RADIO runs at 768 while
            # the benchmark pixel metrics are reported at 518).  Sample-level
            # scores are always computed from the full-resolution map below.
            pixel_gt_mask, pixel_anomaly_map = gt_mask, final_anomaly_map
            if args.pixel_eval_size and args.pixel_eval_size != args.image_size:
                pixel_gt_mask, pixel_anomaly_map = _resize_for_pixel_metrics(
                    gt_mask, final_anomaly_map, args.pixel_eval_size,
                )
            results[cls_name]['imgs_masks'].append(pixel_gt_mask)
            results[cls_name]['anomaly_maps'].append(pixel_anomaly_map)

            # Global Voter forward
            if global_voter is not None:
                _, voter_fused_score = global_voter(cls_tokens_by_layer)
                voter_prob = global_voter.anomaly_probability(voter_fused_score)  # [B]
                voter_scores[cls_name].append(float(voter_prob.item()))

            all_original_images.append(image.detach().cpu())
            all_anomaly_maps.append(final_anomaly_map)
            all_gt_masks.append(gt_mask)
            all_cls_names.append(cls_name)
            all_anomaly_labels.append(items['anomaly'].item())
            all_img_paths.append(items['img_path'][0])

    # ---- compute Glocal Refiner sample scores & merge into results -------------------
    fused_scores, normalized_anomaly_maps = get_classification_from_segmentation(
        all_anomaly_maps, all_cls_names, results
    )

    # ---- compute mix scores (if voter present) -------------------------
    if voter_scores is not None and mix_scores is not None:
        # Match voter scores to the same image order as fused_scores
        voter_flat = []
        glocal_flat = []
        for i, cls_name in enumerate(all_cls_names):
            voter_flat.append(voter_scores[cls_name].pop(0))
            glocal_flat.append(fused_scores[i])

        # Re-populate voter_scores per class in the correct order
        voter_scores_per_class = {obj: [] for obj in obj_list}
        mix_scores_flat = []
        for i, cls_name in enumerate(all_cls_names):
            voter_score = voter_flat[i]
            glocal_score = glocal_flat[i]
            mix_score = fusion_lambda * glocal_score + (1 - fusion_lambda) * voter_score
            voter_scores_per_class[cls_name].append(voter_score)
            mix_scores[cls_name].append(mix_score)
            mix_scores_flat.append(mix_score)
        # Replace voter_scores with the properly ordered version
        voter_scores = voter_scores_per_class

    # ---- metrics ----------------------------------------------------------
    mean_metrics = compute_metrics(
        results, obj_list, logger,
        compute_pixel_pro=args.compute_pixel_pro,
        eval_metrics=eval_metrics,
        voter_scores=voter_scores,
        mix_scores=mix_scores,
    )
    if mean_metrics is not None:
        metrics_path = os.path.join(args.save_path, "metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(mean_metrics, f, indent=2)
        logger.info("Saved mean metrics to %s", metrics_path)

    if args.enable_analysis:
        analysis_dir = os.path.join(args.save_path, 'analysis')
        analyze_classification_distribution(fused_scores, all_cls_names, all_anomaly_labels, analysis_dir)
        visualize_anomaly_results(
            all_original_images, normalized_anomaly_maps, all_gt_masks, fused_scores,
            all_cls_names, all_img_paths, all_anomaly_labels, args.test_dataset, analysis_dir
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser("GLP-AD Test", add_help=True)
    parser.add_argument("--test_data_path", type=str, required=True, help="test dataset path")
    parser.add_argument("--save_path", type=str, default='./test_results', help='path to save test results')
    parser.add_argument("--test_dataset", type=str, required=True, help="test dataset name")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="path to trained model checkpoint")
    parser.add_argument("--sigma", type=int, default=4, help="gaussian filter sigma")
    parser.add_argument(
        "--pixel_eval_size", type=int, default=None,
        help="Resize anomaly maps / GT masks to this size before pixel-level metrics "
             "(default: keep the checkpoint image size). Sample-level scores are "
             "always computed from the full-resolution map.",
    )
    parser.add_argument("--device", type=str, default="cuda:1", help="device to use")
    parser.add_argument("--enable_analysis", action="store_true", help="enable data analysis and visualization")
    parser.add_argument(
        "--no_pixel_pro",
        dest="compute_pixel_pro",
        action="store_false",
        help="Skip Pixel-AUPRO computation and report 0 (faster evaluation)",
    )
    parser.set_defaults(compute_pixel_pro=True)
    parser.add_argument(
        "--eval_metrics", type=str, nargs="+", default=["pixel", "sample"],
        help="Metric groups to compute: pixel, sample, voter, mix (default: pixel sample)",
    )
    parser.add_argument(
        "--voter_fusion_lambda", type=float, default=0.5,
        help="Weight lambda for mix score: lambda*glocal + (1-lambda)*voter (default: 0.5)",
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed")

    args = parser.parse_args()
    # Backward compatibility: validate choices
    valid = {"pixel", "sample", "voter", "mix"}
    for m in args.eval_metrics:
        if m not in valid:
            parser.error(f"argument --eval_metrics: invalid choice: '{m}' (choose from {sorted(valid)})")
    if args.pixel_eval_size is not None and args.pixel_eval_size <= 0:
        parser.error(f"argument --pixel_eval_size: must be > 0, got {args.pixel_eval_size}")
    setup_seed(args.seed)
    test(args)
