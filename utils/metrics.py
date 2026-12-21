from sklearn.metrics import auc, roc_auc_score, average_precision_score, precision_recall_curve
from tabulate import tabulate
import numpy as np
from multiprocessing import Pool, cpu_count
from skimage import measure


def cal_pro_score(masks, amaps, max_step=200, expect_fpr=0.3):
    """CPU Pixel-AUPRO (cflow-ad style)."""
    binary_amaps = np.zeros_like(amaps, dtype=bool)
    min_th, max_th = np.min(amaps), np.max(amaps)
    if max_th <= min_th:
        return 0.0
    delta = (max_th - min_th) / max_step
    pros, fprs = [], []
    for th in np.arange(min_th, max_th, delta):
        binary_amaps[:] = amaps > th
        pro = []
        for i in range(len(amaps)):
            mask = masks[i]
            amap = binary_amaps[i]
            if np.sum(mask) == 0:
                continue
            labeled_mask = measure.label(mask)
            regions = measure.regionprops(labeled_mask)
            for region in regions:
                coords = region.coords
                tp = np.sum(amap[coords[:, 0], coords[:, 1]])
                pro.append(tp / region.area)
        avg_pro = np.mean(pro) if pro else 0
        pros.append(avg_pro)
        fp = np.sum(binary_amaps * (1 - masks))
        total_fp_pixels = np.sum(1 - masks)
        fpr = fp / total_fp_pixels if total_fp_pixels != 0 else 0
        fprs.append(fpr)
    pros, fprs = np.array(pros), np.array(fprs)
    valid = fprs <= expect_fpr
    if not np.any(valid):
        return 0.0
    fpr_valid = fprs[valid]
    pro_valid = pros[valid]
    if len(fpr_valid) < 2:
        return 0.0
    fpr_norm = (fpr_valid - fpr_valid.min()) / (fpr_valid.max() - fpr_valid.min())
    return auc(fpr_norm, pro_valid)


def _to_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _parse_percent(value_str):
    return float(value_str.strip('%'))


def _sample_metrics(gt_sp, pr_sp):
    """Compute sample-level AUROC / F1 / AP from label and score arrays."""
    gt_sp = np.array([float(_to_numpy(v)) for v in gt_sp], dtype=np.float32)
    pr_sp = np.array([float(_to_numpy(v)) for v in pr_sp], dtype=np.float32)
    if gt_sp.size == 0:
        return 0.0, 0.0, 0.0
    auroc = roc_auc_score(gt_sp, pr_sp)
    ap = average_precision_score(gt_sp, pr_sp)
    precisions, recalls, _ = precision_recall_curve(gt_sp, pr_sp)
    f1 = np.max(2 * (precisions * recalls) / (precisions + recalls + 1e-8))
    return float(auroc), float(f1), float(ap)


def _stack_masks_amaps(imgs_masks, anomaly_maps):
    masks, amaps = [], []
    for mask_batch, anomaly_map_batch in zip(imgs_masks, anomaly_maps):
        mask_np = _to_numpy(mask_batch).squeeze()
        amap_np = _to_numpy(anomaly_map_batch).squeeze()
        if mask_np.ndim == 3:
            mask_np = mask_np[0]
        if amap_np.ndim == 3:
            amap_np = amap_np[0]
        masks.append(mask_np.astype(np.float32))
        amaps.append(amap_np.astype(np.float32))
    if not masks:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32)
    return np.stack(masks), np.stack(amaps)


GROUP_COLS = {
    "pixel":    (["Pixel-AUROC", "Pixel-F1", "Pixel-AP", "Pixel-AUPRO"], "pixel"),
    "sample":   (["Sample-AUROC", "Sample-F1", "Sample-AP"],           "sample"),
    "voter":    (["Voter-AUROC", "Voter-F1", "Voter-AP"],              "voter"),
    "mix":      (["Mix-AUROC", "Mix-F1", "Mix-AP"],                    "mix"),
}


def _compute_metrics_for_class(payload):
    """Compute all metrics for a single class (intended to run in one worker process)."""
    (
        obj,
        imgs_masks,
        anomaly_maps,
        gt_sp,
        pr_sp,
        voter_pr_sp,
        mix_pr_sp,
        pro_num_thresholds,
        compute_pixel_pro,
        eval_metrics,
    ) = payload

    values = {}

    if "pixel" in eval_metrics:
        # Flatten with numpy directly instead of Python lists: identical values,
        # orders of magnitude less peak memory at high resolutions.
        gt_px = (
            np.concatenate([
                np.asarray(_to_numpy(m).squeeze().reshape(-1), dtype=np.float32)
                for m in imgs_masks
            ])
            if imgs_masks else np.empty(0, dtype=np.float32)
        )
        pr_px = (
            np.concatenate([
                np.asarray(_to_numpy(a).squeeze().reshape(-1), dtype=np.float32)
                for a in anomaly_maps
            ])
            if anomaly_maps else np.empty(0, dtype=np.float32)
        )
        pixel_auroc = roc_auc_score(gt_px, pr_px) if gt_px.size else 0.0
        pixel_ap = average_precision_score(gt_px, pr_px) if gt_px.size else 0.0
        precisions, recalls, _ = precision_recall_curve(gt_px, pr_px)
        pixel_f1 = np.max(2 * (precisions * recalls) / (precisions + recalls + 1e-8)) if gt_px.size else 0.0
        if compute_pixel_pro:
            masks, amaps = _stack_masks_amaps(imgs_masks, anomaly_maps)
            pixel_aupro = (
                float(cal_pro_score(masks, amaps, max_step=pro_num_thresholds))
                if masks.size else 0.0
            )
        else:
            pixel_aupro = 0.0
        values["pixel"] = [pixel_auroc, pixel_f1, pixel_ap, pixel_aupro]

    if "sample" in eval_metrics:
        values["sample"] = list(_sample_metrics(gt_sp, pr_sp))

    if "voter" in eval_metrics and voter_pr_sp is not None:
        values["voter"] = list(_sample_metrics(gt_sp, voter_pr_sp))

    if "mix" in eval_metrics and mix_pr_sp is not None:
        values["mix"] = list(_sample_metrics(gt_sp, mix_pr_sp))

    row = [obj]
    for group in eval_metrics:
        vals = values.get(group)
        if vals is not None:
            row.extend([f"{v * 100:.1f}" for v in vals])
        else:
            n_cols = len(GROUP_COLS[group][0])
            row.extend(["0.0"] * n_cols)
    return row


def _total_test_images(results, obj_list) -> int:
    return sum(len(results[obj]["anomaly_maps"]) for obj in obj_list)


def _metrics_worker_count(
    num_classes: int,
    total_images: int,
    metrics_workers: int | None = None,
) -> int:
    if metrics_workers is not None:
        return max(1, min(metrics_workers, num_classes))
    if total_images > 5000:
        return 1
    return min(num_classes, cpu_count())


def compute_metrics(
    results,
    obj_list,
    logger,
    metrics_workers: int | None = None,
    pro_num_thresholds: int = 200,
    compute_pixel_pro: bool = True,
    eval_metrics: list[str] | None = None,
    voter_scores: dict[str, list[float]] | None = None,
    mix_scores: dict[str, list[float]] | None = None,
):
    """Compute metrics for specified groups.

    Parameters
    ----------
    eval_metrics : list[str]
        Which metric groups to compute, e.g. ["pixel", "sample", "voter", "mix"].
    voter_scores : dict or None
        {cls_name: [float, ...]} per-class Global Voter anomaly scores.
    mix_scores : dict or None
        {cls_name: [float, ...]} per-class mixed anomaly scores.
    """
    if eval_metrics is None:
        eval_metrics = ["pixel", "sample"]

    num_classes = len(obj_list)
    if num_classes == 0:
        return None

    total_images = _total_test_images(results, obj_list)
    num_workers = _metrics_worker_count(num_classes, total_images, metrics_workers)

    payloads = []
    for obj in obj_list:
        voter_sp = voter_scores.get(obj) if voter_scores else None
        mix_sp = mix_scores.get(obj) if mix_scores else None
        payloads.append((
            obj,
            results[obj]['imgs_masks'],
            results[obj]['anomaly_maps'],
            results[obj]['gt_sp'],
            results[obj]['pr_sp'],
            voter_sp,
            mix_sp,
            pro_num_thresholds,
            compute_pixel_pro,
            eval_metrics,
        ))

    groups_str = ", ".join(eval_metrics)
    pro_note = (
        "Pixel-AUPRO on CPU."
        if compute_pixel_pro and "pixel" in eval_metrics
        else "Pixel-AUPRO disabled."
    )

    if num_workers <= 1:
        logger.info(
            "Computing metrics sequentially (%d classes, %d images, groups=[%s]). %s",
            num_classes, total_images, groups_str, pro_note,
        )
        table_ls = [_compute_metrics_for_class(p) for p in payloads]
    else:
        logger.info(
            "Computing metrics in parallel: %d classes, %d images, %d workers, groups=[%s]. %s",
            num_classes, total_images, num_workers, groups_str, pro_note,
        )
        with Pool(processes=num_workers) as pool:
            table_ls = pool.map(_compute_metrics_for_class, payloads)

    numeric_data = []
    for row in table_ls:
        numeric_values = [_parse_percent(x) for x in row[1:]]
        numeric_data.append(numeric_values)

    mean_values = np.array(numeric_data).mean(axis=0)
    mean_values = [f"{v:.1f}" for v in mean_values]
    table_ls.append(['Mean'] + mean_values)

    headers = ['Class']
    metric_keys = []
    for group in eval_metrics:
        cols, prefix = GROUP_COLS[group]
        headers.extend(cols)
        metric_keys.extend([f"{prefix}_{c.split('-')[1].lower()}" for c in cols])

    results_table = tabulate(table_ls, headers=headers, tablefmt='pipe')
    logger.info("\n%s", results_table)

    return {key: float(val) for key, val in zip(metric_keys, mean_values)}
