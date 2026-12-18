from bisect import bisect
from multiprocessing import Pool, cpu_count

import numpy as np
from scipy.ndimage import label as _connected_components
from sklearn.metrics import auc, roc_auc_score, average_precision_score, precision_recall_curve
from skimage import measure
from tabulate import tabulate


# Integration limit of the official Pixel-AUPRO (MVTec-AD / AnomalyDINO use 0.3)
DEFAULT_PRO_FPR = 0.3


def _trapezoid(x, y, x_max=None):
    """Trapezoidal integration of a discrete curve, optionally cut at ``x_max``.

    If ``x_max`` is not one of the sample points, ``y`` at ``x_max`` is linearly
    interpolated between its neighbours (same convention as the official
    MVTec-AD PRO evaluation).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    correction = 0.0
    if x_max is not None:
        if x_max not in x:
            ins = bisect(list(x), float(x_max))
            if 0 < ins < len(x):
                y_interp = y[ins - 1] + (y[ins] - y[ins - 1]) * (x_max - x[ins - 1]) / (x[ins] - x[ins - 1])
                correction = 0.5 * (y_interp + y[ins - 1]) * (x_max - x[ins - 1])
        keep = x <= x_max
        x, y = x[keep], y[keep]
    if x.size < 2:
        return float(correction)
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1])) + correction)


def compute_pro_curve(masks, amaps, connectivity=8):
    """Exact PRO curve ``(fprs, pros)`` following the official MVTec-AD evaluation.

    Every pixel score is used as a threshold, so the curve does not depend on an
    arbitrary threshold grid.  The connected components of the GT masks are
    computed once (8-connectivity, as in the official evaluation and in
    ``skimage.measure.label``'s default).  Complexity is ``O(P log P)`` in the
    number of pixels ``P``.

    Parameters
    ----------
    masks : array [N, H, W]
        Binary GT masks (any dtype, 0 = normal).
    amaps : array [N, H, W]
        Anomaly maps.

    Returns
    -------
    fprs, pros : np.ndarray
        PRO curve points, starting at (0, 0) and ending at (1, 1).  Empty arrays
        are returned when the curve is undefined (no anomalous pixel at all, or
        constant anomaly maps).
    """
    masks = np.asarray(masks) > 0
    amaps = np.asarray(amaps, dtype=np.float32)
    if masks.size == 0 or not masks.any() or amaps.max() <= amaps.min():
        return np.empty(0), np.empty(0)

    structure = np.ones((3, 3), dtype=int) if connectivity == 8 else None
    n_images, height, width = masks.shape
    fp_change = np.zeros((n_images, height, width), dtype=np.uint32)
    pro_change = np.zeros((n_images, height, width), dtype=np.float64)
    num_ok_pixels = 0
    num_regions = 0

    for i in range(n_images):
        labeled, num_components = _connected_components(masks[i], structure)
        num_regions += int(num_components)
        ok = labeled == 0
        num_ok_pixels += int(ok.sum())
        fp_change[i][ok] = 1
        for k in range(1, num_components + 1):
            region = labeled == k
            pro_change[i][region] = 1.0 / region.sum()

    scores = amaps.ravel()
    order = np.argsort(scores).astype(np.uint32)[::-1]
    scores_sorted = scores[order]
    fp_sorted = fp_change.ravel()[order].astype(np.float64)
    pro_sorted = pro_change.ravel()[order]
    del fp_change, pro_change, order, scores

    fprs = np.cumsum(fp_sorted) / max(num_ok_pixels, 1)
    pros = np.cumsum(pro_sorted) / max(num_regions, 1)
    # merge the points that share the same threshold (keep the last one)
    keep = np.append(np.diff(scores_sorted) != 0, True)
    fprs = np.clip(fprs[keep], None, 1.0)
    pros = np.clip(pros[keep], None, 1.0)
    fprs = np.concatenate(([0.0], fprs, [1.0]))
    pros = np.concatenate(([0.0], pros, [1.0]))
    return fprs, pros


def cal_pro_score(masks, amaps, expect_fpr=DEFAULT_PRO_FPR):
    """Pixel-AUPRO ``pAUPRO@expect_fpr`` with the official MVTec-AD definition.

    ``AUPRO = (1 / expect_fpr) * integral_0^expect_fpr PRO(fpr) dfpr`` where
    ``PRO(fpr)`` is the mean fraction of pixels of each ground-truth connected
    component that is covered by the pixels above the threshold.  This is the
    definition used by the MVTec-AD evaluation code, AnomalyDINO and anomalib,
    so the numbers are directly comparable to the published zero-shot results.
    """
    if not 0.0 < expect_fpr <= 1.0:
        raise ValueError(f"expect_fpr must be in (0, 1], got {expect_fpr}")
    fprs, pros = compute_pro_curve(masks, amaps)
    if fprs.size == 0:
        return 0.0
    return _trapezoid(fprs, pros, x_max=expect_fpr) / expect_fpr


def cal_pro_score_legacy(masks, amaps, max_step=200, expect_fpr=0.3):
    """Legacy approximate Pixel-AUPRO (cflow-ad style), kept for ``--pro_legacy``.

    It samples ``max_step`` evenly spaced thresholds and integrates PRO over the
    observed FPR window (rescaled to [0, 1]) instead of integrating from 0 to
    ``expect_fpr``.  Kept only to reproduce numbers produced by older versions of
    this repository.
    """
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
        pro_legacy,
    ) = payload

    values = {}

    if "pixel" in eval_metrics:
        gt_px, pr_px = [], []
        for mask_batch, anomaly_map_batch in zip(imgs_masks, anomaly_maps):
            gt_px.extend(_to_numpy(mask_batch).squeeze().flatten())
            pr_px.extend(_to_numpy(anomaly_map_batch).squeeze().flatten())
        gt_px = np.asarray(gt_px, dtype=np.float32)
        pr_px = np.asarray(pr_px, dtype=np.float32)
        pixel_auroc = roc_auc_score(gt_px, pr_px) if gt_px.size else 0.0
        pixel_ap = average_precision_score(gt_px, pr_px) if gt_px.size else 0.0
        precisions, recalls, _ = precision_recall_curve(gt_px, pr_px)
        pixel_f1 = np.max(2 * (precisions * recalls) / (precisions + recalls + 1e-8)) if gt_px.size else 0.0
        if compute_pixel_pro:
            masks, amaps = _stack_masks_amaps(imgs_masks, anomaly_maps)
            if masks.size == 0:
                pixel_aupro = 0.0
            elif pro_legacy:
                pixel_aupro = float(
                    cal_pro_score_legacy(masks, amaps, max_step=pro_num_thresholds)
                )
            else:
                pixel_aupro = float(cal_pro_score(masks, amaps, expect_fpr=DEFAULT_PRO_FPR))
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
    pro_legacy: bool = False,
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
    pro_legacy : bool
        Use the legacy approximate Pixel-AUPRO (``cal_pro_score_legacy``) instead
        of the official MVTec-AD ``pAUPRO@0.30`` metric.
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
            pro_legacy,
        ))

    groups_str = ", ".join(eval_metrics)
    if compute_pixel_pro and "pixel" in eval_metrics:
        pro_note = (
            "Pixel-AUPRO (legacy approximation, 200 uniform thresholds) on CPU."
            if pro_legacy
            else f"Pixel-AUPRO pAUPRO@{DEFAULT_PRO_FPR:.2f} (official MVTec-AD metric) on CPU."
        )
    else:
        pro_note = "Pixel-AUPRO disabled."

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
