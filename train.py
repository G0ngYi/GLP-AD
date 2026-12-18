import GLPAD_lib
import torch
from torch.cuda.amp import GradScaler, autocast
import argparse
import torch.nn.functional as F
from utils.loss import FocalLoss, BinaryDiceLoss
from dataset import Dataset
from utils.logger import get_logger
from utils.training_utils import (
    print_training_parameters, validate_training_setup, setup_model_training,
    create_optimizer, setup_glocal_refiner, normalize_glocal_layers, check_for_nan,
    compute_segmentation_loss, validate_gradients, save_checkpoint,
    validate_layer_fusion_lrs, set_layer_fusion_optimizer_lr,
    validate_update_lrs, set_update_optimizer_lr,
    use_per_layer_seg_loss,
    validate_voter_lrs, validate_voter_fusion_lrs,
    create_voter_optimizer, setup_global_voter,
    set_voter_main_lr, set_voter_fusion_lr,
    use_per_layer_voter_loss, compute_voter_loss,
    validate_gradients_for_module,
)
from utils.scoring import reduce_anomaly_map, DEFAULT_TOPK_RATIO
from tqdm import tqdm
import numpy as np
import os
import random
from utils.transforms import get_transform

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Faster + compatible
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    # Disable strict deterministic mode
    torch.use_deterministic_algorithms(False)

    import os
    os.environ['PYTHONHASHSEED'] = str(seed)


def compute_classification_loss(anomaly_map, labels, device):
    if anomaly_map is None:
        return torch.tensor(0.0, device=device)

    seg_scores = reduce_anomaly_map(
        anomaly_map,
        mode="topk_mean",
        topk_ratio=DEFAULT_TOPK_RATIO,
    )
    labels_float = labels.float().to(device)
    return F.binary_cross_entropy_with_logits(seg_scores, labels_float)


def train(args):
    logger = get_logger(args.save_path)
    device = args.device
    args.glocal_layers = normalize_glocal_layers(args.glocal_layers)

    resume_ckpt = getattr(args, "resume_checkpoint", None)
    glocal_trainable = args.epoch > 0

    # ---- load checkpoint -------------------------------------------------------
    resume_ckpt_data = None
    if resume_ckpt:
        resume_ckpt_data = torch.load(resume_ckpt, map_location=device)
        # Override Glocal Refiner config from checkpoint
        args.glocal_layers = normalize_glocal_layers(resume_ckpt_data["glocal_layers"])
        args.glocal_dims = resume_ckpt_data["glocal_dims"]
        args.update_eps_global_init = resume_ckpt_data.get("update_eps_global_init", 0.1)
        args.update_eps_local_init = resume_ckpt_data.get("update_eps_local_init", 0.1)
        args.update_use_projection = resume_ckpt_data.get("update_use_projection", True)
        args.update_use_eps_global = resume_ckpt_data.get("update_use_eps_global", True)
        args.update_use_eps_local = resume_ckpt_data.get("update_use_eps_local", True)
        args.use_update = resume_ckpt_data.get("use_update", True)
        args.no_update = not args.use_update
        args.use_learnable_layer_fusion = resume_ckpt_data.get("use_learnable_layer_fusion", False)
        if "layer_fusion_lrs" in resume_ckpt_data:
            args.layer_fusion_lrs = resume_ckpt_data["layer_fusion_lrs"]
        if "layer_fusion_freeze_epochs" in resume_ckpt_data:
            args.layer_fusion_freeze_epochs = resume_ckpt_data["layer_fusion_freeze_epochs"]
        if "seg_loss_schedule" in resume_ckpt_data:
            args.seg_loss_schedule = resume_ckpt_data["seg_loss_schedule"]
        if "seg_staged_freeze_epochs" in resume_ckpt_data:
            args.seg_staged_freeze_epochs = resume_ckpt_data["seg_staged_freeze_epochs"]
        if "image_size" in resume_ckpt_data:
            # the frozen Glocal Refiner was trained at the checkpoint resolution;
            # test.py already restores it from the checkpoint, stage-2 should too
            args.image_size = resume_ckpt_data["image_size"]
        logger.info(f"Loaded Glocal Refiner config from {resume_ckpt}")

    # ---- validation (skip Glocal validations when Glocal is frozen) ----------------
    if glocal_trainable:
        validate_layer_fusion_lrs(args)
        validate_update_lrs(args)
    validate_voter_lrs(args)
    validate_voter_fusion_lrs(args)

    voter_enabled = getattr(args, "voter_epochs", 0) > 0

    if args.backbone.startswith("dinov2"):
        from dinov2_adapter import DINOv2Wrapper
        model = DINOv2Wrapper(model_name_or_path=args.backbone, device=device)
    else:
        try:
            model, _ = GLPAD_lib.load(args.backbone, device=device)
        except RuntimeError as exc:
            logger.error(f"Failed to load backbone {args.backbone}: {exc}")
            raise

    model.eval()
    model.to(device)
    setup_model_training(model)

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
        use_update=not args.no_update,
    )

    # ---- Load state dict (from checkpoint) ------------------------------------
    load_glocal_state = resume_ckpt_data
    if load_glocal_state is not None:
        # the refiner is built from the checkpoint's own config -> keys must match
        glocal_refiner.load_state_dict(load_glocal_state["glocal_refiner"], strict=True)
        src = resume_ckpt
        logger.info(f"Loaded Glocal Refiner weights from {src}")

    # ---- Freeze logic -------------------------------------------------------
    if not glocal_trainable:
        glocal_refiner.eval()
        for p in glocal_refiner.parameters():
            p.requires_grad = False
        logger.info("Glocal Refiner frozen (epoch=0, two-stage / Global Voter mode)")
    else:
        glocal_refiner.train()

    # ---- Global Voter (independent) ------------------------------------------
    global_voter = None
    voter_optimizer = None
    if voter_enabled:
        global_voter = setup_global_voter(args, device, input_dim=model.visual.embed_dim)
        global_voter.train()
        voter_optimizer = create_voter_optimizer(global_voter, args)
        logger.info("Global Voter initialized (independent optimizer)")

    # ViT must collect tokens at all layers used by Glocal Refiner + Global Voter
    vit_out_layers = sorted(set(args.glocal_layers))
    if voter_enabled:
        vit_out_layers = sorted(set(vit_out_layers) | set(getattr(args, "voter_layers", [24])))

    preprocess, target_transform = get_transform(args)
    print_training_parameters(args, logger)
    validate_training_setup(args, model, device, logger)

    train_data = Dataset(
        root=args.train_data_path,
        transform=preprocess,
        target_transform=target_transform,
        dataset_name=args.train_dataset,
    )
    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, shuffle=True)

    optimizer = None
    scheduler = None
    if glocal_trainable:
        optimizer = create_optimizer(glocal_refiner, args)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epoch, eta_min=args.learning_rate * 0.1
        )

    voter_scheduler = None
    if voter_enabled:
        voter_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            voter_optimizer, T_max=args.voter_epochs,
            eta_min=args.voter_lrs[0] * 0.1,
        )

    total_epochs = args.epoch
    if voter_enabled:
        total_epochs = max(total_epochs, args.voter_epochs)

    amp_enabled = False
    scaler = GradScaler(enabled=amp_enabled)
    loss_focal = FocalLoss()
    loss_dice = BinaryDiceLoss()

    for epoch in tqdm(range(total_epochs)):
        train_glocal = epoch < args.epoch
        train_voter = voter_enabled and epoch < args.voter_epochs

        # ---- Glocal Refiner epoch state -----------------------------------------------
        if train_glocal:
            glocal_refiner.train()
            fusion_logits_frozen = (
                args.use_learnable_layer_fusion
                and epoch < args.layer_fusion_freeze_epochs
            )
            if args.use_learnable_layer_fusion and hasattr(glocal_refiner, "layer_fusion_logits"):
                glocal_refiner.layer_fusion_logits.requires_grad_(not fusion_logits_frozen)
                if not fusion_logits_frozen:
                    set_layer_fusion_optimizer_lr(
                        optimizer, args.layer_fusion_lrs[epoch],
                    )

            if not args.no_update:
                set_update_optimizer_lr(optimizer, args.update_lrs[epoch])

            use_legacy_seg = use_per_layer_seg_loss(epoch, args)

        # ---- Global Voter epoch state -----------------------------------------
        if train_voter:
            global_voter.train()
            # Main LR
            set_voter_main_lr(voter_optimizer, args.voter_lrs[epoch])
            # Fusion
            voter_fusion_enabled = getattr(args, "voter_use_fusion", False)
            voter_fusion_frozen = (
                voter_fusion_enabled
                and epoch < getattr(args, "voter_fusion_freeze_epochs", 0)
            )
            if voter_fusion_enabled and hasattr(global_voter, "layer_fusion_logits"):
                global_voter.layer_fusion_logits.requires_grad_(not voter_fusion_frozen)
                if not voter_fusion_frozen:
                    set_voter_fusion_lr(
                        voter_optimizer, args.voter_fusion_lrs[epoch],
                    )
            use_per_layer_voter = use_per_layer_voter_loss(epoch, args)
        else:
            if global_voter is not None:
                global_voter.eval()

        loss_list = []
        image_loss_list = []
        token_relation_loss_list = []
        voter_loss_list = []

        for items in tqdm(train_dataloader):
            image = items['img'].to(device)
            label = items['anomaly']
            gt = items['img_mask'].squeeze(1).to(device)
            gt[gt > 0.5] = 1
            gt[gt <= 0.5] = 0

            # ---- shared ViT forward (only if at least one branch trains) ---
            vit_output = None
            if train_glocal or train_voter:
                with torch.no_grad():
                    vit_output = model.encode_image(image, vit_out_layers)

            # ================================================================
            #  Glocal Refiner pipeline
            # ================================================================
            if train_glocal:
                patch_tokens_by_layer = vit_output['patch_tokens_by_layer']
                cls_tokens_glocal = vit_output['cls_tokens_by_layer']

                def compute_glocal_losses(include_contrastive=True):
                    anomaly_maps_list = glocal_refiner(
                        patch_tokens_by_layer,
                        cls_tokens_glocal,
                        args.image_size,
                    )

                    if include_contrastive:
                        token_relation_val = glocal_refiner.contrastive_loss(margin=0.5)
                        if check_for_nan(token_relation_val, "contrastive_loss", logger, epoch):
                            return None
                    else:
                        token_relation_val = torch.tensor(0.0, device=device)

                    fused_anomaly_map = glocal_refiner.fuse_anomaly_maps(anomaly_maps_list)

                    image_val = compute_classification_loss(fused_anomaly_map, label, device)
                    if check_for_nan(image_val, "image_loss", logger, epoch):
                        return None

                    if use_legacy_seg:
                        similarity_map_list = []
                        for anomaly_map in anomaly_maps_list:
                            anomaly_map_sigmoid = torch.sigmoid(anomaly_map)
                            similarity_map = torch.stack(
                                [1 - anomaly_map_sigmoid, anomaly_map_sigmoid], dim=1,
                            )
                            similarity_map_list.append(similarity_map)
                        seg_val = compute_segmentation_loss(
                            similarity_map_list, gt, loss_focal, loss_dice,
                            no_focal=args.no_focal_loss,
                            no_dice=args.no_dice_loss,
                        )
                    else:
                        fused_sigmoid = torch.sigmoid(fused_anomaly_map)
                        fused_similarity_map = torch.stack(
                            [1 - fused_sigmoid, fused_sigmoid], dim=1,
                        )
                        seg_val = compute_segmentation_loss(
                            [fused_similarity_map], gt, loss_focal, loss_dice,
                            no_focal=args.no_focal_loss,
                            no_dice=args.no_dice_loss,
                        )
                    if check_for_nan(seg_val, "seg_loss", logger, epoch):
                        return None

                    total = image_val + seg_val + token_relation_val
                    return total, seg_val, image_val, token_relation_val

            # ---- Glocal Refiner joint training (full: seg + cls + contrastive) ------------
            if train_glocal:
                optimizer.zero_grad(set_to_none=True)
                with autocast(enabled=amp_enabled):
                    glocal_result = compute_glocal_losses(include_contrastive=not args.no_ctr_loss)

                if glocal_result is None:
                    optimizer.zero_grad(set_to_none=True)
                else:
                    total_loss, seg_loss_val, image_loss_val, token_relation_loss_val = glocal_result

                    if amp_enabled:
                        scaler.scale(total_loss).backward()
                        scaler.unscale_(optimizer)
                    else:
                        total_loss.backward()

                    if validate_gradients(glocal_refiner, logger, epoch):
                        if amp_enabled:
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            optimizer.step()

                    loss_list.append(float(seg_loss_val.detach().item()))
                    image_loss_list.append(float(image_loss_val.detach().item()))
                    token_relation_loss_list.append(float(token_relation_loss_val.detach().item()))

            # ================================================================
            #  Global Voter pipeline (independent)
            # ================================================================
            if train_voter:
                cls_tokens_voter = vit_output['cls_tokens_by_layer']

                voter_optimizer.zero_grad(set_to_none=True)
                per_layer_scores, fused_score = global_voter(cls_tokens_voter)

                voter_loss = compute_voter_loss(
                    per_layer_scores, fused_score, label.to(device), use_per_layer_voter,
                )
                if check_for_nan(voter_loss, "voter_loss", logger, epoch):
                    voter_optimizer.zero_grad(set_to_none=True)
                else:
                    voter_loss.backward()

                    if validate_gradients_for_module(global_voter, logger, epoch, module_name="global_voter"):
                        voter_optimizer.step()

                    voter_loss_list.append(float(voter_loss.detach().item()))

        # ---- end of epoch: scheduler + logging + checkpoint ------------------
        if train_glocal and scheduler is not None:
            scheduler.step()

        if voter_scheduler is not None and train_voter:
            voter_scheduler.step()

        if (epoch + 1) % args.print_freq == 0:
            log_parts = [f'Epoch [{epoch+1}/{total_epochs}]']
            if train_glocal and loss_list:
                log_parts.append(
                    f'seg: {np.mean(loss_list):.4f}, '
                    f'cls: {np.mean(image_loss_list):.4f}'
                )
                if train_glocal and token_relation_loss_list:
                    log_parts.append(f'contra: {np.mean(token_relation_loss_list):.4f}')
                if args.use_learnable_layer_fusion and hasattr(glocal_refiner, "layer_fusion_weights"):
                    fusion_weights = glocal_refiner.layer_fusion_weights().detach().cpu().tolist()
                    log_parts.append(f'Glocal fusion_w: {[round(w, 4) for w in fusion_weights]}')
            if train_voter and voter_loss_list:
                log_parts.append(f'voter: {np.mean(voter_loss_list):.4f}')
                if getattr(args, "voter_use_fusion", False):
                    voter_w = global_voter.layer_fusion_weights().detach().cpu().tolist()
                    log_parts.append(f'Voter fusion_w: {[round(w, 4) for w in voter_w]}')
            if not train_glocal and not train_voter:
                log_parts.append('(idle)')
            logger.info(', '.join(log_parts))

        if (epoch + 1) % args.save_freq == 0:
            save_checkpoint(
                glocal_refiner, args, epoch + 1,
                os.path.join(args.save_path, f'epoch_{epoch + 1}.pth'),
                global_voter=global_voter,
            )

    final_ckp_path = os.path.join(args.save_path, 'final_model.pth')
    save_checkpoint(glocal_refiner, args, total_epochs, final_ckp_path, global_voter=global_voter)
    logger.info(f'Training completed! Model saved to {final_ckp_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser("GLP-AD Training", add_help=True)
    parser.add_argument("--train_data_path", type=str, default="/home/hyn/work/dataset/AD/mvtec", help="train dataset path")
    parser.add_argument("--save_path", type=str, default='./checkpoints', help='path to save results')
    parser.add_argument("--train_dataset", type=str, default='mvtec', help="train dataset name")
    parser.add_argument("--backbone", type=str, default="ViT-L/14@336px",
                        help="Backbone: CLIP model name (ViT-L/14@336px, ...) or dinov2_vitl14")
    parser.add_argument("--glocal_layers", type=int, nargs="+", default=[6, 12, 18, 24],
                        help="ViT layer indices (1-24) where Glocal Refiner modules are attached")
    parser.add_argument("--glocal_dims", type=int, nargs="+", default=[1024, 1024, 1024],
                        help="Shared Glocal Refiner MLP dimensions, e.g. 1024 1024 1024 or 1024 256 256 256")
    # PrototypeUpdate options
    parser.add_argument("--update_eps_global_init", type=float, default=0.1,
                        help="Initial eps_global for Global Prototype Update (default: 0.1)")
    parser.add_argument("--update_eps_local_init", type=float, default=0.1,
                        help="Initial eps_local for Local Prototype Update (default: 0.1)")
    parser.add_argument("--update_use_projection", action="store_true", default=True,
                        help="Use Linear projection W_g/W_l in PrototypeUpdate (default: on)")
    parser.add_argument("--update_no_projection", dest="update_use_projection", action="store_false",
                        help="Direct add without Linear projection in PrototypeUpdate")
    parser.add_argument("--update_use_eps_global", action="store_true", default=True,
                        help="Apply learnable eps_global to Global Prototype Update (default: on)")
    parser.add_argument("--update_no_eps_global", dest="update_use_eps_global", action="store_false",
                        help="Disable learnable eps_global on Global Prototype Update")
    parser.add_argument("--update_use_eps_local", action="store_true", default=True,
                        help="Apply learnable eps_local to Local Prototype Update (default: on)")
    parser.add_argument("--update_no_eps_local", dest="update_use_eps_local", action="store_false",
                        help="Disable learnable eps_local on Local Prototype Update")
    parser.add_argument("--update_lrs", type=float, nargs="+", default=None,
                        help="Per-epoch absolute LR for PrototypeUpdate params (required unless --no_update)")
    parser.add_argument("--no_update", action="store_true",
                        help="Glocal Refiner-only ablation: disable PrototypeUpdate")
    # Layer fusion
    parser.add_argument("--use_learnable_layer_fusion", action="store_true",
                        help="Learn per-layer Glocal Refiner fusion weights via softmax(logits)*L (default: off)")
    parser.add_argument("--layer_fusion_freeze_epochs", type=int, default=0,
                        help="Freeze layer fusion logits for the first N epochs (0=none, N<=--epoch)")
    parser.add_argument("--layer_fusion_lrs", type=float, nargs="+", default=None,
                        help="Per-epoch absolute LR for layer fusion logits (length must equal --epoch)")
    parser.add_argument("--layer_fusion_legacy_seg_while_frozen", action="store_true",
                        help="Legacy: per-layer seg while fusion frozen (if --seg_loss_schedule unset)")
    parser.add_argument(
        "--seg_loss_schedule",
        type=str,
        choices=["per_layer", "fused", "staged"],
        default=None,
        help="Seg loss: per_layer | fused | staged (overrides legacy flag when set)",
    )
    parser.add_argument(
        "--seg_staged_freeze_epochs", type=int, default=1,
        help="For staged seg: per-layer seg for first N epochs (default: 1)",
    )
    # ---- Loss ablation ---------------------------------------------------------
    parser.add_argument("--no_focal_loss", action="store_true",
                        help="Disable Focal Loss (loss ablation)")
    parser.add_argument("--no_dice_loss", action="store_true",
                        help="Disable Dice Loss (loss ablation)")
    parser.add_argument("--no_ctr_loss", action="store_true",
                        help="Disable Contrastive Loss (loss ablation)")
    # ---- Global Voter ---------------------------------------------------------
    parser.add_argument("--voter_layers", type=int, nargs="+", default=[24],
                        help="ViT layers for Global Voter CLS tokens (default: [24])")
    parser.add_argument("--voter_mapper_dims", type=int, nargs="*", default=None,
                        help="Global Voter mapper dims. None/[]=Identity, [D]=Linear, "
                             "[D1 D2 ...]=MLP")
    parser.add_argument("--voter_epochs", type=int, default=0,
                        help="Number of epochs to train Global Voter (0=disabled)")
    parser.add_argument("--voter_lrs", type=float, nargs="+", default=None,
                        help="Per-epoch LR for Global Voter main params (length must equal --voter_epochs)")
    parser.add_argument("--voter_temperature", type=float, default=1.0,
                        help="Temperature for Global Voter cosine similarity logits")
    parser.add_argument("--voter_use_fusion", action="store_true",
                        help="Learn per-layer Global Voter fusion weights")
    parser.add_argument("--voter_fusion_freeze_epochs", type=int, default=0,
                        help="Freeze Global Voter fusion logits for first N epochs")
    parser.add_argument("--voter_fusion_lrs", type=float, nargs="+", default=None,
                        help="Per-epoch LR for Global Voter fusion logits (length must equal --voter_epochs)")
    parser.add_argument("--voter_fusion_legacy", action="store_true",
                        help="Use per-layer loss while Global Voter fusion frozen")
    parser.add_argument(
        "--voter_loss_schedule",
        type=str,
        choices=["per_layer", "fused", "staged"],
        default=None,
        help="Global Voter loss schedule: per_layer | fused | staged (overrides legacy flag when set)",
    )
    parser.add_argument(
        "--voter_staged_freeze_epochs", type=int, default=1,
        help="For staged voter loss: per-layer for first N epochs (default: 1)",
    )
    # -------------------------------------------------------------------------
    parser.add_argument("--epoch", type=int, default=15, help="epochs")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="learning rate")
    parser.add_argument("--batch_size", type=int, default=8, help="batch size")
    parser.add_argument("--image_size", type=int, default=518, help="image size")
    parser.add_argument("--print_freq", type=int, default=1, help="print frequency")
    parser.add_argument("--save_freq", type=int, default=1, help="save frequency")
    parser.add_argument("--seed", type=int, default=111, help="random seed")
    parser.add_argument("--device", type=str, default="cuda:1", help="device to use")
    parser.add_argument("--resume_checkpoint", type=str, default=None,
                        help="Path to checkpoint .pth for loading frozen Glocal Refiner weights (two-stage training)")

    args = parser.parse_args()
    glocal_trainable = args.epoch > 0

    if glocal_trainable and not args.no_update and not args.update_lrs:
        parser.error("--update_lrs is required unless --no_update is set")
    if args.voter_epochs > 0 and not args.voter_lrs:
        parser.error("--voter_lrs is required when --voter_epochs > 0")
    if args.voter_use_fusion:
        if not args.voter_fusion_lrs:
            parser.error("--voter_fusion_lrs is required when --voter_use_fusion is set")
        if getattr(args, "voter_epochs", 0) <= 0:
            parser.error("--voter_epochs must be > 0 when --voter_use_fusion is set")
    setup_seed(args.seed)
    train(args)
