"""
Training utility functions for GLP-AD
"""
import torch
from .glocal_refiner import build_multilayer_glocal, validate_glocal_config
from .global_voter import build_global_voter


def normalize_glocal_layers(glocal_layers):
    return sorted(set(int(layer) for layer in glocal_layers))


def print_training_parameters(args, logger):
    update_info = ""
    if not getattr(args, "no_update", False):
        update_info = (
            f" | PrototypeUpdate: projection={getattr(args, 'update_use_projection', True)}, "
            f"eps_global={getattr(args, 'update_use_eps_global', True)}, "
            f"eps_local={getattr(args, 'update_use_eps_local', True)}, "
            f"update_lrs={getattr(args, 'update_lrs', None)}"
        )
    use_learnable_layer_fusion = getattr(args, "use_learnable_layer_fusion", False)
    fusion_info = ""
    if use_learnable_layer_fusion:
        fusion_info = (
            f" | Layer fusion: learnable, lrs={getattr(args, 'layer_fusion_lrs', None)}, "
            f"freeze_epochs={getattr(args, 'layer_fusion_freeze_epochs', 0)}, "
            f"legacy_seg_while_frozen={getattr(args, 'layer_fusion_legacy_seg_while_frozen', False)}"
        )
    seg_schedule = getattr(args, "seg_loss_schedule", None)
    seg_info = ""
    if seg_schedule is not None:
        seg_info = (
            f" | Seg loss: {seg_schedule}"
            f" (staged_freeze={getattr(args, 'seg_staged_freeze_epochs', 1)})"
        )
    logger.info(
        f"Training: {args.train_dataset} | Backbone: {args.backbone} | "
        f"Epochs: {args.epoch} | BS: {args.batch_size} | LR: {args.learning_rate} | "
        f"Image: {args.image_size} | Glocal layers: {args.glocal_layers} | Glocal dims: {args.glocal_dims}"
        f"{update_info}{fusion_info}{seg_info}"
    )

    voter_epochs = getattr(args, "voter_epochs", 0)
    if voter_epochs > 0:
        mapper_dims = getattr(args, "voter_mapper_dims", None)
        if mapper_dims is None or len(mapper_dims) == 0:
            mapper_str = "Identity"
        elif len(mapper_dims) == 1:
            mapper_str = f"Linear(1024→{mapper_dims[0]})"
        else:
            mapper_str = f"MLP([1024, {', '.join(str(d) for d in mapper_dims)}])"
        voter_layers = getattr(args, "voter_layers", [24])
        voter_info = (
            f"GlobalVoter | layers: {voter_layers} | mapper: {mapper_str} | "
            f"epochs: {voter_epochs} | lrs: {getattr(args, 'voter_lrs', None)} | "
            f"τ: {getattr(args, 'voter_temperature', 1.0)}"
        )
        use_voter_fusion = getattr(args, "voter_use_fusion", False)
        if use_voter_fusion:
            voter_info += (
                f" | fusion: learnable, lrs={getattr(args, 'voter_fusion_lrs', None)}, "
                f"freeze_epochs={getattr(args, 'voter_fusion_freeze_epochs', 0)}, "
                f"legacy={getattr(args, 'voter_fusion_legacy', False)}"
            )
        voter_schedule = getattr(args, "voter_loss_schedule", None)
        if voter_schedule is not None:
            voter_info += (
                f" | Voter loss: {voter_schedule}"
                f" (staged_freeze={getattr(args, 'voter_staged_freeze_epochs', 1)})"
            )
        logger.info(voter_info)


def use_per_layer_seg_loss(epoch, args):
    """Whether segmentation loss uses per-layer maps at this epoch."""
    schedule = getattr(args, "seg_loss_schedule", None)
    if schedule is None:
        return (
            getattr(args, "use_learnable_layer_fusion", False)
            and getattr(args, "layer_fusion_legacy_seg_while_frozen", False)
            and epoch < getattr(args, "layer_fusion_freeze_epochs", 0)
        )
    if schedule == "per_layer":
        return True
    if schedule == "fused":
        return False
    if schedule == "staged":
        freeze_epochs = getattr(args, "seg_staged_freeze_epochs", 1)
        return epoch < freeze_epochs
    raise ValueError(
        f"seg_loss_schedule must be per_layer, fused, or staged; got {schedule!r}"
    )


def use_per_layer_voter_loss(epoch, args):
    """Whether Global Voter loss uses per-layer scores at this epoch."""
    schedule = getattr(args, "voter_loss_schedule", None)
    if schedule is None:
        use_fusion = getattr(args, "voter_use_fusion", False)
        if not use_fusion:
            return False
        frozen = epoch < getattr(args, "voter_fusion_freeze_epochs", 0)
        legacy = getattr(args, "voter_fusion_legacy", False)
        return frozen and legacy
    if schedule == "per_layer":
        return True
    if schedule == "fused":
        return False
    if schedule == "staged":
        freeze_epochs = getattr(args, "voter_staged_freeze_epochs", 1)
        return epoch < freeze_epochs
    raise ValueError(
        f"voter_loss_schedule must be per_layer, fused, or staged; got {schedule!r}"
    )


def validate_training_setup(args, model, device, logger):
    if isinstance(device, str):
        device = torch.device(device)

    validate_glocal_config(args.glocal_layers, args.glocal_dims, input_dim=model.visual.embed_dim)

    vit_out_layers = sorted(set(args.glocal_layers))
    if getattr(args, "voter_epochs", 0) > 0:
        vit_out_layers = sorted(set(vit_out_layers) | set(getattr(args, "voter_layers", [24])))

    if device.type == 'cuda':
        dummy_input = torch.randn(args.batch_size, 3, args.image_size, args.image_size).to(device)
        with torch.no_grad():
            _ = model.encode_image(dummy_input, vit_out_layers)
        del dummy_input
        torch.cuda.empty_cache()

    import os
    if not os.path.exists(args.train_data_path):
        raise FileNotFoundError(f"Training data path does not exist: {args.train_data_path}")


def setup_model_training(model):
    for param in model.parameters():
        param.requires_grad = False


def validate_layer_fusion_lrs(args):
    if not getattr(args, "use_learnable_layer_fusion", False):
        return
    lrs = getattr(args, "layer_fusion_lrs", None)
    if not lrs or len(lrs) != args.epoch:
        raise ValueError(
            f"--layer_fusion_lrs must provide {args.epoch} values (one per epoch), "
            f"got {None if not lrs else len(lrs)}"
        )
    freeze_epochs = getattr(args, "layer_fusion_freeze_epochs", 0)
    if freeze_epochs < 0 or freeze_epochs > args.epoch:
        raise ValueError(
            f"--layer_fusion_freeze_epochs must be in [0, {args.epoch}], got {freeze_epochs}"
        )


def set_layer_fusion_optimizer_lr(optimizer, lr):
    for group in optimizer.param_groups:
        if group.get("name") == "fusion":
            group["lr"] = lr
            return
    raise RuntimeError("Optimizer has no param group named 'fusion'")


def _is_update_param(param_name: str) -> bool:
    return param_name.startswith("updaters.")


def validate_update_lrs(args):
    if getattr(args, "no_update", False):
        return
    lrs = args.update_lrs
    if not lrs or len(lrs) != args.epoch:
        raise ValueError(
            f"--update_lrs must provide {args.epoch} values (one per epoch), "
            f"got {None if not lrs else len(lrs)}"
        )
    for lr in lrs:
        if lr <= 0:
            raise ValueError(f"--update_lrs values must be > 0, got {lr}")


def set_update_optimizer_lr(optimizer, lr):
    for group in optimizer.param_groups:
        if group.get("name") == "update":
            group["lr"] = lr
            return
    raise RuntimeError("Optimizer has no param group named 'update'")



def validate_voter_lrs(args):
    """Validate voter_lrs length matches voter_epochs."""
    epochs = getattr(args, "voter_epochs", 0)
    if epochs <= 0:
        return
    lrs = getattr(args, "voter_lrs", None)
    if not lrs or len(lrs) != epochs:
        raise ValueError(
            f"--voter_lrs must provide {epochs} values (one per epoch), "
            f"got {None if not lrs else len(lrs)}"
        )
    for lr in lrs:
        if lr <= 0:
            raise ValueError(f"--voter_lrs values must be > 0, got {lr}")
    if getattr(args, "voter_loss_schedule", None) == "staged":
        freeze_epochs = getattr(args, "voter_staged_freeze_epochs", 1)
        if freeze_epochs < 0 or freeze_epochs > epochs:
            raise ValueError(
                f"--voter_staged_freeze_epochs must be in [0, {epochs}], got {freeze_epochs}"
            )


def validate_voter_fusion_lrs(args):
    """Validate voter_fusion_lrs length matches voter_epochs."""
    if not getattr(args, "voter_use_fusion", False):
        return
    epochs = getattr(args, "voter_epochs", 0)
    lrs = getattr(args, "voter_fusion_lrs", None)
    if not lrs or len(lrs) != epochs:
        raise ValueError(
            f"--voter_fusion_lrs must provide {epochs} values (one per epoch), "
            f"got {None if not lrs else len(lrs)}"
        )
    freeze_epochs = getattr(args, "voter_fusion_freeze_epochs", 0)
    if freeze_epochs < 0 or freeze_epochs > epochs:
        raise ValueError(
            f"--voter_fusion_freeze_epochs must be in [0, {epochs}], got {freeze_epochs}"
        )



def create_voter_optimizer(global_voter, args):
    """Create independent AdamW optimizer for Global Voter.

    Groups
    ------
    "voter_main"   : mapper + prototypes    lr=voter_lrs[0]  wd=0.01
    "voter_fusion" : layer_fusion_logits     lr=voter_fusion_lrs[0]  wd=0.0
    """
    main_params = []
    fusion_params = []

    for name, param in global_voter.named_parameters():
        if name == "layer_fusion_logits":
            fusion_params.append(param)
        else:
            main_params.append(param)

    param_groups = [
        {
            "params": main_params,
            "lr": args.voter_lrs[0],
            "weight_decay": 0.01,
            "name": "voter_main",
        },
    ]

    use_fusion = getattr(args, "voter_use_fusion", False)
    if use_fusion and fusion_params:
        param_groups.append({
            "params": fusion_params,
            "lr": args.voter_fusion_lrs[0],
            "weight_decay": 0.0,
            "name": "voter_fusion",
        })

    return torch.optim.AdamW(param_groups, betas=(0.9, 0.999))


def set_voter_main_lr(optimizer, lr):
    """Set LR for Global Voter main group."""
    for group in optimizer.param_groups:
        if group.get("name") == "voter_main":
            group["lr"] = lr
            return
    raise RuntimeError("Global Voter optimizer has no param group named 'voter_main'")


def set_voter_fusion_lr(optimizer, lr):
    """Set LR for Global Voter fusion group."""
    for group in optimizer.param_groups:
        if group.get("name") == "voter_fusion":
            group["lr"] = lr
            return
    raise RuntimeError("Global Voter optimizer has no param group named 'voter_fusion'")



def setup_global_voter(args, device, input_dim=1024):
    """Build GlobalVoter from args."""
    return build_global_voter(
        voter_layers=getattr(args, "voter_layers", [24]),
        input_dim=input_dim,
        mapper_dims=getattr(args, "voter_mapper_dims", None),
        dropout=getattr(args, "dropout", 0.1),
        use_learnable_layer_fusion=getattr(args, "voter_use_fusion", False),
        temperature=getattr(args, "voter_temperature", 1.0),
    ).to(device)



def compute_voter_loss(per_layer_scores, fused_score, labels, use_per_layer):
    """Compute Global Voter classification loss (cross-entropy).

    Parameters
    ----------
    per_layer_scores : list[Tensor[B, 2]]
    fused_score : Tensor[B, 2]
    labels : Tensor[B]  (int, 0=normal, 1=anomaly)
    use_per_layer : bool
        If True, average CE over per-layer scores; else CE on fused score.
    """
    labels_long = labels.long()
    if use_per_layer:
        losses = []
        for score in per_layer_scores:
            losses.append(torch.nn.functional.cross_entropy(score, labels_long))
        return sum(losses) / len(losses)
    return torch.nn.functional.cross_entropy(fused_score, labels_long)



def validate_gradients_for_module(module, logger, epoch, module_name=""):
    """Check for NaN grads and clip; False = skip this step."""
    params = []
    prefix = f"{module_name} " if module_name else ""
    for name, param in module.named_parameters():
        if param.grad is not None:
            if check_for_nan(param.grad, f"{prefix}{name} gradient", logger, epoch):
                return False
            params.append(param)
    if params:
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
    return True


def create_optimizer(glocal_refiner, args):
    main_params = []
    update_params = []
    fusion_params = []
    for name, param in glocal_refiner.named_parameters():
        if not param.requires_grad:
            continue
        if name == "layer_fusion_logits":
            fusion_params.append(param)
        elif _is_update_param(name):
            update_params.append(param)
        else:
            main_params.append(param)

    param_groups = [
        {
            "params": main_params,
            "lr": args.learning_rate,
            "weight_decay": 0.01,
            "name": "main",
        },
    ]
    if update_params and not getattr(args, "no_update", False):
        param_groups.append({
            "params": update_params,
            "lr": args.update_lrs[0],
            "weight_decay": 0.0,
            "name": "update",
        })
    elif update_params:
        raise RuntimeError("PrototypeUpdate parameters found but --no_update is set. "
                           "This should not happen; check setup_glocal_refiner.")
    if fusion_params and getattr(args, "use_learnable_layer_fusion", False):
        param_groups.append({
            "params": fusion_params,
            "lr": args.layer_fusion_lrs[0],
            "weight_decay": 0.0,
            "name": "fusion",
        })

    return torch.optim.AdamW(
        param_groups,
        betas=(0.9, 0.999),
    )


def setup_glocal_refiner(
    glocal_layers,
    glocal_dims,
    device,
    input_dim=1024,
    dropout=0.1,
    update_eps_global_init=0.1,
    update_eps_local_init=0.1,
    update_use_projection=True,
    update_use_eps_global=True,
    update_use_eps_local=True,
    use_learnable_layer_fusion=False,
    use_update=True,
):
    glocal_layers = normalize_glocal_layers(glocal_layers)
    validate_glocal_config(glocal_layers, glocal_dims, input_dim=input_dim)
    return build_multilayer_glocal(
        glocal_layers,
        glocal_dims,
        input_dim=input_dim,
        dropout=dropout,
        update_eps_global_init=update_eps_global_init,
        update_eps_local_init=update_eps_local_init,
        update_use_projection=update_use_projection,
        update_use_eps_global=update_use_eps_global,
        update_use_eps_local=update_use_eps_local,
        use_learnable_layer_fusion=use_learnable_layer_fusion,
        use_update=use_update,
    ).to(device)


def check_for_nan(tensor, name, logger, epoch=None):
    if torch.isnan(tensor).any():
        msg = f"NaN detected in {name}"
        if epoch is not None:
            msg += f" at epoch {epoch+1}"
        logger.error(msg)
        return True
    return False


def compute_segmentation_loss(similarity_map_list, gt, loss_focal, loss_dice, no_focal=False, no_dice=False):
    seg_losses = []
    for similarity_map in similarity_map_list:
        if not no_focal:
            seg_losses.append(loss_focal(similarity_map, gt))
        if not no_dice:
            seg_losses.append(loss_dice(similarity_map[:, 1, :, :], gt))
    return sum(seg_losses) if seg_losses else torch.tensor(0.0, device=gt.device, requires_grad=False)


def validate_gradients(glocal_refiner, logger, epoch):
    for name, param in glocal_refiner.named_parameters():
        if param.grad is not None:
            if check_for_nan(param.grad, f"{name} gradient", logger, epoch):
                return False
    torch.nn.utils.clip_grad_norm_(glocal_refiner.parameters(), max_norm=1.0)
    return True


def save_checkpoint(glocal_refiner, args, epoch, checkpoint_path, global_voter=None):
    checkpoint_data = {
        "glocal_layers": normalize_glocal_layers(args.glocal_layers),
        "glocal_dims": list(args.glocal_dims),
        "glocal_refiner": glocal_refiner.state_dict(),
        "update_eps_global_init": getattr(args, "update_eps_global_init", 0.1),
        "update_eps_local_init": getattr(args, "update_eps_local_init", 0.1),
        "update_use_projection": getattr(args, "update_use_projection", True),
        "update_use_eps_global": getattr(args, "update_use_eps_global", True),
        "update_use_eps_local": getattr(args, "update_use_eps_local", True),
        "update_lrs": list(args.update_lrs) if getattr(args, "update_lrs", None) else None,
        "use_update": not getattr(args, "no_update", False),
        "use_learnable_layer_fusion": getattr(args, "use_learnable_layer_fusion", False),
        "layer_fusion_freeze_epochs": getattr(args, "layer_fusion_freeze_epochs", 0),
        "layer_fusion_lrs": getattr(args, "layer_fusion_lrs", None),
        "layer_fusion_legacy_seg_while_frozen": getattr(
            args, "layer_fusion_legacy_seg_while_frozen", False,
        ),
        "seg_loss_schedule": getattr(args, "seg_loss_schedule", None),
        "seg_staged_freeze_epochs": getattr(args, "seg_staged_freeze_epochs", 1),
        "no_focal_loss": getattr(args, "no_focal_loss", False),
        "no_dice_loss": getattr(args, "no_dice_loss", False),
        "no_ctr_loss": getattr(args, "no_ctr_loss", False),
        "image_size": args.image_size,
        "epoch": epoch,
        "backbone": args.backbone,
        "voter_layers": getattr(args, "voter_layers", [24]),
        "voter_mapper_dims": getattr(args, "voter_mapper_dims", None),
        "voter_epochs": getattr(args, "voter_epochs", 0),
        "voter_lrs": getattr(args, "voter_lrs", None),
        "voter_temperature": getattr(args, "voter_temperature", 1.0),
        "voter_use_fusion": getattr(args, "voter_use_fusion", False),
        "voter_fusion_freeze_epochs": getattr(args, "voter_fusion_freeze_epochs", 0),
        "voter_fusion_lrs": getattr(args, "voter_fusion_lrs", None),
        "voter_fusion_legacy": getattr(args, "voter_fusion_legacy", False),
        "voter_loss_schedule": getattr(args, "voter_loss_schedule", None),
        "voter_staged_freeze_epochs": getattr(args, "voter_staged_freeze_epochs", 1),
    }
    if global_voter is not None:
        checkpoint_data["global_voter"] = global_voter.state_dict()
    torch.save(checkpoint_data, checkpoint_path)
