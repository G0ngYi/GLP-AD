import torchvision.transforms as transforms
from GLPAD_lib.transform import image_transform
from GLPAD_lib.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
from dinov2_adapter.constants import DINOV2_MEAN, DINOV2_STD



def normalize(pred, max_value=None, min_value=None):
    if max_value is None or min_value is None:
        return (pred - pred.min()) / (pred.max() - pred.min())
    else:
        return (pred - min_value) / (max_value - min_value)

def get_transform(args):
    if getattr(args, 'backbone', '').startswith('radio'):
        # RADIO normalizes internally (input_conditioner): only resize + ToTensor.
        preprocess = transforms.Compose([
            transforms.Resize(
                (args.image_size, args.image_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
                antialias=None,
            ),
            transforms.CenterCrop((args.image_size, args.image_size)),
            transforms.Lambda(lambda img: img.convert("RGB")),
            transforms.ToTensor(),
        ])
        target_transform = transforms.Compose([
            transforms.Resize((args.image_size, args.image_size)),
            transforms.CenterCrop(args.image_size),
            transforms.ToTensor()
        ])
        return preprocess, target_transform

    if getattr(args, 'backbone', '').startswith('dinov2'):
        mean, std = DINOV2_MEAN, DINOV2_STD
    else:
        mean, std = OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
    preprocess = image_transform(args.image_size, is_train=False, mean=mean, std=std)
    target_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor()
    ])
    preprocess.transforms[0] = transforms.Resize(size=(args.image_size, args.image_size), interpolation=transforms.InterpolationMode.BICUBIC,
                                                    max_size=None, antialias=None)
    preprocess.transforms[1] = transforms.CenterCrop(size=(args.image_size, args.image_size))
    return preprocess, target_transform
