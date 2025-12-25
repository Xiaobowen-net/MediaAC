import torchvision.transforms as transforms

def get_transforms(config):
    if config is None:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])
    transform_list = []
    for item in config:
        for key, args in item.items():
            if key == "resize":
                transform_list.append(transforms.Resize((args["height"], args["width"])))
            elif key == "random_crop":
                transform_list.append(transforms.RandomCrop((args["height"], args["width"])))
            elif key == "to_tensor":
                transform_list.append(transforms.ToTensor())
            elif key == "normalize":
                transform_list.append(transforms.Normalize(mean=args["mean"], std=args["std"]))
    return transforms.Compose(transform_list)
