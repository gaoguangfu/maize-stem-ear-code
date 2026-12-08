from argparse import ArgumentParser
from importlib import import_module
from pathlib import Path


def read_mask(path):
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        mask = np.asarray(image.convert("L"))
    return (mask > 0).astype(np.uint8)


def segment(task, image_path, weights, output):
    import cv2
    import numpy as np
    import torch
    from PIL import Image

    if task == "stem":
        from stem_segmentation.GAM_SP_unet import IRUNet_GAM_SP as Model
    else:
        from ear_segmentation.GAM_attup_unet import IRUNet_GAM_Res2 as Model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model(n_channels=3, n_classes=1)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    model.load_state_dict(state)
    model.to(device).eval()
    with Image.open(image_path) as image:
        size = image.size
        rgb = image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
        pixels = np.asarray(rgb, dtype=np.float32) / 255
    tensor = torch.from_numpy(pixels.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.inference_mode():
        mask = (model(tensor).sigmoid()[0, 0] > 0.5).cpu().numpy().astype(np.uint8)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cv2.resize(mask * 255, size, interpolation=cv2.INTER_NEAREST)).save(output)


def restore(mask, weights, output):
    import numpy as np
    import torch
    from PIL import Image
    from contour_completion.pred import ImageRestorationPredictor

    predictor = ImageRestorationPredictor(str(weights))
    tensor, size, _ = predictor.preprocess_image(str(mask))
    with torch.inference_mode():
        restored = predictor.postprocess_image(predictor.model(tensor), size)
    binary = (np.asarray(restored) > 127.5).astype(np.uint8)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(binary * 255).save(output)


def measure(task, path):
    import cv2
    import numpy as np
    from scipy.ndimage import binary_fill_holes

    mask = read_mask(path)
    if not mask.any():
        raise ValueError("The mask contains no foreground pixels.")
    if task == "ear":
        ops = import_module("ear_pixel_extraction.corn coarse")
        aligned = ops.rotate_to_axis(binary_fill_holes(ops.keep_largest_region(mask)).astype(np.uint8))
        return ops.compute_diameter(aligned)

    from panoramic_stem_extraction import stem_width as ops

    binary = ops.keep_largest_region(mask)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    aligned = ops.pca_rotate(binary_fill_holes(closed).astype(np.uint8))
    aligned = binary_fill_holes(ops.crop_to_content(aligned)).astype(np.uint8)
    if task == "panorama":
        return ops.panorama_diameter(aligned)
    return ops.compute_diameter(aligned)


def main():
    parser = ArgumentParser(description="Segment maize organs, complete ear contours, and measure mask widths.")
    commands = parser.add_subparsers(dest="command", required=True)
    segmentation = commands.add_parser("segment")
    segmentation.add_argument("organ", choices=("stem", "ear"))
    segmentation.add_argument("input", type=Path)
    completion = commands.add_parser("restore")
    completion.add_argument("input", type=Path)
    for command in (segmentation, completion):
        command.add_argument("--weights", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    measurement = commands.add_parser("measure")
    measurement.add_argument("mode", choices=("ugv", "panorama", "ear"))
    measurement.add_argument("input", type=Path)
    args = parser.parse_args()
    if args.command == "segment":
        segment(args.organ, args.input, args.weights, args.output)
    elif args.command == "restore":
        restore(args.input, args.weights, args.output)
    else:
        print(f"{measure(args.mode, args.input):.6g} px")


if __name__ == "__main__":
    main()
