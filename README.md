# Maize stem and ear image analysis

Segment maize stem and ear crops, complete ear contours, and measure widths in pixels from UGV and panoramic images. The commands below operate on individual crops or masks. Crop the relevant organ from the source image before running segmentation.

## Setup

Run the following commands from the repository root in a Python 3.10+ environment.

```text
python -m pip install -r requirements.txt
python phenomics.py --help
```

Supply the trained checkpoints used for the corresponding models. This source repository does not bundle them.

| Checkpoint | Task |
| --- | --- |
| `stemnet.pth` | Stem segmentation |
| `cobnet.pth` | Ear segmentation |
| `contour_restoration.pth` | Ear contour completion |

The examples assume the checkpoints are in a local `weights/` directory. Set `--weights` to the actual checkpoint path as needed.

## Example workflow

```text
python phenomics.py segment stem data/ugv_stem.png --weights weights/stemnet.pth --output outputs/ugv_stem_mask.png
python phenomics.py measure ugv outputs/ugv_stem_mask.png

python phenomics.py segment stem data/panorama_stem.png --weights weights/stemnet.pth --output outputs/panorama_stem_mask.png
python phenomics.py measure panorama outputs/panorama_stem_mask.png

python phenomics.py segment ear data/ear.png --weights weights/cobnet.pth --output outputs/ear_mask.png
python phenomics.py restore outputs/ear_mask.png --weights weights/contour_restoration.pth --output outputs/ear_completed.png
python phenomics.py measure ear outputs/ear_completed.png
```

Replace the example input paths with your own crops. Mask outputs are binary PNGs. The measurement commands accept existing binary masks with zero-valued background and print the width in pixels. The measurement routines align the masks before measuring them.

## Standalone segmentation commands

```text
python -m stem_segmentation.predict data/ugv_stem.png --weights weights/stemnet.pth --output outputs/ugv_stem_mask.png
python -m ear_segmentation.predict data/ear.png --weights weights/cobnet.pth --output outputs/ear_mask.png
```

Run both commands from the repository root. The entry points share the same preprocessing and mask export as the combined CLI.

## Source files

| Task | Implementation |
| --- | --- |
| Stem segmentation | [GAM_SP_unet.py](stem_segmentation/GAM_SP_unet.py) |
| Ear segmentation | [GAM_attup_unet.py](ear_segmentation/GAM_attup_unet.py) |
| Orientation adjustment | [Stem and ear alignment functions](orientation_adjustment/README.md) |
| UGV stem pixel-width measurement | [stem_width.py](panoramic_stem_extraction/stem_width.py), `compute_diameter`; standalone [distance-transform batch script](ugv_stem_pixel_extraction/UGVstem%20coarse1.py) and [fixed-row batch variant](ugv_stem_pixel_extraction/UGVstem%20coarse.py) |
| Panoramic stem pixel-width measurement | [stem_width.py](panoramic_stem_extraction/stem_width.py), `panorama_diameter` |
| Ear pixel-width measurement | [corn coarse.py](ear_pixel_extraction/corn%20coarse.py) |
| Ear contour completion | [pred.py](contour_completion/pred.py) |

The UGV route follows the distance-transform measurement used by CornEarDetector. The panorama route takes the median foreground span within the central 20% of the aligned stem. The standalone batch scripts retain their original grouping and spreadsheet outputs.

