
Underwater Plastic - v8 2025-01-08 9:09am
==============================

This dataset was exported via roboflow.com on December 28, 2026 at 8:03 PM GMT

Roboflow is an end-to-end computer vision platform that helps you
* collaborate with your team on computer vision projects
* collect & organize images
* understand and search unstructured image data
* annotate, and create datasets
* export, train, and deploy computer vision models
* use active learning to improve your dataset over time

For state of the art Computer Vision training notebooks you can use with this dataset,
visit https://github.com/roboflow/notebooks

To find over 100k other datasets and pre-trained models, visit https://universe.roboflow.com

The dataset includes 3484 images.
Micro-nano-macro are annotated in COCO Segmentation format.

The following pre-processing was applied to each image:
* Auto-orientation of pixel data (with EXIF-orientation stripping)
* Resize to 640x640 (Stretch)
* Auto-contrast via adaptive equalization

The following augmentation was applied to create 3 versions of each source image:
* 50% probability of horizontal flip
* Random rotation of between -13 and +13 degrees
* Random brigthness adjustment of between -17 and +17 percent
* Random exposure adjustment of between -10 and +10 percent

The following transformations were applied to the bounding boxes of each image:
* 50% probability of horizontal flip
* Randomly crop between 0 and 20 percent of the bounding box
* Random shear of between -10° to +10° horizontally and -10° to +10° vertically
* Random exposure adjustment of between -10 and +10 percent
* Salt and pepper noise was applied to 0.1 percent of pixels


