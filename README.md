# ELP Human Dataset Atlas

**A curated directory of human- and person-centric datasets for Computer Vision research.**

ELP is a research project focused on improving the speed and efficiency of data labeling. As part of this work, we have curated and organized a broad collection of datasets and related resources that may support human/person detection and adjacent computer vision tasks.

This repository makes that resource available to researchers, students, and practitioners who work with human-centric visual data. Alongside the dataset inventory, it includes an evaluation framework designed to assess both image quality and annotation quality.

> **What is included?** 92 dataset and resource entries, a structured dataset inventory, and a 10-criterion evaluation framework.

---

## Repository contents

| File | Description |
|---|---|
| `Human YOLO detection Dataset.xlsx` | Main inventory of 92 human/person-related datasets and resources. Includes source links, available dataset-size information, status fields, scoring entries, and notes. |
| `/Evaluation Criteria for Human Detection Datasets.xlsx` | Evaluation rubric with 10 criteria: 5 for image quality and 5 for annotation quality. |

## Scope and coverage

The inventory brings together resources from a range of human-centric computer vision settings, including:

- **Detection:** person and pedestrian bounding-box datasets.
- **Segmentation:** instance masks and polygon annotations; some can be used to derive bounding boxes.
- **Pose and keypoints:** human keypoint and pose annotations.
- **Tracking and identity:** video sequences, tracking IDs, and person-search resources.
- **Special imaging domains:** thermal/infrared, multispectral, low-light, and RGB–IR data.
- **Special camera viewpoints:** aerial/UAV, overhead, fisheye, and long-range imagery.
- **Special environments:** crowds, surveillance, driving, indoor scenes, sports, search and rescue, and synthetic data.

The collection is intentionally broader than a list of ready-to-train YOLO datasets. Some entries provide direct 2D person boxes, while others provide masks, polygons, keypoints, tracks, rotated boxes, or 3D annotations from which additional preparation or conversion may be required.

## Dataset evaluation framework

The second spreadsheet defines a 10-criterion framework for reviewing dataset suitability. The criteria are divided into two groups:

### Image quality

1. **Resolution** — image dimensions and visual detail available for detecting people.
2. **Color space and bit depth** — color representation and image bit depth.
3. **Lighting and contrast** — visibility of people and body details under different illumination conditions.
4. **Image diversity** — variation in viewpoints, backgrounds, weather, seasons, time of day, and sources.
5. **Optical clarity and quality** — blur, noise, and lens distortion.

### Annotation quality

6. **Bounding-box tightness** — how closely boxes fit the person rather than including unnecessary background.
7. **Annotation completeness** — whether visible people, including small or distant instances, are labeled.
8. **Class consistency** — consistency and correctness of class assignments.
9. **Occlusion handling** — consistency of annotations for partially occluded people.
10. **Duplicate and invalid-label control** — duplicate boxes, zero-area boxes, and invalid coordinates.

The rubric describes rating anchors for **1 (poor)**, **3 (moderate)**, and **5 (excellent)**. The inventory's `Scoring` column reflects the values currently recorded for individual entries; it should not be interpreted as a completed evaluation of every listed resource.

### Current scoring snapshot

In the current version of the inventory:

- **92** dataset/resource entries are listed.
- **18** entries have a numeric value in the `Scoring` column.
- **74** entries are marked `Out of use` in that column.

These figures describe the spreadsheets as currently published and may change as the collection and evaluation process continue.

## How to use this repository

1. **Browse the inventory.** Start with the main Excel file and follow the source link for any dataset you want to investigate.
2. **Check annotation suitability.** Confirm whether the source provides direct person bounding boxes or another annotation type that needs conversion.
3. **Review the dataset notes.** Pay attention to domain, image count, annotation format, potential overlap with other datasets, and any access requirements mentioned in the workbook.
4. **Apply the evaluation rubric.** Use the second Excel file to review image quality and annotation quality consistently.
5. **Prepare the data for your task.** Verify label formats, class definitions, coordinate conventions, train/validation/test splits, and any required preprocessing before combining datasets or training a model.

## Important considerations

- **Verify the original source.** Dataset links, download availability, versions, and access requirements can change. Always consult the official dataset page or paper before downloading.
- **Check the license.** Each dataset has its own license and terms of use. Inclusion in this repository does not grant permission to download, redistribute, or use the underlying data, and does not replace checking attribution or commercial-use restrictions.
- **Not every entry is a drop-in detection dataset.** Some resources are primarily designed for segmentation, pose estimation, tracking, 3D perception, or other tasks. Conversion may be necessary, and some may not be suitable for a standard 2D YOLO pipeline.
- **Watch for overlap.** Some datasets reuse images or video sequences from other collections. Check for duplicates and possible train/test leakage before merging datasets.
- **Treat reported sizes as indicative.** Image counts and archive sizes are reproduced from the inventory and/or its notes; check the original source for the authoritative current figures.
- **Validate labels before training.** Inspect samples for missing annotations, inconsistent class mappings, incorrect boxes, and incompatible coordinate formats.

## Who can benefit from this resource?

This repository is intended for researchers and practitioners working on:

- Human/person and pedestrian detection
- Dataset selection, comparison, and curation
- Segmentation, pose estimation, and multi-object tracking
- Robustness across environments, viewpoints, lighting conditions, and sensors
- Building or evaluating human-centric computer vision systems

## About ELP

This dataset atlas is one output of **ELP**, a research project focused on improving the speed of data labeling. The collection and evaluation framework are shared to make dataset discovery and initial quality assessment more accessible to the computer vision research community.

Further research outputs from ELP will be shared as the project progresses.

---

## Contributions and feedback

Suggestions for additional datasets, corrections to source links, updates to dataset metadata, and feedback on the evaluation criteria are welcome. When suggesting a dataset, please include its official source, annotation types, approximate scale, license/access information, and any known limitations.

**Please cite or acknowledge the ELP repository when this collection is useful to your research.** Add the repository URL and a formal citation here once a permanent GitHub URL or DOI is available.
