# Referring-segmentation evaluation

Run from the repository root:

```bash
bash grounding_eval/run_eval.sh referring-segmentation
```

The evaluator takes scene IDs from `data/manifests/scenes.json`, filters the full `data/annotations/fine_grained_questions_simple.json` list in memory, and maps each scene ID to its prefixed ScanNet episode directory.

Defaults point to scene frames under `data/frames/scannet-v0`, models under `outputs/3dgs/scannet`, GT under `data/ground_truth/labeled_gaussians_scannet200`, and initial-view activation indices under `outputs/views/referring_segmentation/no_novel`.
Every path and activation filename is CLI-configurable.

The output directory is `outputs/grounding/referring_segmentation/evaluation`.
`per_query.json` contains Gaussian-index references and per-query IoUs.
`metrics.json` contains per-scene and aggregate mIoU and Acc@2/5/8/10/15/20.
