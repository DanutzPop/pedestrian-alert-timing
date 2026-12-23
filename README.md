# Pedestrian alert timing test

Web page that measures, on a phone, the path from camera frame to pedestrian alert. It belongs to the paper *Latency matters more than frame rate: timing requirements for pedestrian crossing alerts from a dashboard phone camera* (R. Ș. Fodor, D.-O. Pop; manuscript in preparation).

**Run it:** https://danutzpop.github.io/test-pietoni/ in Chrome (Android) or Safari (iPhone). Images are processed on the phone and are not uploaded. Do not use it while driving.

## What is measured

- **Frames/s:** processed camera frames per second.
- **Latency:** camera timestamp to the end of the alert decision, plus the audio output delay that the browser reports. Median and 95th percentile.
- **People/frame:** average number of people detected in a processed frame. False detections are included, so compare detectors only on the same video.
- **Missed:** processed frames without a box inside tracks of at least 1 s and 5 boxes. People who are never detected are not counted.

The full test warms the phone up for 10 minutes, then measures each configuration over 1000 frames and at least 60 s.

## Detectors

YOLOv5n, YOLOv8n, YOLO11n and YOLO26n with 320 and 640 px inputs, all pretrained on COCO. YOLO26n uses its output without non-maximum suppression. YOLOv5n is the v7.0 ONNX export converted to 32-bit; its 320 px version has rebuilt grid constants. Before each measurement the detector must find people in a stored photo.

## Files

- `index.html`: page and measurement. `core.js`: tracker, alert scorer and statistics. `trees.json`: the scorer's trees.
- `ort*`, `old-ort.min.js`: ONNX Runtime Web 1.31.1, with 1.17.3 as fallback for older browsers.

## Licences

Detectors and test photo: Ultralytics, AGPL-3.0 (https://github.com/ultralytics). ONNX Runtime: MIT.
