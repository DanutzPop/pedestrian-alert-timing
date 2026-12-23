# Test alertă pietoni (phone timing test)

Static page for the timing measurements in the paper. Open it over HTTPS in Safari or Chrome.
It runs YOLOv5n (Ultralytics v7.0 ONNX export converted to 32-bit; the 320-px version has rebuilt grid constants), a simple tracker and the alert scorer.
Latency = camera timestamp to end of scoring, plus the audio output delay the browser reports. "Missed" = processed frames without a box inside tracks of at least 1 s and 5 boxes.
If the current ONNX Runtime does not start on an older browser, the page falls back to version 1.17.3 (backend `wasm-1.17` in the results).

Licences: YOLOv5 model AGPL-3.0 (https://github.com/ultralytics/yolov5); ONNX Runtime MIT.
