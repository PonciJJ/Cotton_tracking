# Center ground-truth formats

`tools/evaluate_center_predictions.py` supports the following annotation
formats. Coordinates must correspond to the same image space as the tracker
(256×256 in the current experiment).

## CSV

Required columns:

```text
frame,x,y
```

Optional columns:

```text
track_id,visible
```

Example:

```csv
frame,x,y,track_id,visible
100,123.4,87.2,7,1
101,121.8,90.1,7,1
```

If `track_id` is stable and matches the prediction IDs, use
`--match-mode id`. If the annotations only contain independent centers in
each frame, omit `track_id` and use `--match-mode hungarian` or `auto`.

## JSON

A list of records:

```json
[
  {"frame": 100, "x": 123.4, "y": 87.2, "track_id": 7, "visible": true}
]
```

The evaluator also accepts `{"annotations": [...]}` and frame dictionaries:

```json
{
  "frames": {
    "100": [{"x": 123.4, "y": 87.2}]
  }
}
```

## YOLO label directory

Pass the directory containing one `.txt` file per frame. The last integer in
the filename is interpreted as the frame number. Lines use the standard
normalized YOLO layout:

```text
class_id x_center y_center width height
```

Set `--image-width` and `--image-height` if the annotation resolution is not
256×256. A sixth field, when present, is interpreted as `track_id`.

## Metrics

- Pixel displacement error: mean, median, P90 and RMSE.
- PCK at configurable pixel thresholds.
- Matching precision and recall.
- Separate results for every prediction method and future horizon.

Annotations without persistent IDs are associated to predictions with
minimum-cost Hungarian matching and a configurable maximum distance.
