"""Train YOLO26n on the four-class local export."""
import json
import sys
import os
from pathlib import Path

RUN = Path(__file__).resolve().parent
PREVIOUS = RUN.parent / "exp_v5_detect_run"
sys.path.insert(0, str(PREVIOUS))
import train as previous
os.environ["YOLO_CONFIG_DIR"] = str(RUN / "config")

EXPERIMENT = "exp_v5.1_detect"


def prepare():
    export = RUN.parent / "dataset/medicine-boxes.ndjson"
    header, *rows = map(json.loads, export.read_text("utf8").splitlines())
    header["class_names"]["3"] = "奥美拉唑肠溶胶囊"
    bottle_rows = sorted((r for r in rows if any(b[0] == 3 for b in r.get("annotations", {}).get("boxes", []))),
                         key=lambda r: r["file"])
    # Reserve short contiguous blocks from each shooting session.
    for prefix in ("IMG_20261130", "IMG_20261201"):
        session = [r for r in bottle_rows if r["file"].startswith(prefix)]
        for row in session[:4]:
            row["split"] = "val"
        for row in session[-5:]:
            row["split"] = "test"
    local_export = RUN / "split.ndjson"
    local_export.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in [header, *rows])+"\n",
                            encoding="utf8")
    return previous.prepare(local_export, RUN)


def main():
    yolo = previous.YOLO
    yaml = prepare()
    checkpoint = RUN / EXPERIMENT / "weights/best.pt"
    if "--evaluate" not in sys.argv:
        yolo(str(PREVIOUS / "yolo26n.pt")).train(
            trainer=previous.LocalTrainer, data=str(yaml), project=str(RUN), name=EXPERIMENT,
            epochs=100, patience=0, imgsz=416, batch=8, workers=0, device="cpu",
            freeze=10, amp=False, seed=26, plots=False, verbose=False,
            mosaic=.25, close_mosaic=10, fliplr=0., degrees=8, cache="ram")
    model = yolo(str(checkpoint))
    model.model.names[3] = "奥美拉唑肠溶胶囊"
    output = RUN.parent / (EXPERIMENT+".pt")
    model.save(str(output))
    model = yolo(str(output))
    metrics = model.val(data=str(yaml), split="test", imgsz=416, batch=8, device="cpu",
                        workers=0, plots=True, project=str(RUN), name="test")
    report = {"overall": metrics.results_dict, "classes": {
        model.names[index]: dict(zip(("precision", "recall", "mAP50", "mAP50-95"),
                                    map(float, metrics.class_result(i))))
        for i, index in enumerate(metrics.ap_class_index)}}
    (RUN / "test_metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    output = RUN.parent / (EXPERIMENT+".pt")
    from evaluate_detections import main as evaluate
    evaluate(output,RUN)


if __name__ == "__main__":
    main()
