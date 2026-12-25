import importlib.util
import json
from pathlib import Path
import cv2
import numpy as np
import streamlit as st


def _load_symbol(file_path, symbol_name, module_name):
    path = Path(file_path)
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception:
        return None
    return getattr(module, symbol_name, None)


_PreprocessorCls = _load_symbol(
    "src/preprocessing/image_preprocessor.py",
    "PCBImagePreprocessor",
    "pcb_image_preprocessor",
)
_DatasetCls = _load_symbol(
    "src/preprocessing/dataset_loader.py",
    "DeepPCBDataset",
    "pcb_dataset_loader",
)
_segment_defects = _load_symbol(
    "src/segmentation/segmentation.py",
    "segment_defects",
    "pcb_segmentation",
)


def _ensure_bgr(img):
    arr = np.asarray(img)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    return arr


def get_dataset_samples(limit=100):
    if _DatasetCls is None:
        return []
    try:
        dataset = _DatasetCls()
        data = dataset.load_all()
        records = []
        for split, items in data.items():
            for idx, rec in enumerate(items):
                records.append((f"{split}:{idx}", split, rec))
                if len(records) >= limit:
                    return records
        return records
    except Exception:
        return []


def load_dataset_sample(record):
    if _DatasetCls is None:
        return None
    try:
        dataset = _DatasetCls()
        return dataset.load_sample(record)
    except Exception:
        return None


def extract_defects_from_mask(mask, min_area=15):
    binary = (np.asarray(mask) > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        boxes.append({
            "x": int(x),
            "y": int(y),
            "w": int(w),
            "h": int(h),
            "area": float(area),
        })
    overlay = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    for idx, b in enumerate(boxes, start=1):
        cv2.rectangle(overlay, (b["x"], b["y"]), (b["x"] + b["w"], b["y"] + b["h"]), (0, 0, 255), 2)
        cv2.putText(
            overlay,
            str(idx),
            (b["x"], max(12, b["y"] - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
        )
    return boxes, overlay


def run_inspection(template_img, test_img, threshold=30, min_area=15, image_id="uploaded"):
    template_bgr = _ensure_bgr(template_img)
    test_bgr = _ensure_bgr(test_img)

    if test_bgr.shape[:2] != template_bgr.shape[:2]:
        test_bgr = cv2.resize(test_bgr, (template_bgr.shape[1], template_bgr.shape[0]))

    status = {
        "dataset": "real" if _DatasetCls is not None else "unavailable",
        "preprocessing": "fallback",
        "registration": "skipped/fallback",
        "segmentation": "fallback",
        "pipeline": "empty (app orchestration)",
    }

    preprocessor = _PreprocessorCls() if _PreprocessorCls is not None else None
    sample = {"image_id": image_id, "template": template_bgr, "test": test_bgr}

    if preprocessor is not None:
        try:
            prep_out = preprocessor.preprocess(sample)
            status["preprocessing"] = "real"
        except Exception:
            template_gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
            test_gray = cv2.cvtColor(test_bgr, cv2.COLOR_BGR2GRAY)
            prep_out = {
                "image_id": image_id,
                "template_gray": template_gray,
                "test_gray": test_gray,
                "difference": cv2.absdiff(template_gray, test_gray),
            }
    else:
        template_gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
        test_gray = cv2.cvtColor(test_bgr, cv2.COLOR_BGR2GRAY)
        prep_out = {
            "image_id": image_id,
            "template_gray": template_gray,
            "test_gray": test_gray,
            "difference": cv2.absdiff(template_gray, test_gray),
        }

    diff = prep_out["difference"]
    thresh_val = int(np.clip(threshold, 0, 255))

    if _segment_defects is not None:
        try:
            mask = _segment_defects(
                template=prep_out["template_gray"],
                test=prep_out["test_gray"],
                threshold=thresh_val,
                difference=diff,
            )
            status["segmentation"] = "real"
        except Exception:
            _, mask = cv2.threshold(diff, thresh_val, 255, cv2.THRESH_BINARY)
    else:
        _, mask = cv2.threshold(diff, thresh_val, 255, cv2.THRESH_BINARY)

    boxes, overlay_bgr = extract_defects_from_mask(mask, min_area=min_area)

    return {
        "image_id": prep_out.get("image_id", image_id),
        "template_gray": prep_out["template_gray"],
        "test_gray": prep_out["test_gray"],
        "difference": diff,
        "mask": mask,
        "overlay_rgb": cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB),
        "boxes": boxes,
        "defect_count": len(boxes),
        "total_defect_area": float(sum(b["area"] for b in boxes)),
        "status": status,
    }


st.set_page_config(page_title="PCBGuard | Inspection Studio", layout="wide")
st.title("PCBGuard — PCB Defect Inspection")

with st.sidebar:
    st.header("Inspection Controls")
    input_mode = st.radio("Source", ["Upload Pair", "DeepPCB Dataset"])
    threshold = st.slider("Threshold", min_value=0, max_value=255, value=30)
    min_area = st.slider("Min Defect Area (px)", min_value=1, max_value=1000, value=15)
    show_boxes = st.checkbox("Draw Bounding Boxes", value=True)

template_bgr = None
test_bgr = None
sample_id = "manual_pair"

if input_mode == "Upload Pair":
    col_tpl, col_tst = st.columns(2)
    with col_tpl:
        tpl_file = st.file_uploader("Template Image", type=["png", "jpg", "jpeg", "bmp"])
    with col_tst:
        tst_file = st.file_uploader("Tested Image", type=["png", "jpg", "jpeg", "bmp"])

    if tpl_file is not None and tst_file is not None:
        tpl_buf = np.frombuffer(tpl_file.read(), dtype=np.uint8)
        tst_buf = np.frombuffer(tst_file.read(), dtype=np.uint8)
        template_bgr = cv2.imdecode(tpl_buf, cv2.IMREAD_COLOR)
        test_bgr = cv2.imdecode(tst_buf, cv2.IMREAD_COLOR)
        sample_id = tst_file.name
else:
    entries = get_dataset_samples(limit=100)
    if not entries:
        st.info("DeepPCB dataset loader is not available or returned no records.")
    else:
        labels = [item[0] for item in entries]
        chosen = st.selectbox("Dataset Record", labels)
        record = next(item[2] for item in entries if item[0] == chosen)
        loaded = load_dataset_sample(record)
        if loaded is not None:
            template_bgr = loaded.get("template")
            test_bgr = loaded.get("test")
            sample_id = str(loaded.get("image_id", chosen))

if template_bgr is not None and test_bgr is not None:
    output = run_inspection(
        template_img=template_bgr,
        test_img=test_bgr,
        threshold=threshold,
        min_area=min_area,
        image_id=sample_id,
    )

    with st.sidebar:
        st.header("Pipeline Status")
        for module_name, state in output["status"].items():
            st.write(f"{module_name}: `{state}`")

    m1, m2, m3 = st.columns(3)
    m1.metric("Sample", output["image_id"])
    m2.metric("Defects", output["defect_count"])
    m3.metric("Total Area (px)", f"{output['total_defect_area']:.1f}")

    g1, g2 = st.columns(2)
    with g1:
        st.subheader("Template")
        st.image(cv2.cvtColor(output["template_gray"], cv2.COLOR_GRAY2RGB), use_container_width=True)
    with g2:
        st.subheader("Tested")
        st.image(cv2.cvtColor(output["test_gray"], cv2.COLOR_GRAY2RGB), use_container_width=True)

    r1, r2, r3 = st.columns(3)
    with r1:
        st.subheader("Difference")
        st.image(cv2.cvtColor(output["difference"], cv2.COLOR_GRAY2RGB), use_container_width=True)
    with r2:
        st.subheader("Mask")
        st.image(cv2.cvtColor(output["mask"], cv2.COLOR_GRAY2RGB), use_container_width=True)
    with r3:
        st.subheader("Result")
        if show_boxes:
            st.image(output["overlay_rgb"], use_container_width=True)
        else:
            st.image(cv2.cvtColor(output["mask"], cv2.COLOR_GRAY2RGB), use_container_width=True)

    if output["boxes"]:
        st.subheader("Detected Regions")
        st.dataframe(output["boxes"], use_container_width=True)

    payload = {
        "image_id": output["image_id"],
        "threshold": threshold,
        "min_area": min_area,
        "defect_count": output["defect_count"],
        "total_area": output["total_defect_area"],
        "status": output["status"],
        "boxes": output["boxes"],
    }
    st.download_button(
        "Export JSON Report",
        data=json.dumps(payload, indent=2),
        file_name=f"{output['image_id']}_report.json",
        mime="application/json",
    )