import base64
import io
import os
import threading
from pathlib import Path
import nibabel as nib
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import requests
import gradio as gr
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

COLAB_DENOISE_URL = os.environ.get("COLAB_DENOISE_URL", "").strip().rstrip("/")
COLAB_TIMEOUT_S = float(os.environ.get("COLAB_TIMEOUT_S", "45.0"))

# --- מצב כתובת Colab פעילה בזיכרון (ללא שינוי קוד או דיפלוי בין סשנים) ---
_COLAB_STATE_LOCK = threading.Lock()
_ACTIVE_COLAB_URL = COLAB_DENOISE_URL


def _normalize_and_validate_colab_url(url: str) -> str:
    cleaned = (url or "").strip().rstrip("/")
    if not cleaned:
        raise ValueError("יש להזין כתובת Colab.")
    if not cleaned.startswith(("https://", "http://")):
        raise ValueError("כתובת Colab חייבת להתחיל ב-https:// או http://.")
    return cleaned


def get_active_colab_url() -> str:
    with _COLAB_STATE_LOCK:
        return _ACTIVE_COLAB_URL or COLAB_DENOISE_URL


def set_active_colab_url(url: str) -> str:
    global _ACTIVE_COLAB_URL
    normalized = _normalize_and_validate_colab_url(url)
    with _COLAB_STATE_LOCK:
        _ACTIVE_COLAB_URL = normalized
    return normalized


def _probe_colab_health(url: str) -> str:
    probe_timeout = min(COLAB_TIMEOUT_S, 10.0)
    last_exc: Exception | None = None
    for path in ("/health", "/docs", "/"):
        try:
            resp = requests.get(f"{url}{path}", timeout=probe_timeout)
            if resp.status_code < 500:
                return f"Status: Connected to Colab GPU ({path})"
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(f"הבדיקה מול Colab נכשלה ({last_exc!r}).")


def verify_and_connect_colab(colab_url: str) -> tuple[str, str]:
    try:
        normalized = _normalize_and_validate_colab_url(colab_url)
        status = _probe_colab_health(normalized)
        set_active_colab_url(normalized)
        print(f"[INFO] Colab URL verified & stored in memory: {normalized}", flush=True)
        return normalized, status
    except Exception as exc:
        print(f"[WARN] Colab verification failed ({exc!r})", flush=True)
        return (colab_url or "").strip(), f"Status: Disconnected ({exc})"


# --- 2. נרמול וחיתוך ---
def normalize_slice(sl: np.ndarray, modality: str) -> np.ndarray:
    sl = sl.astype(np.float32)
    if modality == "CT":
        low, high = 40.0 - 200.0, 40.0 + 200.0
        return np.clip((sl - low) / (high - low), 0.0, 1.0).astype(np.float32)
    p_low, p_high = np.percentile(sl, [0.5, 99.5])
    return np.clip((sl - p_low) / (p_high - p_low + 1e-12), 0.0, 1.0).astype(np.float32)


def load_nifti_slice(file_obj, z_idx: int | None = None) -> np.ndarray:
    file_path = file_obj if isinstance(file_obj, str) else file_obj.name
    if not os.path.exists(file_path):
        raise gr.Error("קובץ ה-NIfTI הזמני כבר לא קיים בשרת (ייתכן שהשרת אותחל). העלו אותו מחדש.")
    vol = nib.load(file_path).get_fdata(dtype=np.float32)
    # ב-CT יש ערכי HU שליליים מאוד (אוויר), ב-MRI אין
    modality = "CT" if vol.min() < -500 else "MRI"
    if vol.ndim == 4:
        vol = vol[..., 0]
    z = int(vol.shape[2] * 0.5) if z_idx is None else int(np.clip(z_idx, 0, vol.shape[2] - 1))
    sl = vol[:, :, z]
    return normalize_slice(sl, modality)


def load_user_input(nifti_file, img_input, z_idx: int) -> np.ndarray:
    if nifti_file is not None:
        z = None if z_idx < 0 else int(z_idx)
        return load_nifti_slice(nifti_file, z)

    if img_input is not None:
        arr = np.asarray(img_input, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0]
        if arr.max() > 1.0:
            arr = arr / 255.0
        return np.clip(arr, 0.0, 1.0)

    raise gr.Error("העלו קובץ .nii / .nii.gz או תמונה רגילה (PNG/JPG).")


# המספרים כמו בתא השרת שבמחברת
NOISE_NUMS = {"None": -1, "Salt & Pepper": 0, "Rician": 1, "Periodic": 2, "Gaussian": 3}


def _arr01_to_png_bytes(arr_01: np.ndarray) -> bytes:
    u8 = np.clip(np.asarray(arr_01, dtype=np.float32) * 255.0, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(u8, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def _b64_png_to_arr01(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    arr = np.asarray(Image.open(io.BytesIO(raw)).convert("L"), dtype=np.float32) / 255.0
    return np.clip(arr, 0.0, 1.0)


def denoise_on_colab(image, noise_num, noise_level, colab_url):
    url = (colab_url or "").strip().rstrip("/") or get_active_colab_url()
    if not url:
        raise gr.Error("אין חיבור ל-Colab: יש להזין כתובת וללחוץ על בדוק וחבר.")
    try:
        resp = requests.post(
            f"{url}/process",
            files={"file": ("input.png", _arr01_to_png_bytes(image), "image/png")},
            data={"noise_num": noise_num, "noise_level": noise_level},
            timeout=COLAB_TIMEOUT_S,
        )
        resp.raise_for_status()
        payload = resp.json()
        images = [_b64_png_to_arr01(payload[f"{k}_png_b64"]) for k in ("noisy", "denoised", "residual")]
    except Exception as exc:
        print(f"[WARN] Colab call failed ({exc!r})", flush=True)
        raise gr.Error(f"החיבור ל-Colab נכשל, ולכן לא בוצע ניקוי. ({exc})") from exc
    set_active_colab_url(url)
    return images, payload.get("detected_noise", "לא דווח"), payload.get("chosen_model", "לא דווח")


def pipeline(nifti_file, img_input, z_idx, noise_type, noise_level, colab_url):
    base_img = load_user_input(nifti_file, img_input, z_idx)
    (noisy, denoised, residual), detected_noise, chosen = denoise_on_colab(
        base_img, NOISE_NUMS[noise_type], noise_level, colab_url
    )

    # כשמוסיפים רעש כאן, התמונה שהועלתה היא תמונת הייחוס הנקייה
    if noise_type != "None":
        def metrics(img):
            psnr = peak_signal_noise_ratio(base_img, img, data_range=1.0)
            ssim = structural_similarity(base_img, img, data_range=1.0)
            return f"PSNR: {psnr:.2f} dB, SSIM: {ssim:.4f}"

        scores = f"לפני הניקוי: {metrics(noisy)}\nאחרי הניקוי: {metrics(denoised)}"
    else:
        scores = "PSNR ו-SSIM: אין תמונה נקייה להשוואה"

    summary = f"רעש שזוהה: {detected_noise} | פילטר/מודל: {chosen}\n{scores}"
    return noisy, denoised, residual, summary


BASE_DIR = Path(__file__).resolve().parent
INDEX_PATH = BASE_DIR / "templates" / "index.html"
ASSETS_DIR = BASE_DIR / "assets"

lab_theme = gr.themes.Soft(
    primary_hue=gr.themes.colors.slate,
    secondary_hue=gr.themes.colors.blue,
    neutral_hue=gr.themes.colors.slate,
    font=["Times New Roman", "Times", "serif"],
).set(
    body_background_fill="#dce8f2",
    body_background_fill_dark="#dce8f2",
    body_text_color="#1b3d54",
    body_text_color_dark="#1b3d54",
    block_background_fill="#f4f8fb",
    block_background_fill_dark="#f4f8fb",
    block_border_color="#b8cde0",
    block_border_color_dark="#b8cde0",
    block_title_text_color="#1c415b",
    block_label_text_color="#46657c",
    input_background_fill="#e6eff6",
    input_background_fill_dark="#e6eff6",
    input_border_color="#b8cde0",
    button_primary_background_fill="#1f4f73",
    button_primary_background_fill_hover="#153954",
    button_primary_text_color="#ffffff",
    button_secondary_background_fill="#e6eff6",
    button_secondary_border_color="#b8cde0",
    button_secondary_text_color="#1b3d54",
    # כותרות השדות: טקסט כהה בלי תיבה כהה סביבו
    block_title_background_fill="transparent",
    block_title_border_width="0px",
    block_title_padding="0",
    block_label_background_fill="#e6eff6",
    # כפתורי הבחירה (MRI / CT)
    checkbox_label_background_fill="#e6eff6",
    checkbox_label_background_fill_hover="#dce8f2",
    checkbox_label_background_fill_selected="#1f4f73",
    checkbox_label_text_color="#1b3d54",
    checkbox_label_text_color_selected="#ffffff",
)
# אותו מראה בהיר גם כשהדפדפן במצב כהה
for _name in list(vars(lab_theme)):
    if _name.endswith("_dark") and getattr(lab_theme, _name[:-5], None) is not None:
        setattr(lab_theme, _name, getattr(lab_theme, _name[:-5]))

with gr.Blocks(title="Denoising Sandbox (Render)") as demo:
    gr.Markdown("## סנדבוקס ניקוי רעשים (Colab GPU + KNN)", rtl=True)
    with gr.Row(equal_height=True):
        colab_url_in = gr.Textbox(
            value=get_active_colab_url(),
            placeholder="https://xxxx.trycloudflare.com",
            label="כתובת Colab",
            info="חובה לצורך ניקוי",
            scale=4,
        )
        connect_btn = gr.Button("בדוק וחבר Colab", variant="secondary", scale=1)
    colab_status_out = gr.Textbox(
        value=("Status: Connected to Colab GPU" if get_active_colab_url() else "Status: Disconnected"),
        label="סטטוס חיבור",
        interactive=False,
        lines=1,
        max_lines=4,
    )
    file_kind = gr.Radio(["PNG / JPG", "NIfTI"], value="PNG / JPG", label="סוג הקובץ להעלאה")
    with gr.Row():
        nifti_in = gr.File(label="קובץ NIfTI (.nii / .nii.gz)", file_types=[".nii", ".gz"], visible=False)
        img_in = gr.Image(label="תמונה (PNG / JPG)", type="numpy", image_mode="L")
    with gr.Row(equal_height=True):
        z_idx = gr.Number(value=-1, precision=0, label="פרוסה Z", visible=False, info="ברירת המחדל: הפרוסה האמצעית")
    with gr.Row(equal_height=True):
        noise_type = gr.Dropdown(
            ["None", "Gaussian", "Rician", "Salt & Pepper", "Periodic"],
            value="None",
            label="סוג רעש להזרקה",
            info="None לתמונה שכבר רועשת",
        )
        noise_level = gr.Slider(
            0.01,
            0.4,
            value=0.1,
            step=0.01,
            label="עוצמת רעש",
            info="אימון: 0.05-0.2, ובמחזורי 0.1-0.4",
        )
    btn = gr.Button("הרץ ניקוי", variant="primary")
    summary_out = gr.Textbox(label="סיכום ומדדים", lines=3, rtl=True)
    with gr.Row():
        noisy_out = gr.Image(label="קלט / רועשת", image_mode="L")
        denoised_out = gr.Image(label="מנוקה", image_mode="L")
        resid_out = gr.Image(label="שאריות (x4)", image_mode="L")

    # מציגים רק את השדות של הסוג שנבחר, ומנקים את הקובץ של הסוג השני
    def switch_kind(kind):
        is_nifti = kind == "NIfTI"
        return (
            gr.update(visible=is_nifti, value=None),
            gr.update(visible=not is_nifti, value=None),
            gr.update(visible=is_nifti, value=-1),
        )

    file_kind.change(switch_kind, inputs=file_kind, outputs=[nifti_in, img_in, z_idx])

    connect_btn.click(
        fn=verify_and_connect_colab,
        inputs=[colab_url_in],
        outputs=[colab_url_in, colab_status_out],
    )

    btn.click(
        fn=pipeline,
        inputs=[nifti_in, img_in, z_idx, noise_type, noise_level, colab_url_in],
        outputs=[noisy_out, denoised_out, resid_out, summary_out],
    )

app = FastAPI()


class ColabUrlPayload(BaseModel):
    url: str


@app.get("/api/colab-url")
def get_colab_url_api():
    active = get_active_colab_url()
    return {"url": active, "connected": bool(active)}


@app.post("/api/colab-url")
def set_colab_url_api(payload: ColabUrlPayload):
    try:
        normalized = _normalize_and_validate_colab_url(payload.url)
        status = _probe_colab_health(normalized)
        set_active_colab_url(normalized)
        return {"ok": True, "url": normalized, "status": status}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


if ASSETS_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")


@app.get("/")
def serve_index():
    if not INDEX_PATH.exists():
        return {"error": "index.html not found", "base_dir": str(BASE_DIR)}
    return FileResponse(str(INDEX_PATH))


app = gr.mount_gradio_app(app, demo, path="/gradio", theme=lab_theme)

if __name__ == "__main__":
    print("[BOOT] Starting FastAPI + Gradio...", flush=True)
    port = int(os.environ.get("PORT", 7860))
    print(f"[BOOT] Binding on 0.0.0.0:{port}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=port)