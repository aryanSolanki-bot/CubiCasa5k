"""
Minimal local web server: upload a floor plan image, get back the
color-coded segmentation overlay + detection counts. Model loads once at
startup, not per request.

Run from this directory (vendors/cubicasa5k/):
    ../../.venv/bin/uvicorn server:app --reload --port 8000
Then open http://127.0.0.1:8000

/execute is the machine-facing route: takes an image, requires an
x-api-key header, returns the polygon/class-level JSON (build_metadata's
shape) for another project to parse - not a rendered image. / and /segment
stay open, unauthenticated - they're for a human testing locally in a
browser, not the internet-facing contract.
"""
import base64
import io
import os
import secrets
from pathlib import Path

import matplotlib.pyplot as plt
from dotenv import load_dotenv, set_key
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

from visualize import (
    build_metadata,
    discrete_cmap,
    get_model_cached,
    load_image_from_bytes,
    render_overlay,
    segment,
)

ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(ENV_PATH)

API_KEY = os.environ.get("SEGMENTATION_API_KEY")
if not API_KEY:
    API_KEY = secrets.token_urlsafe(32)
    set_key(str(ENV_PATH), "SEGMENTATION_API_KEY", API_KEY)
    print(f"No SEGMENTATION_API_KEY set - generated one and saved it to {ENV_PATH}")
    print(f"SEGMENTATION_API_KEY={API_KEY}")
    print("Copy this into whatever client calls /execute - it won't be printed again.")


def require_api_key(x_api_key: str = Header(None)):
    if not x_api_key or x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Missing or invalid x-api-key")


app = FastAPI()
discrete_cmap()
ROOM_CMAP = plt.get_cmap("rooms")
ICON_CMAP = plt.get_cmap("icons")
MODEL = get_model_cached()

UPLOAD_FORM = """
<h2>Floor Plan Segmentation</h2>
<form action="/segment" method="post" enctype="multipart/form-data">
  <input type="file" name="file" accept="image/*" required>
  <button type="submit">Segment</button>
</form>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return UPLOAD_FORM


@app.post("/segment", response_class=HTMLResponse)
async def segment_endpoint(file: UploadFile = File(...)):
    data = await file.read()
    image, raw_rgb, (height, width) = load_image_from_bytes(data)
    result = segment(image, height, width, MODEL)

    fig = render_overlay(raw_rgb, result["rooms_poly"], result["icons_poly"], ROOM_CMAP, ICON_CMAP)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode()

    return f"""
    {UPLOAD_FORM}
    <p>{len(result['room_polygons'])} rooms, {len(result['polygons'])} walls/openings detected.</p>
    <img src="data:image/png;base64,{b64}" style="max-width:100%">
    """


@app.post("/execute", dependencies=[Depends(require_api_key)])
async def execute(file: UploadFile = File(...)):
    data = await file.read()
    image, raw_rgb, (height, width) = load_image_from_bytes(data)
    result = segment(image, height, width, MODEL)
    return build_metadata(file.filename, width, height, result)
