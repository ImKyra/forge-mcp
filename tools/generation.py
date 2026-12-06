import json
from pathlib import Path

from config import OUTPUT_DIR, TIMEOUT_GENERATION
from mcp_instance import mcp
from utils import (
    decode_and_save,
    encode_image,
    fit_within,
    forge_client,
    format_error,
    image_size,
)


@mcp.tool()
async def txt2img(
    prompt: str,
    negative_prompt: str = "",
    steps: int = 20,
    cfg_scale: float = 7.0,
    width: int = 1024,
    height: int = 1024,
    sampler_name: str = "Euler a",
    scheduler: str | None = None,
    seed: int = -1,
    batch_size: int = 1,
    hires_fix: bool = False,
    hires_scale: float = 1.25,
    hires_denoise: float = 0.6,
    hires_steps: int = 0,
    hires_upscaler: str | None = None,
    save_path: str = "output.png",
    reference_images: list[str] | None = None,
    image_stitch_max_dim: int = 1024,
) -> str:
    """
    Generate one or more images from a text prompt using Stable Diffusion Forge.

    Each image in the batch is saved as <save_path>, <save_path>_1.png, etc.
    Use seed=-1 for a random seed. Returns the seed(s) that were used so the
    result can be reproduced later. Images are saved inside the configured
    OUTPUT_DIR unless save_path is an absolute path.

    Args:
        prompt: Positive prompt describing the desired image.
        negative_prompt: Things to avoid in the image.
        steps: Number of diffusion steps (higher = more detail, slower).
        cfg_scale: Classifier-free guidance scale. Higher = more prompt-adherent.
        width: Image width in pixels (first-pass size when hires_fix is on).
        height: Image height in pixels (first-pass size when hires_fix is on).
        sampler_name: Sampler to use (e.g. 'Euler a', 'DPM++ 2M', 'DDIM').
        scheduler: Noise schedule type (e.g. 'Flux2', 'Simple', 'Karras'). None =
                   automatic selection based on the sampler.
        seed: RNG seed. Use -1 for random.
        batch_size: Number of images to generate in one request.
        hires_fix: Enable high-res fix (two-pass generation). The image is first
                   generated at width×height, then upscaled by hires_scale and
                   re-diffused for extra detail. Final size ≈
                   (width × hires_scale) × (height × hires_scale).
                   Tip: for a 1536×1024 final image use width=768, height=512,
                   hires_scale=2.
        hires_scale: Upscale factor applied to the first pass (default 1.25).
                     Only used when hires_fix is set.
        hires_denoise: Denoising strength of the second (hr) pass
                       (default 0.6). Lower keeps more of the first-pass
                       composition; higher rewrites it for detail.
                       Only used when hires_fix is set.
        hires_steps: Steps for the second pass. 0 = reuse `steps`.
                     Only used when hires_fix is set.
        hires_upscaler: Upscaler for the second pass, e.g. 'Latent',
                        'LDSR', '4x-UltraSharp'. None = latent upscale
                        (default). Only used when hires_fix is set.
        save_path: Filename for the output PNG. Relative paths are placed inside
                   OUTPUT_DIR; absolute paths are used as-is.
        reference_images: Optional paths to one or more reference images, passed to
                         the ImageStitch Integrated extension (Forge Neo built-in).
                         With Flux Kontext / Flux.2-Klein / Qwen-Image-Edit style
                         models this enables multi-reference generation from an empty
                         latent at a custom resolution; with Wan 2.2 I2V it sets the
                         last frame (use batch_size > 1, only the first reference is
                         used). Ignored by other models.
        image_stitch_max_dim: Maximum side length applied to each reference image
                              before encoding (0 = no limit). Only used when
                              reference_images is set. Default: 1024.
    """
    payload = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "steps": steps,
        "cfg_scale": cfg_scale,
        "width": width,
        "height": height,
        "sampler_name": sampler_name,
        "seed": seed,
        "batch_size": batch_size,
    }

    if scheduler:
        payload["scheduler"] = scheduler

    if hires_fix:
        payload["enable_hr"] = True
        # Workarounds for Forge API quirks (the UI never hits these):
        # - the txt2img schema has no default for denoising_strength, so an
        #   omitted value arrives as None and crashes the hr pass in
        #   setup_img2img_steps (`p.denoising_strength > 0`);
        # - hr_additional_modules=None crashes processing.py
        #   ("Use same choices" not in None).
        payload["denoising_strength"] = hires_denoise
        payload["hr_additional_modules"] = ["Use same choices"]
        payload["hr_scale"] = hires_scale
        if hires_steps > 0:
            payload["hr_second_pass_steps"] = hires_steps
        if hires_upscaler:
            payload["hr_upscaler"] = hires_upscaler

    if reference_images:
        stitch_args, error = _build_image_stitch(reference_images, image_stitch_max_dim)
        if error:
            return error
        payload["alwayson_scripts"] = stitch_args

    async with forge_client(TIMEOUT_GENERATION) as client:
        response = await client.post("/sdapi/v1/txt2img", json=payload)

    if response.status_code != 200:
        return format_error(response)

    data = response.json()
    images = data.get("images", [])
    seeds = _extract_seeds(data.get("info"), seed, len(images))

    base = _resolve_path(save_path)
    saved = []
    for i, img_b64 in enumerate(images):
        out = base if i == 0 else base.with_stem(f"{base.stem}_{i}")
        decode_and_save(img_b64, str(out))
        saved.append(str(out))

    return (
        f"Generated {len(saved)} image(s).\n"
        f"Saved to: {', '.join(saved)}\n"
        f"Seeds used: {seeds}"
    )


@mcp.tool()
async def img2img(
    image_path: str,
    prompt: str,
    negative_prompt: str = "",
    denoising_strength: float = 0.6,
    steps: int = 20,
    cfg_scale: float = 7.0,
    width: int = 0,
    height: int = 0,
    sampler_name: str = "Euler a",
    scheduler: str | None = None,
    seed: int = -1,
    save_path: str = "output_img2img.png",
    reference_images: list[str] | None = None,
    image_stitch_max_dim: int = 1024,
    resize_mode: int = 1,
    max_megapixels: float = 2.0,
) -> str:
    """
    Transform an existing image guided by a text prompt (image-to-image).

    Useful for restyling character art, adding details to maps, converting
    sketches to finished illustrations, or applying a new art style.

    Args:
        image_path: Path to the source image file (PNG/JPG).
        prompt: Positive prompt describing the desired result.
        negative_prompt: Things to avoid in the output.
        denoising_strength: How much to change the image. 0 = no change,
                            1 = full re-render. Note: with Flux.2-Klein (edit
                            mode) the source stays anchored via reference
                            conditioning even at 1.0, so use 1.0 for content
                            changes and lower values for subtler edits.
        steps: Diffusion steps.
        cfg_scale: Prompt adherence strength.
        width: Output width in pixels. 0 (default) = auto: the source image
               size, scaled down to fit under max_megapixels. If only one of
               width/height is given, the other is derived from the source
               aspect ratio.
        height: Output height in pixels. See `width`.
        sampler_name: Sampler to use.
        scheduler: Noise schedule type (e.g. 'Flux2', 'Simple', 'Karras'). None =
                   automatic selection based on the sampler.
        seed: RNG seed (-1 for random).
        save_path: Filename for the output PNG. Relative paths land in OUTPUT_DIR.
        reference_images: Optional paths to one or more additional reference images,
                         passed to the ImageStitch Integrated extension alongside the
                         init image (multi-input for Flux Kontext / Qwen-Image-Edit
                         style models; first + last frame for Wan 2.2 I2V). Ignored
                         by other models.
        image_stitch_max_dim: Maximum side length applied to each reference image
                              before encoding (0 = no limit). Only used when
                              reference_images is set. Default: 1024.
        resize_mode: How the source image is fitted into the output size:
                     0 = Just resize (stretch to exact size),
                     1 = Crop and resize (default; preserves aspect ratio by
                         cropping excess, matches the WebUI default),
                     2 = Resize and fill (letterbox with background color).
        max_megapixels: Cap on total pixel count for auto-sized outputs
                        (e.g. 2.0 = 2MP). The source is scaled down to the
                        closest resolution under this cap, preserving aspect
                        ratio; sources already under the cap are kept as-is.
                        0 = no cap. Default: 2.0.
    """
    b64 = encode_image(image_path)

    payload = {
        "init_images": [b64],
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "denoising_strength": denoising_strength,
        "steps": steps,
        "cfg_scale": cfg_scale,
        "sampler_name": sampler_name,
        "seed": seed,
        # The API default is 0 ("Just resize"), which distorts the aspect
        # ratio; default to 1 ("Crop and resize") like the WebUI does.
        "resize_mode": resize_mode,
    }

    if scheduler:
        payload["scheduler"] = scheduler

    src_size = image_size(image_path)
    if not width and not height:
        # Auto size: closest resolution to the source under max_megapixels.
        if src_size:
            w, h = fit_within(src_size[0], src_size[1], max_megapixels * 1_000_000)
            payload["width"], payload["height"] = w, h
    else:
        # Explicit size(s): derive the missing side from the source aspect
        # ratio, snapped to a multiple of 16 (Flux.2 VAE requirement).
        if not width and height and src_size:
            width = max(16, round(height * src_size[0] / src_size[1] / 16) * 16)
        elif not height and width and src_size:
            height = max(16, round(width * src_size[1] / src_size[0] / 16) * 16)
        if width:
            payload["width"] = int(width)
        if height:
            payload["height"] = int(height)

    if reference_images:
        stitch_args, error = _build_image_stitch(reference_images, image_stitch_max_dim)
        if error:
            return error
        payload["alwayson_scripts"] = stitch_args

    async with forge_client(TIMEOUT_GENERATION) as client:
        response = await client.post("/sdapi/v1/img2img", json=payload)

    if response.status_code != 200:
        return format_error(response)

    data = response.json()
    images = data.get("images", [])
    used_seed = _extract_seeds(data.get("info"), seed, 1)[0]

    if not images:
        return "No images returned by Forge."

    out = _resolve_path(save_path)
    decode_and_save(images[0], str(out))
    return f"img2img complete. Saved to '{out}'. Seed: {used_seed}"


@mcp.tool()
async def inpaint(
    image_path: str,
    mask_path: str,
    prompt: str,
    negative_prompt: str = "",
    denoising_strength: float = 0.75,
    steps: int = 20,
    cfg_scale: float = 7.0,
    sampler_name: str = "Euler a",
    scheduler: str | None = None,
    mask_blur: int = 4,
    inpainting_fill: int = 1,
    seed: int = -1,
    save_path: str = "output_inpaint.png",
) -> str:
    """
    Inpaint (fill or redraw) a masked region of an existing image.

    Paint the area to be replaced pure white in the mask image; the rest
    should be pure black. Great for fixing anatomy, swapping costume pieces,
    adding/removing props, or retouching TTRPG character portraits.

    Args:
        image_path: Path to the source image.
        mask_path: Path to the mask image (white = repaint, black = keep).
        prompt: What to paint in the masked area.
        negative_prompt: Things to avoid.
        denoising_strength: Strength of inpainting (0.5-0.85 recommended).
        steps: Diffusion steps.
        cfg_scale: Prompt adherence strength.
        sampler_name: Sampler to use.
        scheduler: Noise schedule type (e.g. 'Flux2', 'Simple', 'Karras'). None =
                   automatic selection based on the sampler.
        mask_blur: Blur radius applied to mask edges for smoother blending.
        inpainting_fill: Fill mode for the masked area before diffusion.
                         0=fill, 1=original, 2=latent noise, 3=latent nothing.
        seed: RNG seed (-1 for random).
        save_path: Filename for the output PNG. Relative paths land in OUTPUT_DIR.
    """
    img_b64 = encode_image(image_path)
    mask_b64 = encode_image(mask_path)

    payload = {
        "init_images": [img_b64],
        "mask": mask_b64,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "denoising_strength": denoising_strength,
        "steps": steps,
        "cfg_scale": cfg_scale,
        "sampler_name": sampler_name,
        "scheduler": scheduler,
        "mask_blur": mask_blur,
        "inpainting_fill": inpainting_fill,
        "inpaint_full_res": True,
        "seed": seed,
    }

    async with forge_client(TIMEOUT_GENERATION) as client:
        response = await client.post("/sdapi/v1/img2img", json=payload)

    if response.status_code != 200:
        return format_error(response)

    data = response.json()
    images = data.get("images", [])

    if not images:
        return "No images returned by Forge."

    out = _resolve_path(save_path)
    decode_and_save(images[0], str(out))
    return f"Inpainting complete. Saved to '{out}'."


@mcp.tool()
async def upscale_image(
    image_path: str,
    upscaling_resize: float = 2.0,
    upscaler: str = "R-ESRGAN 4x+",
    save_path: str = "output_upscaled.png",
) -> str:
    """
    Upscale an image using a super-resolution model available in Forge.

    Ideal for taking a draft character portrait or map tile and making it
    print-ready without re-generating from scratch.

    Args:
        image_path: Path to the image to upscale.
        upscaling_resize: Multiplier for the output size (e.g. 2.0 = 2x, 4.0 = 4x).
        upscaler: Name of the upscaler model. Common choices:
                  'R-ESRGAN 4x+', 'R-ESRGAN 4x+ Anime6B',
                  'Lanczos', 'Nearest', 'LDSR', '4x-UltraSharp'.
        save_path: Filename for the output PNG. Relative paths land in OUTPUT_DIR.
    """
    b64 = encode_image(image_path)

    payload = {
        "image": b64,
        "upscaling_resize": upscaling_resize,
        "upscaler_1": upscaler,
    }

    async with forge_client(TIMEOUT_GENERATION) as client:
        response = await client.post("/sdapi/v1/extra-single-image", json=payload)

    if response.status_code != 200:
        return format_error(response)

    data = response.json()
    img_b64 = data.get("image")
    if not img_b64:
        return "Forge returned no image data."

    out = _resolve_path(save_path)
    decode_and_save(img_b64, str(out))
    return f"Upscaled {upscaling_resize}x using '{upscaler}'. Saved to '{out}'."


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

IMAGE_STITCH_SCRIPT = "ImageStitch Integrated"


def _extract_seeds(info, fallback_seed: int, count: int) -> list[int]:
    """Extract the seed(s) actually used from Forge's `info` response field.

    Forge Neo returns info as a JSON-encoded string (Processed.js()), not a
    dict; parse it so random-seed runs report reproducible seeds. Falls back
    to the requested seed when parsing fails or fields are missing.
    """
    if isinstance(info, str):
        try:
            info = json.loads(info)
        except ValueError:
            return [fallback_seed] * max(count, 1)

    if not isinstance(info, dict):
        return [fallback_seed] * max(count, 1)

    all_seeds = info.get("all_seeds") or []
    if all_seeds:
        try:
            return [int(s) for s in all_seeds]
        except (TypeError, ValueError):
            pass

    seed_value = info.get("seed", fallback_seed)
    try:
        return [int(seed_value)] * max(count, 1)
    except (TypeError, ValueError):
        return [fallback_seed] * max(count, 1)


def _build_image_stitch(
    reference_images: list[str], max_dim: int
) -> tuple[dict | None, str | None]:
    """Build the alwayson_scripts payload for the ImageStitch extension.

    Returns (payload_fragment, error_message); exactly one is set. The script
    args mirror its UI components in order [enable, references, max_side_length],
    with references as base64 strings that the extension decodes server-side.
    """
    refs = []
    for path in reference_images:
        p = Path(path)
        if not p.is_file():
            return None, f"Reference image not found: {path}"
        refs.append(encode_image(str(p)))

    fragment = {IMAGE_STITCH_SCRIPT: {"args": [True, refs, max_dim]}}
    return fragment, None


def _resolve_path(save_path: str) -> Path:
    """Return an absolute Path, placing relative paths inside OUTPUT_DIR."""
    p = Path(save_path)
    return p if p.is_absolute() else OUTPUT_DIR / p
