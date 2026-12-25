import json
import math

BASE_RELATION = "Base layer: fills the whole canvas, behind every other layer."
LAYER_RELATION = "Sits above the layers listed before it."
BASE_COORDS = "cx: 0.500, cy: 0.500, w: 1.000, h: 1.000"


def _load(value):
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        value = json.loads(value)
    if isinstance(value, dict) and set(value.keys()) == {"__value__"}:
        value = value["__value__"]
    return value


def _find(d, *keys):
    queue = [d]
    while queue:
        cur = queue.pop(0)
        if not isinstance(cur, dict):
            continue
        for k in keys:
            v = cur.get(k)
            if v not in (None, "") and not isinstance(v, dict):
                return v
        queue.extend(v for v in cur.values() if isinstance(v, dict))
    return None


def _unwrap(v):
    if isinstance(v, dict) and "__value__" in v:
        return v["__value__"]
    return v


def _normalize_box(b, W, H):
    b = _load(b) if isinstance(b, str) else b
    md = b.get("metadata") if isinstance(b.get("metadata"), dict) else b

    bbox = b.get("bbox") or b.get("box_2d")
    if bbox is not None:
        y1, x1, y2, x2 = (float(v) for v in bbox)
    elif "x" in b:
        x, y = float(b["x"]), float(b["y"])
        w, h = float(b["width"]), float(b["height"])
        x1, x2 = round(x / W * 1000), round((x + w) / W * 1000)
        y1, y2 = round(y / H * 1000), round((y + h) / H * 1000)
    else:
        raise ValueError(f"Element contains neither 'bbox' nor x/y/width/height: {b!r}")

    def clamp(v):
        return max(0.0, min(1000.0, v))
    y1, x1, y2, x2 = clamp(y1), clamp(x1), clamp(y2), clamp(x2)

    if y2 < y1:
        y1, y2 = y2, y1
    if x2 < x1:
        x1, x2 = x2, x1

    palette = _unwrap(md.get("color_palette", md.get("palette", []))) or []
    return (y1, x1, y2, x2), str(md.get("text", "") or ""), str(md.get("desc", "") or ""), list(palette)


def _dump(obj):
    return json.dumps(obj, ensure_ascii=False)


class DA_MingLayoutCaption:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "width": ("INT", {"forceInput": True}),
                "height": ("INT", {"forceInput": True}),
                "elements": ("*",),
                "ideogram_prompt": ("*",),
            }
        }


    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("caption",)
    FUNCTION = "build"
    CATEGORY = "ming"
    DESCRIPTION = (
        "Converts Ideogram JSON prompts and bounding box elements into a structured Figma-style layout caption for Ming 0.2. "
        "It calculates normalized center coordinates and layer hierarchies from canvas dimensions, replacing complex loop subgraphs with a single clean node."
    )


    def build(self, width, height, elements, ideogram_prompt):
        d = _load(ideogram_prompt) or {}
        bx = _load(elements) or []
        W, H = int(width), int(height)

        g = math.gcd(W, H) or 1
        medium = _find(d, "medium") or ""
        style = _find(d, "art_style", "photo") or ""
        aesthetics = _find(d, "aesthetics") or ""
        canvas = {
            "aspect_ratio": f"{W // g}:{H // g}, {W} × {H} px",
            "ambient_lighting": _find(d, "lighting") or "",
            "image_style": f"{medium}; {style}; aesthetics: {aesthetics}",
        }

        base_palette = _unwrap(d.get("color_palette")) or _unwrap(_find(d, "color_palette")) or []
        hld = _find(d, "high_level_description") or ""
        bg = _find(d, "background") or ""
        layers = [{
            "description": f"{hld} {bg}",
            "coordinates": BASE_COORDS,
            "hierarchy_and_relation": BASE_RELATION,
            "color_specs": list(base_palette),
        }]

        for b in bx:
            (y1, x1, y2, x2), text, desc, palette = _normalize_box(b, W, H)
            if x2 - x1 <= 0 or y2 - y1 <= 0:
                continue
            prefix = f'Text layer reading "{text}". ' if text else ""
            layers.append({
                "description": prefix + desc,
                "coordinates": (f"cx: {(x1 + x2) / 2000:.3f}, cy: {(y1 + y2) / 2000:.3f}, "
                                f"w: {(x2 - x1) / 1000:.3f}, h: {(y2 - y1) / 1000:.3f}"),
                "hierarchy_and_relation": LAYER_RELATION,
                "color_specs": palette,
            })

        body = ",\n".join("  " + _dump(layer) for layer in layers)
        caption = f'{{"canvas_settings": {_dump(canvas)}, "layers": [\n{body}\n]}}'
        return (caption,)
