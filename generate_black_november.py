#!/usr/bin/env python3
# pip install pillow requests

import csv, io, os, argparse, requests
from PIL import Image, ImageOps, ImageDraw, ImageFont
from PIL import Image, ImageOps, ImageFilter, ImageStat
import numpy as np
import re
import math

GOLD = (227, 170, 0)  # auriu
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)

FOOTER_TEXT = ("*Prețul tăiat este cel mai mic preț de publicare al produsului în ultimele 30 de zile. "
               "Promoție valabilă de la data de 05 - 22 Noiembrie 2025, în limita stocului disponibil.")

def download_image(url, timeout=25):
    r = requests.get(url, timeout=timeout, headers={"User-Agent":"Mozilla/5.0"})
    r.raise_for_status()
    return Image.open(io.BytesIO(r.content)).convert("RGB")

def normalize_to_canvas(
    img: Image.Image,
    target_size=(1280, 853),
    mode="cover",                 # "cover" | "cover_gravity" | "cover_auto" | "contain"
    pad_color=(0, 0, 0),
    blur_background=False,
    blur_radius=22,
    focus=None,                   # (fx, fy) în [0..1] pentru "cover_gravity"
    focus_canvas=None,            # (cx, cy) în PIXELI CANVAS – are prioritate dacă e setat
    left_bias_frac=0.0            # lăsat 0 când folosești focus_canvas
) -> Image.Image:
    """
    Returnează imaginea EXACT la target_size, fără stretch.

    - cover:         umple + taie surplusul; centru implicit, cu opțional left_bias_frac.
    - cover_gravity: ca cover, dar centrul ghidat de focus=(fx,fy) ∈ [0..1].
    - cover_auto:    ca cover, dar găsește automat un focus pe X; apoi mic bias la centru.
    - contain:       încape integral, cu padding (solid sau blur).

    Dacă 'focus_canvas' este dat (în pixeli din CANVAS), crop-ul va fi centrat EXACT
    în acel punct (după resize), ignorând orice bias.
    """
    img = ImageOps.exif_transpose(img)
    tw, th = target_size
    iw, ih = img.size

    def _resize_cover():
        scale = max(tw / iw, th / ih)
        return int(round(iw * scale)), int(round(ih * scale))

    if mode in ("cover", "cover_gravity", "cover_auto"):
        nw, nh = _resize_cover()
        img_res = img.resize((nw, nh), Image.LANCZOS)

        # centru implicit
        cx = nw / 2.0
        cy = nh / 2.0

        if focus_canvas is not None:
            # vrem ca centrul ferestrei de crop (în imaginea redimensionată)
            # să coincidă cu acest punct exprimat în coordonate de canvas
            cx = float(focus_canvas[0])
            cy = float(focus_canvas[1])
        elif mode == "cover_gravity" and isinstance(focus, (tuple, list)) and len(focus) == 2:
            fx, fy = focus
            cx = float(np.clip(fx, 0.0, 1.0)) * nw
            cy = float(np.clip(fy, 0.0, 1.0)) * nh
        elif mode == "cover_auto":
            # focus simplu pe X: energie într-o bandă mediană pe verticală
            g = img_res.convert("L").filter(ImageFilter.GaussianBlur(1.2))
            arr = np.asarray(g, dtype=np.float32)
            y0, y1 = int(0.30 * nh), int(0.80 * nh)
            band = arr[y0:y1, :]
            grad = np.abs(np.diff(band, axis=1))
            grad = np.pad(grad, ((0, 0), (1, 0)), mode="edge")
            darkness = (255.0 - band)
            energy = grad.mean(axis=0) * 0.6 + darkness.mean(axis=0) * 0.4
            x_peak = int(np.argmax(energy))
            cx = 0.75 * x_peak + 0.25 * (nw / 2.0)

        # aplicăm biasul la stânga doar dacă NU folosim focus_canvas
        if focus_canvas is None and left_bias_frac:
            cx -= left_bias_frac * tw

        # limităm ca să nu ieșim din imagine
        half_w, half_h = tw / 2.0, th / 2.0
        cx = float(np.clip(cx, half_w, nw - half_w))
        cy = float(np.clip(cy, half_h, nh - half_h))

        left = int(round(cx - half_w))
        top  = int(round(cy - half_h))
        return img_res.crop((left, top, left + tw, top + th))

    elif mode == "contain":
        scale = min(tw / iw, th / ih)
        nw, nh = int(round(iw * scale)), int(round(ih * scale))
        img_res = img.resize((nw, nh), Image.LANCZOS)
        if blur_background:
            bg = img.resize((tw, th), Image.LANCZOS).filter(ImageFilter.GaussianBlur(blur_radius))
        else:
            bg = Image.new("RGB", (tw, th), pad_color)
        x = (tw - nw) // 2
        y = (th - nh) // 2
        bg.paste(img_res, (x, y))
        return bg

    else:
        raise ValueError("mode must be 'cover', 'cover_gravity', 'cover_auto', or 'contain'")

def visible_photo_center_canvas(tw, th, cover_frac, inward_ratio, gold_thick, black_thick):
    """
    Calculează centrul zonei „bune” pentru fotografie (stânga, ferită de panoul negru),
    exprimat în coordonate CANVAS (pixeli), ținând cont de grosimea ramei, de panou
    și de diagonala lui eșantionată la jumătatea înălțimii.
    """
    inner = gold_thick + black_thick

    x_right = tw - inner
    pW = int(tw * cover_frac)

    x_left  = x_right - pW
    y_top   = inner
    y_bot   = th - inner
    y_mid   = (y_top + y_bot) / 2.0

    # poziția diagonalei la y_mid
    x_diag_t = x_left
    x_diag_b = x_left + int(inward_ratio * pW)
    t = (y_mid - y_top) / max(1, (y_bot - y_top))
    x_diag_mid = x_diag_t + t * (x_diag_b - x_diag_t)

    # centrul zonei vizibile dintre rama stângă și diagonala panoului
    cx = (inner + x_diag_mid) / 2.0
    cy = (y_top + y_bot) / 2.0
    return (cx, cy)

def add_gold_border(img):
    """Gold exterior, black interior; returnează și grosimile pentru plasarea textului."""
    gold_thick = max(8, min(img.size)//60)      # ~1/60 din latura mică
    black_thick = gold_thick * 3

    # întâi negru (interior), apoi auriu (exterior)
    img = ImageOps.expand(img, border=black_thick, fill=BLACK)
    img = ImageOps.expand(img, border=gold_thick,  fill=GOLD)
    return img, gold_thick, black_thick

def add_footer_text(img, gold_thick, black_thick, text=FOOTER_TEXT):
    draw = ImageDraw.Draw(img)
    W, H = img.size
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 11.4)
    except:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

    # +2 pixeli „respirație” față de muchia neagră
    margin = gold_thick + 5
    x = W - tw - margin
    y = H - black_thick - gold_thick + (black_thick - th) // 2 + 2

    draw.text((x, y), text, font=font, fill=WHITE, stroke_width=1, stroke_fill=BLACK)
    return img

def add_right_panel(img, gold_thick, black_thick, cover_frac=0.25, inward_ratio=0.22):
    draw = ImageDraw.Draw(img)
    W, H = img.size

    inner = gold_thick + black_thick       # marginea interioară a ramei
    pW = int(W * cover_frac)

    x_right = W - inner                    # dreapta: în interiorul ramei negre
    x_left  = x_right - pW
    y_top   = inner
    y_bot   = H - inner

    x_diag_t = x_left
    x_diag_b = x_left + int(inward_ratio * pW)

    # panoul negru, perfect „lipit” de conturul foto
    draw.polygon([(x_diag_t, y_top), (x_right, y_top), (x_right, y_bot), (x_diag_b, y_bot)], fill=BLACK)
    return img

def add_photo_inner_gold_frame(
    img,
    gold_thick,
    black_thick,
    cover_frac=0.25,
    inward_ratio=0.22,
    thickness=None
):
    draw = ImageDraw.Draw(img)
    W, H = img.size

    if thickness is None:
        thickness = gold_thick

    inner = gold_thick + black_thick
    pW = int(W * cover_frac)

    x_right = W - inner
    x_left  = x_right - pW
    y_top   = inner
    y_bot   = H - inner

    x_diag_t = x_left
    x_diag_b = x_left + int(inward_ratio * pW)

    # mic overlap ca să nu rămână „șanțuri” în colțuri
    m = max(3, thickness // 2)

    # 1) sus
    draw.line([(inner - m, y_top), (x_diag_t + m, y_top)],
              fill=GOLD, width=thickness, joint="miter")
    # 2) diagonală
    draw.line([(x_diag_t - m, y_top - m), (x_diag_b + m, y_bot + m)],
              fill=GOLD, width=thickness, joint="miter")
    # 3) jos
    draw.line([(x_diag_b + m, y_bot), (inner - m, y_bot)],
              fill=GOLD, width=thickness, joint="miter")
    # 4) stânga
    draw.line([(inner, y_bot + m), (inner, y_top - m)],
              fill=GOLD, width=thickness, joint="miter")

    return img

def draw_panel_and_gold_smooth(
    base_img,
    gold_thick,
    black_thick,
    cover_frac=0.25,
    inward_ratio=0.22,
    gold_stroke=None,
    ss=4,
    edge_overshoot=None,
):
    # --------- setări ----------
    W, H = base_img.size
    if gold_stroke is None:
        gold_stroke = max(int(0.02 * min(W, H)), gold_thick * 2)
    if edge_overshoot is None:
        edge_overshoot = max(2, (gold_stroke or gold_thick) // 3)

    # --------- geometrie (hi-res) ----------
    hiW, hiH = W * ss, H * ss
    inner = int((gold_thick + black_thick) * ss)
    pW = int(W * cover_frac * ss)
    t = float(gold_stroke * ss)

    x_right = hiW - inner
    x_left  = x_right - pW
    y_top   = inner
    y_bot   = hiH - inner
    x_diag_t = x_left
    x_diag_b = x_left + int(pW * inward_ratio)

    # --------- utilitare stroke (hi-res) ----------
    def unit(vx, vy):
        L = (vx*vx + vy*vy) ** 0.5 or 1.0
        return (vx / L, vy / L)
    def normal_right(tx, ty): return (ty, -tx)
    def line_from_point_dir(px, py, dx, dy):
        nx, ny = -dy, dx
        return (nx, ny, nx*px + ny*py)
    def intersect(L1, L2):
        A1,B1,C1 = L1; A2,B2,C2 = L2
        det = A1*B2 - A2*B1
        if abs(det) < 1e-6: return None
        x = (C1*B2 - C2*B1)/det
        y = (A1*C2 - A2*C1)/det
        return (x, y)
    def stroke_polygon(polyline, width):
        n = len(polyline); half = width / 2.0
        out_pts, in_pts = [], []
        for i in range(n):
            p_prev = polyline[(i-1) % n]
            p_curr = polyline[i]
            p_next = polyline[(i+1) % n]
            t0x, t0y = unit(p_curr[0]-p_prev[0], p_curr[1]-p_prev[1])
            t1x, t1y = unit(p_next[0]-p_curr[0], p_next[1]-p_curr[1])
            n0x, n0y = normal_right(t0x, t0y)
            n1x, n1y = normal_right(t1x, t1y)
            out0 = (p_curr[0] + n0x*half, p_curr[1] + n0y*half)
            out1 = (p_curr[0] + n1x*half, p_curr[1] + n1y*half)
            in0  = (p_curr[0] - n0x*half, p_curr[1] - n0y*half)
            in1  = (p_curr[0] - n1x*half, p_curr[1] - n1y*half)
            L_out0 = line_from_point_dir(out0[0], out0[1], t0x, t0y)
            L_out1 = line_from_point_dir(out1[0], out1[1], t1x, t1y)
            L_in0  = line_from_point_dir(in0[0],  in0[1],  t0x, t0y)
            L_in1  = line_from_point_dir(in1[0],  in1[1],  t1x, t1y)
            Pout = intersect(L_out0, L_out1) or out1
            Pin  = intersect(L_in0,  L_in1)  or in1
            out_pts.append(Pout); in_pts.append(Pin)
        in_pts.reverse()
        poly = out_pts + in_pts
        return [(int(round(x)), int(round(y))) for (x, y) in poly]

    # --------- LAYER panou NEGRU (hi-res) cu bleed sub aur ----------
    layer_panel = Image.new("RGBA", (hiW, hiH), (0, 0, 0, 0))
    dp = ImageDraw.Draw(layer_panel)
    bleed = 3                 # 2–4 px la rezoluția finală
    b = bleed * ss            # convertit la hi-res

    dp.polygon(
        [(x_diag_t - b, y_top  - b),
         (x_right + b,  y_top  - b),
         (x_right + b,  y_bot  + b),
         (x_diag_b - b, y_bot  + b)],
        fill=(0, 0, 0, 255)
    )

    # --------- LAYER contur AURIU (hi-res) ----------
    layer_gold = Image.new("RGBA", (hiW, hiH), (0, 0, 0, 0))
    dg = ImageDraw.Draw(layer_gold)
    path = [(inner, y_top), (x_diag_t, y_top), (x_diag_b, y_bot), (inner, y_bot)]
    gold_poly = stroke_polygon(path, t)
    GOLD_RGBA = (227, 170, 0, 255)
    dg.polygon(gold_poly, fill=GOLD_RGBA)

    # bandă stângă cu overshoot (evită “șanțul” la resize)
    half = int(round(t / 2.0))
    x0 = inner - half
    x1 = inner + half
    dg.rectangle([x0, y_top - edge_overshoot*ss, x1, y_bot + edge_overshoot*ss], fill=GOLD_RGBA)
    cap = max(2*ss, int(t // 2))
    dg.rectangle([inner - cap, y_top - cap, inner + cap, y_top + cap], fill=GOLD_RGBA)

    # --------- downsample ----------
    panel_small = layer_panel.resize((W, H), Image.LANCZOS)
    gold_small  = layer_gold.resize((W, H), Image.LANCZOS)

    # --------- compunere: PANOU dedesubt, AUR deasupra ----------
    out = base_img.convert("RGBA")
    out = Image.alpha_composite(out, panel_small)   # panoul negru sub aur
    out = Image.alpha_composite(out, gold_small)    # aurul deasupra
    return out.convert("RGB")

def add_black_november_text(
    img,
    gold_thick,
    black_thick,
    cover_frac=0.25,
    inward_ratio=0.22,
    top_offset_frac=0.07,      # puțin mai sus ca în mock-up
    box_side_pad_frac=0.08,    # padding stânga/dreapta în panou
    width_margin=0.92,         # cât din lățimea cutiei putem ocupa (92%)
    line_gap_frac=0.018,       # spațiu între rânduri relativ la H
    font_path=None,            # lasă None; se rezolvă automat Montserrat
    faux_bold_px=1,            # 0..2 dacă vrei puțină “greutate” în plus
):
    import os
    from PIL import ImageDraw, ImageFont

    W, H = img.size
    inner = gold_thick + black_thick
    pW = int(W * cover_frac)

    # --- zona panoului (în rez. finală) ---
    x_right = W - inner
    x_left  = x_right - pW
    y_top   = inner
    y_bot   = H - inner

    # cutia de compoziție în panou: evităm diagonala din stânga
    pad_x   = int(box_side_pad_frac * pW)
    left_x  = x_left + int(inward_ratio * pW * 0.40) + pad_x
    right_x = x_right - pad_x
    box_w   = max(1, right_x - left_x)

    # poziționare verticală a blocului
    top_y   = y_top + int((y_bot - y_top) * top_offset_frac)

    # ----------- font resolving (automat Montserrat) ----------
    def resolve_font():
        cands = []
        if font_path:
            cands.append(font_path)

        # local lângă script
        cands += [
            "Montserrat-ExtraBold.ttf",
            "Montserrat-Black.ttf",
            "Montserrat-VariableFont_wght.ttf",
        ]

        # Windows – Fonts per-user (instalare modernă)
        localfonts = os.path.join(os.environ.get("LOCALAPPDATA",""), "Microsoft", "Windows", "Fonts")
        cands += [
            os.path.join(localfonts, "Montserrat-ExtraBold.ttf"),
            os.path.join(localfonts, "Montserrat-Black.ttf"),
            os.path.join(localfonts, "Montserrat-VariableFont_wght.ttf"),
        ]

        # Windows – Fonts clasic
        cands += [
            r"C:\Windows\Fonts\Montserrat-ExtraBold.ttf",
            r"C:\Windows\Fonts\Montserrat ExtraBold.ttf",
            r"C:\Windows\Fonts\Montserrat-Black.ttf",
        ]

        # Linux / macOS
        cands += [
            "/usr/share/fonts/truetype/montserrat/Montserrat-ExtraBold.ttf",
            "/usr/share/fonts/truetype/montserrat/Montserrat-Black.ttf",
            "/Library/Fonts/Montserrat-ExtraBold.ttf",
        ]

        for p in cands:
            if p and os.path.exists(p):
                return p
        return None

    font_file = resolve_font()

    def load(size_px):
        if font_file:
            return ImageFont.truetype(font_file, size_px)
        # ultim fallback – un bold generic
        try:
            return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size_px)
        except:
            return ImageFont.load_default()

    # ---------- funcție de măsurare ----------
    def text_size(draw, text, font):
        l,t,r,b = draw.textbbox((0,0), text, font=font)
        return (r-l, b-t)

    # ---------- auto-size: căutăm mărimea maximă care încape pe lățime ----------
    def fit_font(draw, text, max_width, max_px= int(H*0.35)):
        lo, hi = 8, max_px
        best = load(lo)
        while lo <= hi:
            mid = (lo + hi) // 2
            f = load(mid)
            w, h = text_size(draw, text, f)
            if w <= max_width:
                best = f
                lo = mid + 1
            else:
                hi = mid - 1
        return best

    draw = ImageDraw.Draw(img)
    max_line_w = int(box_w * width_margin)

    # mărim separat fiecare linie să ocupe cât mai mult din lățime
    f_black = fit_font(draw, "BLACK", max_line_w)
    f_nov   = fit_font(draw, "NOVEMBER", max_line_w)

    # calcul poziții (centrare pe orizontală)
    w1,h1 = text_size(draw, "BLACK",    f_black)
    w2,h2 = text_size(draw, "NOVEMBER", f_nov)

    x1 = left_x + (box_w - w1)//2
    x2 = left_x + (box_w - w2)//2

    y1 = top_y
    y2 = y1 + h1 + int(line_gap_frac * H)

    # mic utilitar pentru “bold” suplimentar prin suprapozare
    def draw_bold(x, y, text, font, color, k=faux_bold_px):
        if not k:
            draw.text((x, y), text, font=font, fill=color)
            return
        for dx in (-k, 0, k):
            for dy in (-k, 0, k):
                draw.text((x+dx, y+dy), text, font=font, fill=color)

    draw_bold(x1, y1, "BLACK",    f_black, (255,255,255))
    draw_bold(x2, y2, "NOVEMBER", f_nov,   (227,170,0))

    return img

def add_discount_ribbon(
    img,
    gold_thick,
    black_thick,
    cover_frac=0.25,
    inward_ratio=0.22,
    ribbon_height_frac=0.11,   # înălțimea benzii vs H imaginii
    ribbon_y_frac=0.66,        # unde așezăm banda pe panou (0..1 din panou)
    skew_px=14,                # cât “înclinăm” capetele benzii
    tail_size_frac=0.04,       # mărimea “pliului” de sub bandă
    text="-1,000 €",
    font_path=None,            # dacă ai un TTF (ex: Montserrat-ExtraBold.ttf)
    faux_bold_px=1            # 0..2 pt. îngroșare suplimentară
):
    from PIL import ImageDraw, ImageFont
    import os

    W, H = img.size
    inner = gold_thick + black_thick
    pW = int(W * cover_frac)

    # zona panoului
    x_right = W - inner
    x_left  = x_right - pW
    y_top   = inner
    y_bot   = H - inner
    pan_h   = y_bot - y_top

    # cutie de compoziție în panou (evită diagonala)
    pad_x   = int(0.06 * pW)
    left_x  = x_left + int(inward_ratio * pW * 0.40) + pad_x
    right_x = x_right - pad_x

    # geometrie bandă
    rh  = int(ribbon_height_frac * H)
    cy  = y_top + int(pan_h * ribbon_y_frac)
    y0, y1 = cy - rh // 2, cy + rh // 2
    s   = int(max(6, skew_px))

    # poligonul principal (galben)
    ribbon_poly = [
        (left_x + s, y0), (right_x + s, y0),
        (right_x - s, y1), (left_x - s, y1)
    ]

    draw = ImageDraw.Draw(img)

    GOLD = (227, 170, 0)
    GOLD_DARK = (195, 145, 0)  # pliul/umbră
    draw.polygon(ribbon_poly, fill=GOLD)

    # “pliu” (triunghi umbră) la stânga-jos, ca în mock-up
    tail_w = int(tail_size_frac * W)
    tail_h = int(rh * 0.85)
    tail = [
        (left_x - s, y1),
        (left_x - s + tail_w, y1),
        (left_x - s + int(tail_w*0.55), y1 + tail_h)
    ]
    draw.polygon(tail, fill=GOLD_DARK)

    # --- bounding box pentru panglică + coadă ---
    xs = [p[0] for p in ribbon_poly] + [p[0] for p in tail]
    min_x, max_x = min(xs), max(xs)
    box_w = max_x - min_x
    cx = (min_x + max_x) / 2.0

    # funcții font
    def resolve_font():
        cands = []
        if font_path: cands.append(font_path)
        localfonts = os.path.join(os.environ.get("LOCALAPPDATA",""), "Microsoft", "Windows", "Fonts")
        cands += [
            "Montserrat-ExtraBold.ttf",
            "Montserrat-Black.ttf",
            "Montserrat-VariableFont_wght.ttf",
            os.path.join(localfonts, "Montserrat-ExtraBold.ttf"),
            os.path.join(localfonts, "Montserrat-Black.ttf"),
            os.path.join(localfonts, "Montserrat-VariableFont_wght.ttf"),
            r"C:\Windows\Fonts\Montserrat-ExtraBold.ttf",
        ]
        for p in cands:
            if p and os.path.exists(p): return p
        return None

    font_file = resolve_font()

    def load(size):
        from PIL import ImageFont
        if font_file:
            return ImageFont.truetype(font_file, size)
        try:
            return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
        except:
            return ImageFont.load_default()

    # autosizing pe lățimea benzii + coadă
    def text_bbox(d, t, f):
        L,T,R,B = d.textbbox((0,0), t, font=f)
        return (R-L, B-T)

    d = draw
    target_w = int(box_w * 0.85)
    lo, hi = 8, int(rh*0.9)
    best = load(lo)
    while lo <= hi:
        mid = (lo+hi)//2
        f = load(mid)
        w,_ = text_bbox(d, text, f)
        if w <= target_w:
            best = f; lo = mid + 1
        else:
            hi = mid - 1

    # poziționare text centrat
    wtxt, htxt = text_bbox(d, text, best)
    tx = int(round(cx - wtxt/2))
    ty = y0 + (rh - htxt)//2

    # faux bold (opțional)
    def draw_bold(x,y,t,f,color,k=faux_bold_px):
        if not k:
            d.text((x,y), t, font=f, fill=color); return
        for dx in (-k,0,k):
            for dy in (-k,0,k):
                d.text((x+dx, y+dy), t, font=f, fill=color)

    draw_bold(tx, ty, text, best, (0,0,0))  # text negru ca în mock-up

    return img

def add_prices_on_panel(
    img,
    gold_thick,
    black_thick,
    old_price_text="11,990 €",
    new_price_text="12,990 €",
    cover_frac=0.25,
    inward_ratio=0.22,
    top_anchor_frac=0.38,     # unde începe blocul de prețuri în panou (0..1 din panou)
    width_margin=0.86,        # cât din lățimea panoului poate ocupa textul
    line_gap_frac=0.035,      # spațiu între prețuri relativ la H
    strike_angle_deg=0,       # înclinarea liniei de tăiere
    strike_thick_frac=0.007,  # grosimea liniei de tăiere relativ la H
    old_font_max_frac=0.085,  # mărimea maximă a vechiului preț vs H
    new_font_max_frac=0.11,   # mărimea maximă a noului preț vs H
    font_path=None,           # dă calea la Montserrat-ExtraBold.ttf dacă o ai; altfel ia automat
    old_color=(255,255,255),
    new_color=(227,170,0),
    faux_bold_px=1           # 0..2 dacă vrei puțin „bold” suplimentar
):
    import os, math
    from PIL import ImageDraw, ImageFont

    W, H = img.size
    inner = gold_thick + black_thick
    pW = int(W * cover_frac)

    # zona panoului
    x_right = W - inner
    x_left  = x_right - pW
    y_top   = inner
    y_bot   = H - inner
    pan_h   = y_bot - y_top

    # cutie folosită pentru aliniere orizontală (ferită de diagonală)
    pad_x = int(0.07 * pW)
    left_x  = x_left + int(inward_ratio * pW * 0.40) + pad_x
    right_x = x_right - pad_x
    box_w = max(1, right_x - left_x)

    # y de ancorare (sub „BLACK / NOVEMBER”)
    y_anchor = y_top + int(pan_h * top_anchor_frac)

    # --- rezolvare font (Montserrat dacă e disponibil) ---
    def resolve_font():
        cands = []
        if font_path: cands.append(font_path)
        localfonts = os.path.join(os.environ.get("LOCALAPPDATA",""), "Microsoft", "Windows", "Fonts")
        cands += [
            "Montserrat-ExtraBold.ttf",
            "Montserrat-Black.ttf",
            "Montserrat-VariableFont_wght.ttf",
            os.path.join(localfonts, "Montserrat-ExtraBold.ttf"),
            os.path.join(localfonts, "Montserrat-Black.ttf"),
            os.path.join(localfonts, "Montserrat-VariableFont_wght.ttf"),
            r"C:\Windows\Fonts\Montserrat-ExtraBold.ttf",
            r"C:\Windows\Fonts\Montserrat-Black.ttf",
        ]
        for p in cands:
            if p and os.path.exists(p):
                return p
        return None

    font_file = resolve_font()

    def load(size_px):
        if font_file:
            return ImageFont.truetype(font_file, size_px)
        try:
            return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size_px)
        except:
            return ImageFont.load_default()

    draw = ImageDraw.Draw(img)

    def bbox_size(text, font):
        L,T,R,B = draw.textbbox((0,0), text, font=font)
        return R-L, B-T

    # autosizing per lățime
    def fit_font(text, max_frac):
        lo, hi = 8, int(H * max_frac)
        best = load(lo)
        target_w = int(box_w * width_margin)
        while lo <= hi:
            mid = (lo+hi)//2
            f = load(mid)
            w,_ = bbox_size(text, f)
            if w <= target_w:
                best = f; lo = mid + 1
            else:
                hi = mid - 1
        return best

    f_old = fit_font(old_price_text, old_font_max_frac)
    f_new = fit_font(new_price_text, new_font_max_frac)

    # poziții
    w_old, h_old = bbox_size(old_price_text, f_old)
    w_new, h_new = bbox_size(new_price_text, f_new)

    x_old = left_x + (box_w - w_old)//2
    y_old = y_anchor
    x_new = left_x + (box_w - w_new)//2
    y_new = y_old + h_old + int(line_gap_frac * H)

    # helper faux-bold
    def draw_bold(x, y, text, font, color, k=faux_bold_px):
        if not k:
            draw.text((x,y), text, font=font, fill=color); return
        for dx in (-k,0,k):
            for dy in (-k,0,k):
                draw.text((x+dx,y+dy), text, font=font, fill=color)

    # desen prețuri
    draw_bold(x_old, y_old, old_price_text, f_old, old_color)
    draw_bold(x_new, y_new, new_price_text, f_new, new_color)

    # linia de tăiere aurie peste vechiul preț
    cx = x_old + w_old/2
    y_mid = y_old + h_old*0.65
    theta = math.radians(strike_angle_deg)
    half_len = (w_old*0.58)
    x0 = cx - half_len
    x1 = cx + half_len
    y0 = y_mid - math.tan(theta) * (w_old/2)
    y1 = y_mid + math.tan(theta) * (w_old/2)

    strike_w = max(2, int(strike_thick_frac * H))
    draw.line([(x0, y0), (x1, y1)], fill=(227,170,0), width=strike_w)

    return img

def parse_price(s):
    """Întoarce float din string ('12,990 €' -> 12990.0). Dacă e gol -> None."""
    if s is None: return None
    s = str(s).strip()
    if not s: return None
    # scoate tot ce nu e cifră, virgulă sau punct
    s = re.sub(r"[^0-9,.\-]", "", s)
    # dacă are și . și , presupunem că separatorul de mii e primul văzut
    if "," in s and "." in s:
        # ținem ultimul ca separator zecimal dacă arată a “,99” / “.99”; dar la noi sunt prețuri întregi
        # simplificăm: eliminăm separatorii de mii, păstrăm doar cifre
        s = s.replace(",", "").replace(".", "")
    else:
        # un singur separator -> eliminăm oricum, tratăm ca întreg
        s = s.replace(",", "").replace(".", "")
    try:
        return float(s)
    except:
        return None

def fmt_eur(n):
    """Formatează 12990 -> '12,990 €' (spațiu neîntrerupt înainte de €)."""
    if n is None or math.isnan(n): return ""
    s = f"{int(round(n)):,}".replace(",", ",")
    return f"{s} €"

def process(ad_id, image_url, price_now, price_old, out_dir="out"):
    # setări banner
    TARGET = (1280, 853)
    tw, th = TARGET
    cover = 0.25
    skew  = 0.22

    # grosimile ramei (la fel ca în add_gold_border)
    gold_thick_init  = max(8, min(TARGET) // 60)
    black_thick_init = gold_thick_init * 3

    # centrul zonei vizibile (stânga, ferită de panou)
    focus_canvas = visible_photo_center_canvas(
        tw, th, cover, skew, gold_thick_init, black_thick_init
    )

    # 1) descarcă + centrează imaginea exact pe focus_canvas (fără stretch)
    img = download_image(image_url)
    img = normalize_to_canvas(
        img,
        target_size=TARGET,
        mode="cover",
        focus_canvas=focus_canvas,  # centru impus în coordonate de CANVAS
        left_bias_frac=0.0
    )

    # 2) adaugă rama + panoul + texte
    img_bordered, gold_thick, black_thick = add_gold_border(img)

    img_bordered = draw_panel_and_gold_smooth(
        img_bordered, gold_thick, black_thick,
        cover_frac=cover, inward_ratio=skew,
        gold_stroke=gold_thick, ss=4
    )

    img_bordered = add_black_november_text(
        img_bordered, gold_thick, black_thick,
        cover_frac=cover, inward_ratio=skew
    )

    # prețuri
    old_txt = fmt_eur(price_old) if price_old is not None else ""
    new_txt = fmt_eur(price_now) if price_now is not None else ""

    if old_txt or new_txt:
        img_bordered = add_prices_on_panel(
            img_bordered, gold_thick, black_thick,
            old_price_text=old_txt,
            new_price_text=new_txt,
            cover_frac=cover, inward_ratio=skew,
            top_anchor_frac=0.40,
            faux_bold_px=1
        )

    # panglică discount
    if (price_old is not None) and (price_now is not None):
        discount = max(0, price_old - price_now)
        if discount > 0:
            disc_txt = f"-{fmt_eur(discount)}"
            img_bordered = add_discount_ribbon(
                img_bordered, gold_thick, black_thick,
                cover_frac=cover, inward_ratio=skew,
                ribbon_height_frac=0.115,
                ribbon_y_frac=0.70,
                text=disc_txt,
                faux_bold_px=1
            )

    # footer mic jos
    img_bordered = add_footer_text(img_bordered, gold_thick, black_thick)

    # 3) salvează
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{ad_id}.jpg")
    img_bordered.save(out_path, quality=92, subsampling=2)
    return out_path

def read_csv(path):
    with open(path, newline='', encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            ad_id = row["ad_id"].strip()
            url   = row["image_url"].strip() if "image_url" in row else row["link_de_poză"].strip()
            # citim price_now, price_old din coloanele standard
            price_now = parse_price(row.get("price_now"))
            price_old = parse_price(row.get("price_old"))
            yield ad_id, url, price_now, price_old

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="CSV cu coloane: ad_id,image_url,price_now,price_old")
    ap.add_argument("--out", default="out", help="folder output (default: out)")
    args = ap.parse_args()

    for ad_id, url, price_now, price_old in read_csv(args.csv):
        try:
            out = process(ad_id, url, price_now, price_old, args.out)
            print(f"{ad_id}: OK -> {out}")
        except Exception as e:
            print(f"{ad_id}: ERROR {e}")

if __name__ == "__main__":
    main()
