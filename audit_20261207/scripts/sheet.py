from PIL import Image, ImageDraw
Image.MAX_IMAGE_PIXELS = None
def sheet(entries, out, cols=4, cw=400, ch=330):
    """entries: [(path, caption)]"""
    rows = (len(entries) + cols - 1) // cols
    S = Image.new("RGB", (cols * cw, rows * ch), (60, 60, 60)); d = ImageDraw.Draw(S)
    for i, (p, cap) in enumerate(entries):
        x, y = (i % cols) * cw, (i // cols) * ch
        im = Image.open(p).convert("RGB"); im.thumbnail((cw - 8, ch - 36))
        S.paste(im, (x + 4, y + 32)); d.text((x + 4, y + 3), cap, fill="yellow")
    S.save(out, quality=85)
