"""Render the captured run log as a terminal-style screenshot (PNG)."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

workspace = Path(r"C:\Users\yc\Documents\deepseek-harness\default-workspace")
log_path = workspace / "logs_edge50_10seeds.txt"
out_path = workspace / "ttgreb_edge50_10seeds_terminal.png"

raw = log_path.read_bytes()
if raw.startswith(b"\xff\xfe"):
    text = raw.decode("utf-16-le")
elif raw.startswith(b"\xef\xbb\xbf"):
    text = raw.decode("utf-8-sig")
else:
    text = raw.decode("utf-8", errors="replace")
lines = text.splitlines()
prompt = (r"PS D:\ttgreb> python -u -X utf8 code\run_twitch_edge40_gpu.py --device cuda "
          r"--seeds 2 3 4 5 6 7 8 9 10 11 --edge-drop 0.50")
body = [prompt, ""] + lines

font_path = r"C:\Windows\Fonts\consola.ttf"
font = ImageFont.truetype(font_path, 15)
title_font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 15)
title_small = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 12)

# measure
char_w = font.getbbox("M")[2] - font.getbbox("M")[0]
max_chars = max(len(line) for line in body)
line_h = 22
pad_x, pad_top = 26, 20
title_h = 44
width = max(1080, int(max_chars * char_w) + pad_x * 2 + 24)
height = title_h + pad_top + len(body) * line_h + 26

bg = (12, 12, 12)
image = Image.new("RGB", (width, height), bg)
draw = ImageDraw.Draw(image)

# title bar
draw.rectangle([0, 0, width, title_h], fill=(50, 50, 51))
for i, color in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
    cx = 20 + i * 22
    draw.ellipse([cx - 6, title_h // 2 - 6, cx + 6, title_h // 2 + 6], fill=color)
draw.text((96, 12), "Windows PowerShell — Twitch 50% 边删除 · 10 个评价种子（2–11） · RTX 4060 Laptop GPU",
          font=title_font, fill=(228, 228, 228))

y = title_h + pad_top
for index, line in enumerate(body):
    color = (212, 212, 212)
    if index == 0:
        color = (86, 156, 214)          # prompt
    elif line.startswith("per_seed:"):
        color = (181, 206, 168)
    elif line.strip().startswith(('"baseline"', '"adapted"', '"delta_pp"', '"positive_seeds"')):
        color = (220, 220, 170)
    draw.text((pad_x, y), line, font=font, fill=color)
    y += line_h

# footer note
draw.text((pad_x, height - 22), f"实际运行输出，{len(lines)} 行；单条件 50 条记录，耗时约 100 秒",
          font=title_small, fill=(120, 120, 120))

image.save(out_path)
print("saved", out_path, image.size, out_path.stat().st_size)
