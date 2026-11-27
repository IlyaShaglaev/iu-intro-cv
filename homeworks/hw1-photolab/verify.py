import os, cv2
from pathlib import Path

print("=== структура ===")
need = ["photolab.py", "REPORT.md", "requirements.txt", "data", "out",
        "tests/test_photolab.py", ".github/workflows"]
for n in need:
    print(f"{'OK ' if os.path.exists(n) else 'НЕТ'}  {n}")

print("\n=== data ===")
for p in sorted(Path("data").glob("*.jpg")):
    im = cv2.imread(str(p))
    if im is None: print("НЕТ:", p); continue
    h, w = im.shape[:2]
    mb = p.stat().st_size / 1e6
    ok = max(h, w) <= 2000 and mb <= 1.5
    print(f"{'OK ' if ok else 'FAIL'}  {p.name:14s}  {w}x{h}  {mb:.2f} MB")

print("\n=== out ===")
need_out = ["dark_g05.jpg","dark_g05_hist.png","dark_g20.jpg","dark_g20_hist.png",
            "bright_gw.jpg","bright_gw_hist.png","bright_wp.jpg","bright_wp_hist.png",
            "dark_clahe.jpg","dark_cmp.jpg","dark_clahe_hist.png",
            "object_on_bg.jpg","object_mask.png","poster_rot30.jpg",
            "text_x025.jpg","poster_front.jpg","sheet.jpg",
            "iu_x025.jpg","ball_lamp_on_bg.jpg","ball_lamp_mask.png","front_course.jpg"]
for n in need_out:
    print(f"{'OK ' if os.path.exists('out/'+n) else 'НЕТ'}  out/{n}")

print("\n=== requirements ===")
print(open("requirements.txt", encoding="utf-8").read())