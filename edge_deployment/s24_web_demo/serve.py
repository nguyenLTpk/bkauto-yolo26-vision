"""Server cho demo YOLO26m chạy trực tiếp trên điện thoại (S24 Ultra) bằng trình duyệt.

Mô hình ONNX được tải về điện thoại và suy luận NGAY TRÊN MÁY bằng onnxruntime-web
(WebGPU -> GPU Adreno 750; nếu không có WebGPU thì WASM -> CPU). Máy tính chỉ đóng
vai trò "kho file": phát trang web, file mô hình và ảnh tập Test.

Chỉ phát đúng những gì demo cần (không lộ venv, mã nguồn, dữ liệu Train):
    /                       -> index.html, vendor/ (onnxruntime-web)
    /model.onnx             -> mô hình ONNX (mặc định models/yolo26m.onnx)
    /test/images/<tên>      -> ảnh tập Test
    /test/labels/<tên>.txt  -> nhãn YOLO của ảnh Test (vẽ Ground Truth)
    /api/manifest.json      -> tên lớp + danh sách ảnh Test

Cách dùng (khuyến nghị: cáp USB + adb, để điện thoại mở http://localhost -> được coi
là "secure context" nên Chrome mới bật WebGPU và đa luồng WASM):
    venv\\Scripts\\python edge_deployment\\s24_web_demo\\serve.py --adb
    # rồi mở Chrome trên điện thoại: http://localhost:8000

Không có cáp: chạy với --lan rồi mở http://<IP-máy-tính>:8000 trên điện thoại
(cùng Wi-Fi). Khi đó cần bật cờ chrome://flags/#unsafely-treat-insecure-origin-as-secure
cho địa chỉ trên, nếu không Chrome chỉ chạy được WASM một luồng (rất chậm).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import socket
import subprocess
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

DEMO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DEMO_DIR.parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "yolo26m.onnx"
DATASET_YAML = PROJECT_ROOT / "training" / "configs" / "dataset.yaml"
TEST_DIR = PROJECT_ROOT / "data" / "processed" / "Test"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VENDOR_FILES = ("ort.webgpu.min.mjs", "ort-wasm-simd-threaded.asyncify.mjs",
                "ort-wasm-simd-threaded.asyncify.wasm")
ORT_VERSION = "1.31.1"


def read_class_names(yaml_path: Path) -> dict[int, str]:
    """Đọc khối ``names:`` dạng ``  0: Crosswalk sign`` mà không cần PyYAML."""
    names: dict[int, str] = {}
    in_names = False
    for line in yaml_path.read_text(encoding="utf-8").splitlines():
        if re.match(r"^names\s*:", line):
            in_names = True
            continue
        if in_names:
            m = re.match(r"^\s+(\d+)\s*:\s*(.+?)\s*$", line)
            if m:
                names[int(m.group(1))] = m.group(2).strip("'\"")
            elif line.strip() and not line.startswith((" ", "\t")):
                break
    return names


def ensure_vendor() -> None:
    """Tải onnxruntime-web từ jsDelivr nếu thư mục vendor/ còn thiếu file."""
    vendor = DEMO_DIR / "vendor"
    vendor.mkdir(exist_ok=True)
    missing = [f for f in VENDOR_FILES if not (vendor / f).exists()]
    if not missing:
        return
    from urllib.request import urlopen
    for name in missing:
        url = f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_VERSION}/dist/{name}"
        print(f"[vendor] tải {url}")
        with urlopen(url, timeout=120) as r, open(vendor / name, "wb") as f:
            shutil.copyfileobj(r, f)


def lan_ips() -> list[str]:
    ips: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


class DemoHandler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map,
                      ".mjs": "text/javascript", ".js": "text/javascript",
                      ".wasm": "application/wasm", ".onnx": "application/octet-stream"}

    def __init__(self, *args, model: Path, manifest: bytes, **kwargs):
        self.model, self.manifest = model, manifest
        super().__init__(*args, directory=str(DEMO_DIR), **kwargs)

    def end_headers(self) -> None:
        # COOP/COEP -> crossOriginIsolated -> SharedArrayBuffer -> WASM đa luồng.
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()

    def _send_file(self, path: Path, ctype: str | None = None) -> None:
        if not path.is_file():
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype or self.guess_type(str(path)))
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if self.command != "HEAD":
            with open(path, "rb") as f:
                shutil.copyfileobj(f, self.wfile)

    def _safe_child(self, base: Path, name: str) -> Path | None:
        if "/" in name or "\\" in name or name.startswith("."):
            return None
        return base / name

    def do_GET(self) -> None:  # noqa: N802
        path = unquote(urlparse(self.path).path)
        if path == "/model.onnx":
            return self._send_file(self.model, "application/octet-stream")
        if path == "/api/manifest.json":
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(self.manifest)))
            self.end_headers()
            self.wfile.write(self.manifest)
            return
        for prefix, sub in (("/test/images/", "images"), ("/test/labels/", "labels")):
            if path.startswith(prefix):
                child = self._safe_child(TEST_DIR / sub, path[len(prefix):])
                return self._send_file(child) if child else self.send_error(404)
        if path == "/" or path == "/index.html" or path.startswith("/vendor/"):
            return super().do_GET()
        self.send_error(404)

    def log_message(self, fmt: str, *args) -> None:
        if args and str(args[1]) not in ("200", "304"):
            super().log_message(fmt, *args)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="file ONNX (đầu ra 1x300x6)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--lan", action="store_true", help="mở cho mạng LAN (0.0.0.0) thay vì chỉ localhost")
    ap.add_argument("--adb", action="store_true", help="tự chạy 'adb reverse' để điện thoại mở http://localhost")
    ap.add_argument("--adb-path", default="adb")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):  # console Windows (cp1252) không in được tiếng Việt
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    if not args.model.is_file():
        print(f"Không thấy mô hình: {args.model}", file=sys.stderr)
        return 1
    ensure_vendor()

    images = sorted(p.name for p in (TEST_DIR / "images").iterdir() if p.suffix.lower() in IMG_EXTS)
    manifest = json.dumps({
        "model": args.model.name,
        "model_size_MB": round(args.model.stat().st_size / 2**20, 1),
        "names": read_class_names(DATASET_YAML),
        "images": images,
    }, ensure_ascii=False).encode("utf-8")
    print(f"Mô hình: {args.model} ({args.model.stat().st_size / 2**20:.1f} MB) | ảnh Test: {len(images)}")

    if args.adb:
        adb = shutil.which(args.adb_path) or (r"C:\ADB\adb.exe" if Path(r"C:\ADB\adb.exe").exists() else None)
        if not adb:
            print("Không tìm thấy adb; bỏ --adb hoặc truyền --adb-path.", file=sys.stderr)
            return 1
        r = subprocess.run([adb, "reverse", f"tcp:{args.port}", f"tcp:{args.port}"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(f"adb reverse thất bại: {(r.stderr or r.stdout).strip()}\n"
                  "-> Kiểm tra: cắm cáp, bật USB debugging, chấp nhận hộp thoại trên điện thoại, "
                  "'adb devices' phải hiện 'device'.", file=sys.stderr)
            return 1
        print(f"adb reverse OK -> trên điện thoại mở Chrome: http://localhost:{args.port}")

    host = "0.0.0.0" if args.lan else "127.0.0.1"
    handler = partial(DemoHandler, model=args.model, manifest=manifest)
    server = ThreadingHTTPServer((host, args.port), handler)
    print(f"Đang phục vụ tại http://127.0.0.1:{args.port}")
    if args.lan:
        for ip in lan_ips():
            print(f"  LAN: http://{ip}:{args.port}  (cần cờ unsafely-treat-insecure-origin-as-secure để có WebGPU)")
    print("Ctrl+C để dừng.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
