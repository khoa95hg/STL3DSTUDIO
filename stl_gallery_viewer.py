import os
import sys
import math
import json
import time
import hashlib
import subprocess
import threading
from pathlib import Path
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from stl import mesh as stl_mesh

from PySide6.QtCore import (
    Qt, QSize, QRect, QRectF, QPoint, QPointF, QTimer, QThread, Signal,
    QAbstractListModel, QModelIndex, QSortFilterProxyModel, QVariantAnimation,
    QEasingCurve
)
from PySide6.QtGui import (
    QPixmap, QImage, QColor, QPainter, QPainterPath, QPen, QBrush,
    QLinearGradient, QRadialGradient, QFont, QFontMetrics, QPolygonF,
    QSurfaceFormat, QOffscreenSurface, QOpenGLContext, QMatrix4x4,
    QVector2D, QVector3D, QVector4D, QGuiApplication, QCursor, QAction, QIcon,
    QIntValidator
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLineEdit, QPushButton, QFileDialog, QLabel, QCheckBox, QListView,
    QFrame, QSplitter, QMessageBox, QStatusBar, QProgressBar, QComboBox,
    QSlider, QStyledItemDelegate, QStyle, QToolButton, QButtonGroup,
    QSizePolicy, QMenu, QDialog, QListWidget, QListWidgetItem, QInputDialog
)
from PySide6.QtOpenGL import (
    QOpenGLBuffer, QOpenGLShaderProgram, QOpenGLShader,
    QOpenGLVertexArrayObject, QOpenGLFramebufferObject,
    QOpenGLFramebufferObjectFormat
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget


APP_NAME = "STL 3D STUDIO"
APP_VERSION = "2.0"
THUMB_CACHE_VERSION = "v2_studio_msaa"
THUMB_WIDTH = 480
THUMB_HEIGHT = 330

# OpenGL Constants
GL_COLOR_BUFFER_BIT = 0x00004000
GL_DEPTH_BUFFER_BIT = 0x00000100
GL_TRIANGLES = 0x0004
GL_FLOAT = 0x1406
GL_DEPTH_TEST = 0x0B71
GL_BLEND = 0x0BE2
GL_SRC_ALPHA = 0x0302
GL_ONE_MINUS_SRC_ALPHA = 0x0303
GL_FRAMEBUFFER = 0x8D40
GL_TEXTURE_2D = 0x0DE1
GL_TEXTURE0 = 0x84C0
GL_LEQUAL = 0x0203

# Studio Material Presets: (Label, Hex, SpecularStrength, Shininess)
MATERIALS = [
    ("Xanh Studio", "#4ea6ff", 0.42, 46.0),
    ("Bạc Titanium", "#cbd5e1", 0.62, 68.0),
    ("Xanh Ngọc", "#2dd4bf", 0.38, 42.0),
    ("Vàng Hổ Phách", "#f59e0b", 0.48, 52.0),
    ("Đất Sét Mờ", "#e5dccb", 0.16, 22.0),
    ("Đỏ San Hô", "#fb7185", 0.38, 40.0),
]

BINARY_STL_DTYPE = np.dtype([
    ("normals", "<f4", (3,)),
    ("vectors", "<f4", (3, 3)),
    ("attr", "<u2"),
])


def get_cache_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    cache_dir = Path(base) / "STLGalleryViewer" / "cache_v2"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        import tempfile
        cache_dir = Path(tempfile.gettempdir()) / "STLGalleryViewer_cache_v2"
        cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


CACHE_DIR = get_cache_dir()
SETTINGS_PATH = CACHE_DIR.parent / "settings.json"
PRINT_HISTORY_PATH = CACHE_DIR.parent / "print_history.json"


def normalize_file_key(path: Path | str) -> str:
    return os.path.normcase(os.path.normpath(str(path)))


def load_print_history() -> dict[str, int]:
    try:
        if PRINT_HISTORY_PATH.exists():
            raw = json.loads(PRINT_HISTORY_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cleaned: dict[str, int] = {}
                for k, v in raw.items():
                    try:
                        cnt = int(v)
                    except (TypeError, ValueError):
                        continue
                    if cnt > 0 and isinstance(k, str) and k.strip():
                        cleaned[normalize_file_key(k)] = cnt
                return cleaned
    except Exception:
        pass
    return {}


def save_print_history(history: dict[str, int]):
    try:
        PRINT_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        cleaned = {k: int(v) for k, v in history.items() if int(v) > 0}
        PRINT_HISTORY_PATH.write_text(
            json.dumps(cleaned, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def load_app_settings() -> dict:
    try:
        if SETTINGS_PATH.exists():
            return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def save_app_settings(data: dict):
    try:
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def load_saved_libraries() -> list[dict]:
    raw = load_app_settings().get("saved_libraries", [])
    cleaned = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                name = str(item.get("name", "")).strip()
                path = str(item.get("path", "")).strip()
                if name and path:
                    cleaned.append({"name": name, "path": path})
    return cleaned


def save_saved_libraries(libraries: list[dict]):
    cfg = load_app_settings()
    cfg["saved_libraries"] = libraries
    save_app_settings(cfg)


def find_orcaslicer_exe() -> Path | None:
    """Locate OrcaSlicer executable from saved config, standard install paths, Registry, or PATH."""
    import shutil

    saved = load_app_settings().get("orcaslicer_path", "").strip()
    if saved:
        p = Path(saved)
        if p.is_file():
            return p

    candidates = []
    if sys.platform.startswith("win"):
        for env_key in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            base = os.environ.get(env_key)
            if base:
                candidates.append(Path(base) / "OrcaSlicer" / "orca-slicer.exe")
                candidates.append(Path(base) / "Programs" / "OrcaSlicer" / "orca-slicer.exe")
    else:
        candidates.extend([
            Path("/Applications/OrcaSlicer.app/Contents/MacOS/OrcaSlicer"),
            Path("/usr/bin/orca-slicer"),
            Path("/usr/local/bin/orca-slicer"),
        ])

    for cand in candidates:
        if cand.is_file():
            return cand

    which_hit = shutil.which("orca-slicer")
    if which_hit and Path(which_hit).is_file():
        return Path(which_hit)

    if sys.platform.startswith("win"):
        try:
            import winreg
            reg_paths = [
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
                (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
            ]
            for root_key, sub_path in reg_paths:
                try:
                    with winreg.OpenKey(root_key, sub_path) as key:
                        for i in range(winreg.QueryInfoKey(key)[0]):
                            try:
                                name = winreg.EnumKey(key, i)
                                with winreg.OpenKey(key, name) as app_key:
                                    disp, _ = winreg.QueryValueEx(app_key, "DisplayName")
                                    if "orca" in str(disp).lower():
                                        for val_name in ("DisplayIcon", "InstallLocation"):
                                            try:
                                                raw_val, _ = winreg.QueryValueEx(app_key, val_name)
                                                raw_str = str(raw_val).split(",")[0].strip().strip('"')
                                                vp = Path(raw_str)
                                                if vp.is_file() and vp.suffix.lower() == ".exe":
                                                    return vp
                                                if vp.is_dir() and (vp / "orca-slicer.exe").is_file():
                                                    return vp / "orca-slicer.exe"
                                            except OSError:
                                                continue
                            except OSError:
                                continue
                except OSError:
                    continue
        except Exception:
            pass
    return None


def make_cache_key(path_str: str, file_size: int, mtime_ns: int) -> str:
    payload = f"{THUMB_CACHE_VERSION}|{os.path.normcase(path_str)}|{file_size}|{mtime_ns}"
    return hashlib.sha1(payload.encode("utf-8", errors="ignore")).hexdigest()


def format_file_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def format_tri_short(tris: int) -> str:
    if tris >= 1_000_000:
        return f"{tris / 1_000_000:.2f}M ▲"
    if tris >= 1_000:
        return f"{tris / 1_000:.1f}k ▲"
    return f"{tris} ▲"


def choose_grid_step_mm(span_mm: float) -> float:
    """Pick a clean CAD grid interval so ~8-14 squares span the model."""
    target = max(span_mm / 8.0, 0.05)
    exp = math.floor(math.log10(target))
    base = 10.0 ** exp
    ratio = target / base
    if ratio < 1.5:
        return base
    if ratio < 3.5:
        return 2.0 * base
    if ratio < 7.5:
        return 5.0 * base
    return 10.0 * base


# =============================================================================
# FAST STL PARSER & GEOMETRY PIPELINE
# =============================================================================

def load_stl_fast(path: Path) -> np.ndarray:
    """Fast float32 STL reader supporting both Binary and ASCII STL files."""
    path_str = str(path)
    file_size = os.path.getsize(path_str)
    if file_size < 15:
        raise ValueError("File quá nhỏ hoặc rỗng.")

    # Fast direct binary path when header triangle count matches exact file size
    if file_size >= 84:
        with open(path_str, "rb") as f:
            header = f.read(84)
        tri_count = int.from_bytes(header[80:84], byteorder="little", signed=False)
        if tri_count > 0 and 84 + tri_count * 50 == file_size:
            records = np.fromfile(path_str, dtype=BINARY_STL_DTYPE, count=tri_count, offset=84)
            vectors = np.array(records["vectors"], dtype=np.float32, copy=True)
            if vectors.size == 0:
                raise ValueError("File STL không có mặt tam giác.")
            if not np.all(np.isfinite(vectors)):
                mask = np.all(np.isfinite(vectors), axis=(1, 2))
                vectors = vectors[mask]
                if vectors.size == 0:
                    raise ValueError("Tọa độ STL không hợp lệ (NaN/Inf).")
            return vectors

    # Fallback to numpy-stl for ASCII STL or non-standard binary headers
    data = stl_mesh.Mesh.from_file(path_str)
    vectors = np.asarray(data.vectors, dtype=np.float32)
    if vectors.size == 0:
        raise ValueError("File STL không có mặt tam giác.")
    if not np.all(np.isfinite(vectors)):
        mask = np.all(np.isfinite(vectors), axis=(1, 2))
        vectors = vectors[mask]
        if vectors.size == 0:
            raise ValueError("Tọa độ STL không hợp lệ (NaN/Inf).")
    return np.ascontiguousarray(vectors, dtype=np.float32)


def compute_flat_normals(tris: np.ndarray) -> np.ndarray:
    """Compute geometric face normals repeated per vertex: shape (N, 3, 3)."""
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    fn = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(fn, axis=1, keepdims=True)
    fn /= np.maximum(norms, 1e-12)
    out = np.empty_like(tris)
    out[:, 0] = fn
    out[:, 1] = fn
    out[:, 2] = fn
    return out


def compute_crease_normals(tris: np.ndarray, crease_deg: float = 38.0) -> np.ndarray:
    """
    Vectorized spatial-hash crease-angle normal smoothing.
    Curved surfaces (< crease_deg) become silky smooth while sharp CAD edges stay razor-crisp.
    """
    n_tris = len(tris)
    if n_tris == 0:
        return np.empty_like(tris)
    if n_tris > 260_000:
        return compute_flat_normals(tris)

    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    fn_raw = np.cross(v1 - v0, v2 - v0)
    area = np.linalg.norm(fn_raw, axis=1, keepdims=True)
    fn = fn_raw / np.maximum(area, 1e-12)

    c_fn = np.repeat(fn, 3, axis=0)
    c_w = np.repeat(fn_raw, 3, axis=0)

    pts = tris.reshape(-1, 3)
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    span = max(float((mx - mn).max()), 1e-6)
    scale = 100_000.0 / span

    q = np.rint((pts - mn) * scale).astype(np.int64)
    keys = (q[:, 0] * 73856093) ^ (q[:, 1] * 19349663) ^ (q[:, 2] * 83492791)
    order = np.argsort(keys, kind="quicksort")

    s_keys = keys[order]
    s_pts = pts[order]
    s_fn = c_fn[order]
    s_w = c_w[order]
    acc = s_w.copy()

    cos_th = np.float32(math.cos(math.radians(crease_deg)))
    tol2 = np.float32(((1.0 / scale) * 1.75) ** 2)
    max_shift = min(14, len(s_keys))

    for d in range(1, max_shift):
        same = s_keys[:-d] == s_keys[d:]
        idx = np.flatnonzero(same)
        if idx.size == 0:
            break
        jdx = idx + d
        dp = s_pts[idx] - s_pts[jdx]
        dist_ok = (dp[:, 0] * dp[:, 0] + dp[:, 1] * dp[:, 1] + dp[:, 2] * dp[:, 2]) <= tol2
        if not np.any(dist_ok):
            continue
        idx = idx[dist_ok]
        jdx = jdx[dist_ok]
        dots = (s_fn[idx] * s_fn[jdx]).sum(axis=1)
        ok = dots >= cos_th
        if np.any(ok):
            ii = idx[ok]
            jj = jdx[ok]
            acc[ii] += s_w[jj]
            acc[jj] += s_w[ii]

    norms = np.linalg.norm(acc, axis=1, keepdims=True)
    valid = norms > 1e-12
    s_out = np.where(valid, acc / np.maximum(norms, 1e-12), s_fn)
    out = np.empty_like(s_out)
    out[order] = s_out
    return out.reshape(-1, 3, 3)


class PreparedMesh:
    """Normalized GPU-ready mesh payload + physical dimensions."""
    __slots__ = (
        "vbo_bytes", "vertex_count", "triangles", "size_mm",
        "span_mm", "z_min_norm", "xy_half_norm", "byte_len",
        "fallback_tris", "fallback_normals"
    )

    def __init__(self, tris: np.ndarray, smooth: bool = True, keep_fallback: bool = False):
        self.triangles = int(len(tris))
        pts = tris.reshape(-1, 3)
        mins = pts.min(axis=0)
        maxs = pts.max(axis=0)
        size = (maxs - mins).astype(np.float64)
        self.size_mm = (float(size[0]), float(size[1]), float(size[2]))
        center = (mins + maxs) * 0.5
        span = max(float(size.max()), 1e-5)
        self.span_mm = span

        norm_tris = (tris - center) / np.float32(span)
        normals = compute_crease_normals(norm_tris) if smooth else compute_flat_normals(norm_tris)

        norm_mins = (mins - center) / span
        norm_maxs = (maxs - center) / span
        self.z_min_norm = float(norm_mins[2])
        self.xy_half_norm = (
            max(float(norm_maxs[0] - norm_mins[0]) * 0.5, 0.04),
            max(float(norm_maxs[1] - norm_mins[1]) * 0.5, 0.04),
        )

        interleaved = np.empty((self.triangles, 3, 6), dtype=np.float32)
        interleaved[:, :, :3] = norm_tris
        interleaved[:, :, 3:] = normals
        self.vertex_count = self.triangles * 3
        self.vbo_bytes = interleaved.tobytes()
        self.byte_len = len(self.vbo_bytes)

        if keep_fallback:
            if self.triangles > 8000:
                idx = np.linspace(0, self.triangles - 1, 8000, dtype=np.int32)
                self.fallback_tris = norm_tris[idx].copy()
            else:
                self.fallback_tris = norm_tris.copy()
            v0, v1, v2 = self.fallback_tris[:, 0], self.fallback_tris[:, 1], self.fallback_tris[:, 2]
            fn = np.cross(v1 - v0, v2 - v0)
            fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
            self.fallback_normals = fn
        else:
            self.fallback_tris = None
            self.fallback_normals = None


class MeshLRUCache:
    """Bounded LRU cache so browsing thousands of STLs never bloats RAM."""
    def __init__(self, max_items: int = 10, max_bytes: int = 180 * 1024 * 1024):
        self.max_items = max_items
        self.max_bytes = max_bytes
        self._store: OrderedDict[str, PreparedMesh] = OrderedDict()
        self._total_bytes = 0
        self._lock = threading.Lock()

    def get(self, key: str):
        with self._lock:
            item = self._store.get(key)
            if item is not None:
                self._store.move_to_end(key)
            return item

    def put(self, key: str, mesh_obj: PreparedMesh):
        with self._lock:
            if key in self._store:
                old = self._store.pop(key)
                self._total_bytes -= old.byte_len
            self._store[key] = mesh_obj
            self._total_bytes += mesh_obj.byte_len
            while len(self._store) > self.max_items or (
                len(self._store) > 1 and self._total_bytes > self.max_bytes
            ):
                _, evicted = self._store.popitem(last=False)
                self._total_bytes -= evicted.byte_len

    def clear(self):
        with self._lock:
            self._store.clear()
            self._total_bytes = 0


# =============================================================================
# GLSL 3.30 STUDIO SHADERS + SOFTWARE STUDIO FALLBACK
# =============================================================================

BG_VERT_SRC = """#version 330 core
out vec2 v_uv;
void main() {
    vec2 pos = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    v_uv = pos;
    gl_Position = vec4(pos * 2.0 - 1.0, 0.9999, 1.0);
}
"""

BG_FRAG_SRC = """#version 330 core
in vec2 v_uv;
out vec4 frag_color;
void main() {
    vec2 c = v_uv - vec2(0.5, 0.56);
    float radial = clamp(length(c * vec2(1.15, 1.05)), 0.0, 1.0);
    vec3 top_col = vec3(0.118, 0.157, 0.220);
    vec3 bot_col = vec3(0.055, 0.075, 0.108);
    vec3 grad = mix(bot_col, top_col, smoothstep(0.0, 1.0, v_uv.y));
    vec3 glow = vec3(0.155, 0.215, 0.305) * (1.0 - smoothstep(0.0, 0.85, radial)) * 0.42;
    // Subtle hash dither prevents 8-bit banding on smooth dark gradients
    float dither = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5;
    frag_color = vec4(grad + glow + dither / 255.0, 1.0);
}
"""

FLOOR_VERT_SRC = """#version 330 core
layout(location = 0) in vec2 a_quad;
uniform mat4 u_mvp;
uniform float u_floor_z;
uniform float u_extent;
out vec2 v_xy;
void main() {
    v_xy = a_quad * u_extent;
    gl_Position = u_mvp * vec4(v_xy, u_floor_z, 1.0);
}
"""

FLOOR_FRAG_SRC = """#version 330 core
in vec2 v_xy;
uniform float u_extent;
uniform float u_minor_step;
uniform vec2 u_shadow_half;
uniform int u_show_grid;
out vec4 frag_color;

float grid_line(vec2 coord, float step_val) {
    vec2 g = abs(fract(coord / step_val - 0.5) - 0.5) / max(fwidth(coord / step_val), vec2(1e-4));
    return 1.0 - clamp(min(g.x, g.y), 0.0, 1.0);
}

void main() {
    float r = length(v_xy) / max(u_extent, 1e-4);
    float fade = 1.0 - smoothstep(0.28, 0.98, r);

    // Soft elliptical ambient contact shadow directly beneath the model
    vec2 sp = v_xy / max(u_shadow_half * 1.45, vec2(0.03));
    float shadow = exp(-dot(sp, sp) * 1.45) * 0.42;

    if (u_show_grid == 0) {
        if (shadow < 0.005) discard;
        frag_color = vec4(0.02, 0.03, 0.05, shadow * fade);
        return;
    }

    float minor_l = grid_line(v_xy, u_minor_step);
    float major_l = grid_line(v_xy, u_minor_step * 5.0);

    vec2 ax_d = abs(v_xy) / max(fwidth(v_xy), vec2(1e-4));
    float x_axis = 1.0 - clamp(ax_d.y * 0.75, 0.0, 1.0);
    float y_axis = 1.0 - clamp(ax_d.x * 0.75, 0.0, 1.0);

    vec3 col = vec3(0.22, 0.30, 0.41) * minor_l * 0.45;
    col = mix(col, vec3(0.36, 0.49, 0.66), major_l * 0.78);
    col = mix(col, vec3(0.92, 0.34, 0.38), x_axis * 0.75);
    col = mix(col, vec3(0.24, 0.82, 0.52), y_axis * 0.75);

    float grid_alpha = max(max(minor_l * 0.24, major_l * 0.52), max(x_axis, y_axis) * 0.65) * fade;
    float total_alpha = clamp(grid_alpha + shadow * fade, 0.0, 0.88);
    if (total_alpha < 0.004) discard;

    vec3 final_col = mix(vec3(0.02, 0.03, 0.05), col, grid_alpha / max(total_alpha, 1e-4));
    frag_color = vec4(final_col, total_alpha);
}
"""

MESH_VERT_SRC = """#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_norm;
uniform mat4 u_mvp;
out vec3 v_world_pos;
out vec3 v_norm;
out vec3 v_bary;
void main() {
    v_world_pos = a_pos;
    v_norm = a_norm;
    int vid = gl_VertexID % 3;
    v_bary = vec3(vid == 0 ? 1.0 : 0.0, vid == 1 ? 1.0 : 0.0, vid == 2 ? 1.0 : 0.0);
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}
"""

MESH_FRAG_SRC = """#version 330 core
in vec3 v_world_pos;
in vec3 v_norm;
in vec3 v_bary;

uniform vec3 u_cam_pos;
uniform vec3 u_cam_right;
uniform vec3 u_cam_up;
uniform vec3 u_cam_fwd;
uniform vec3 u_base_color;
uniform float u_spec_strength;
uniform float u_shininess;
uniform int u_flat;
uniform int u_wire;

out vec4 frag_color;

void main() {
    vec3 n;
    if (u_flat == 1) {
        n = normalize(cross(dFdx(v_world_pos), dFdy(v_world_pos)));
    } else {
        float nl = length(v_norm);
        n = (nl > 1e-5) ? (v_norm / nl) : normalize(cross(dFdx(v_world_pos), dFdy(v_world_pos)));
    }

    vec3 v = normalize(u_cam_pos - v_world_pos);
    if (dot(n, v) < 0.0) n = -n;

    // Camera-anchored 3-point studio rig + subtle Z-up world hemisphere bounce
    vec3 key_dir  = normalize(-u_cam_fwd * 0.58 + u_cam_right * 0.52 + u_cam_up * 0.62);
    vec3 fill_dir = normalize(-u_cam_fwd * 0.45 - u_cam_right * 0.78 + u_cam_up * 0.22);
    vec3 rim_dir  = normalize( u_cam_fwd * 0.55 - u_cam_right * 0.35 + u_cam_up * 0.75);

    float ndl_key  = max(dot(n, key_dir), 0.0);
    float ndl_fill = max(dot(n, fill_dir), 0.0);
    float ndl_rim  = max(dot(n, rim_dir), 0.0);

    // World Z-up sky/ground hemisphere ambient
    float hemi = n.z * 0.5 + 0.5;
    vec3 ambient = mix(vec3(0.11, 0.13, 0.17), vec3(0.24, 0.28, 0.34), hemi);

    vec3 diffuse = u_base_color * (
        ambient +
        vec3(1.00, 0.98, 0.95) * (ndl_key * 0.74) +
        vec3(0.68, 0.82, 1.00) * (ndl_fill * 0.34) +
        vec3(0.80, 0.90, 1.00) * (ndl_rim * 0.20)
    );

    // Dual-lobe studio specular + Fresnel silhouette rim
    vec3 h_key = normalize(key_dir + v);
    float spec_tight = pow(max(dot(n, h_key), 0.0), u_shininess);
    float spec_broad = pow(max(dot(n, h_key), 0.0), max(u_shininess * 0.25, 6.0)) * 0.18;
    vec3 specular = vec3(1.0, 0.99, 0.97) * ((spec_tight + spec_broad) * u_spec_strength);

    float fresnel = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 3.2);
    vec3 rim_glow = mix(u_base_color, vec3(0.82, 0.91, 1.0), 0.6) * (fresnel * 0.18);

    vec3 col = diffuse + specular + rim_glow;
    // Gentle filmic shoulder prevents blown-out highlights on bright metals
    col = col / (vec3(1.0) + max(col - vec3(0.85), vec3(0.0)) * 0.38);

    if (u_wire == 1) {
        vec3 d = fwidth(v_bary);
        vec3 a3 = smoothstep(vec3(0.0), d * 1.15, v_bary);
        float edge = min(min(a3.x, a3.y), a3.z);
        vec3 wire_col = mix(vec3(0.04, 0.06, 0.09), vec3(0.88, 0.95, 1.0), 0.18);
        col = mix(wire_col, col, edge);
    }

    frag_color = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""

BLIT_VERT_SRC = """#version 330 core
out vec2 v_uv;
void main() {
    vec2 pos = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    v_uv = pos;
    gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
}
"""

BLIT_FRAG_SRC = """#version 330 core
in vec2 v_uv;
uniform sampler2D u_tex;
out vec4 frag_color;
void main() {
    frag_color = texture(u_tex, v_uv);
}
"""


def compute_orbit_camera(azim_deg: float, elev_deg: float, distance: float, target: QVector3D):
    """Compute Z-up orbit camera eye, forward, right, up vectors + MVP helpers."""
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    cos_el = math.cos(el)
    offset = QVector3D(
        distance * cos_el * math.cos(az),
        distance * cos_el * math.sin(az),
        distance * math.sin(el),
    )
    eye = target + offset
    fwd = (target - eye).normalized()
    world_up = QVector3D(0.0, 0.0, 1.0)
    right = QVector3D.crossProduct(fwd, world_up)
    if right.lengthSquared() < 1e-6:
        right = QVector3D(-math.sin(az), math.cos(az), 0.0)
    right.normalize()
    up = QVector3D.crossProduct(right, fwd).normalized()
    return eye, fwd, right, up


def render_software_preview(tris: np.ndarray, width: int = THUMB_WIDTH, height: int = THUMB_HEIGHT,
                            azim_deg: float = 42.0, elev_deg: float = 26.0,
                            base_hex: str = "#4ea6ff") -> QImage:
    """Pure NumPy + QPainter studio fallback renderer when OpenGL 3.3 is unavailable."""
    img = QImage(width, height, QImage.Format_ARGB32_Premultiplied)
    painter = QPainter(img)
    painter.setRenderHint(QPainter.Antialiasing, True)

    grad = QLinearGradient(0, 0, 0, height)
    grad.setColorAt(0.0, QColor("#1e2838"))
    grad.setColorAt(1.0, QColor("#0e131b"))
    painter.fillRect(0, 0, width, height, grad)

    if len(tris) == 0:
        painter.end()
        return img

    faces = tris
    if len(faces) > 6500:
        idx = np.linspace(0, len(faces) - 1, 6500, dtype=np.int32)
        faces = faces[idx]

    pts = faces.reshape(-1, 3)
    center = (pts.min(axis=0) + pts.max(axis=0)) * 0.5
    span = max(float((pts.max(axis=0) - pts.min(axis=0)).max()), 1e-5)
    nf = (faces - center) / span

    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    fwd = np.array([-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), -math.sin(el)], dtype=np.float32)
    right = np.array([-math.sin(az), math.cos(az), 0.0], dtype=np.float32)
    up = np.cross(right, fwd)

    x_cam = nf @ right
    y_cam = nf @ up
    z_cam = nf @ (-fwd)

    dist = 2.05
    denom = np.maximum(dist - z_cam, 0.25)
    scale = min(width, height) * 1.38
    sx = width * 0.5 + (x_cam / denom) * scale
    sy = height * 0.52 - (y_cam / denom) * scale

    v0, v1, v2 = nf[:, 0], nf[:, 1], nf[:, 2]
    fn = np.cross(v1 - v0, v2 - v0)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    flip = (fn @ (-fwd)) < 0
    fn[flip] *= -1.0

    order = np.argsort(z_cam.mean(axis=1))
    sx, sy, fn = sx[order], sy[order], fn[order]

    key_dir = (-fwd * 0.58 + right * 0.52 + up * 0.62)
    key_dir /= np.linalg.norm(key_dir)
    fill_dir = (-fwd * 0.45 - right * 0.78 + up * 0.22)
    fill_dir /= np.linalg.norm(fill_dir)

    c = QColor(base_hex)
    base_rgb = np.array([c.redF(), c.greenF(), c.blueF()], dtype=np.float32)
    k_l = np.maximum(fn @ key_dir, 0.0)[:, None]
    f_l = np.maximum(fn @ fill_dir, 0.0)[:, None]
    spec = (np.maximum(fn @ key_dir, 0.0) ** 28.0)[:, None] * 0.35
    rgb = np.clip(base_rgb * (0.24 + 0.72 * k_l + 0.30 * f_l) + spec, 0.0, 1.0)
    rgb_u8 = (rgb * 255.0).astype(np.uint8)

    painter.setPen(Qt.NoPen)
    for i in range(len(sx)):
        r, g, b = int(rgb_u8[i, 0]), int(rgb_u8[i, 1]), int(rgb_u8[i, 2])
        painter.setBrush(QColor(r, g, b))
        poly = QPolygonF([
            QPointF(float(sx[i, 0]), float(sy[i, 0])),
            QPointF(float(sx[i, 1]), float(sy[i, 1])),
            QPointF(float(sx[i, 2]), float(sy[i, 2])),
        ])
        painter.drawPolygon(poly)

    painter.end()
    return img


class StudioGLCore:
    """Shared OpenGL 3.3 studio shader pipeline used by both Interactive Viewport and Offscreen Thumbnail Worker."""
    def __init__(self):
        self.ready = False
        self.bg_prog = None
        self.floor_prog = None
        self.mesh_prog = None
        self.blit_prog = None

        self.empty_vao = None
        self.floor_vao = None
        self.floor_vbo = None
        self.mesh_vao = None
        self.mesh_vbo = None
        self.vertex_count = 0

    def init_gl(self, ctx: QOpenGLContext) -> bool:
        try:
            self.bg_prog = self._compile(BG_VERT_SRC, BG_FRAG_SRC)
            self.floor_prog = self._compile(FLOOR_VERT_SRC, FLOOR_FRAG_SRC)
            self.mesh_prog = self._compile(MESH_VERT_SRC, MESH_FRAG_SRC)
            self.blit_prog = self._compile(BLIT_VERT_SRC, BLIT_FRAG_SRC)
            if not all([self.bg_prog, self.floor_prog, self.mesh_prog, self.blit_prog]):
                return False

            self.empty_vao = QOpenGLVertexArrayObject()
            self.empty_vao.create()

            # Floor quad [-1, 1]^2
            self.floor_vao = QOpenGLVertexArrayObject()
            self.floor_vao.create()
            self.floor_vao.bind()
            self.floor_vbo = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
            self.floor_vbo.create()
            self.floor_vbo.bind()
            quad = np.array([
                [-1.0, -1.0], [1.0, -1.0], [1.0, 1.0],
                [-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0],
            ], dtype=np.float32)
            self.floor_vbo.allocate(quad.tobytes(), quad.nbytes)
            self.floor_prog.bind()
            self.floor_prog.enableAttributeArray(0)
            self.floor_prog.setAttributeBuffer(0, GL_FLOAT, 0, 2, 8)
            self.floor_prog.release()
            self.floor_vbo.release()
            self.floor_vao.release()

            # Mesh VAO + VBO (interleaved pos.xyz + norm.xyz = 24 bytes/vertex)
            self.mesh_vao = QOpenGLVertexArrayObject()
            self.mesh_vao.create()
            self.mesh_vao.bind()
            self.mesh_vbo = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
            self.mesh_vbo.create()
            self.mesh_vbo.setUsagePattern(QOpenGLBuffer.DynamicDraw)
            self.mesh_vbo.bind()
            self.mesh_prog.bind()
            self.mesh_prog.enableAttributeArray(0)
            self.mesh_prog.setAttributeBuffer(0, GL_FLOAT, 0, 3, 24)
            self.mesh_prog.enableAttributeArray(1)
            self.mesh_prog.setAttributeBuffer(1, GL_FLOAT, 12, 3, 24)
            self.mesh_prog.release()
            self.mesh_vbo.release()
            self.mesh_vao.release()

            self.ready = True
            return True
        except Exception:
            self.ready = False
            return False

    @staticmethod
    def _compile(vs_src: str, fs_src: str):
        prog = QOpenGLShaderProgram()
        if not prog.addShaderFromSourceCode(QOpenGLShader.Vertex, vs_src):
            return None
        if not prog.addShaderFromSourceCode(QOpenGLShader.Fragment, fs_src):
            return None
        if not prog.link():
            return None
        return prog

    def upload_mesh(self, mesh_obj: PreparedMesh):
        if not self.ready or mesh_obj is None:
            self.vertex_count = 0
            return
        self.mesh_vbo.bind()
        self.mesh_vbo.allocate(mesh_obj.vbo_bytes, mesh_obj.byte_len)
        self.mesh_vbo.release()
        self.vertex_count = mesh_obj.vertex_count

    def clear_mesh(self):
        self.vertex_count = 0

    def draw_scene(
        self,
        f,
        width_px: int,
        height_px: int,
        azim_deg: float,
        elev_deg: float,
        distance: float,
        target: QVector3D,
        base_color: QColor,
        spec_strength: float,
        shininess: float,
        flat_shading: bool,
        wireframe: bool,
        show_grid: bool,
        draw_shadow_floor: bool,
        z_min_norm: float,
        xy_half_norm: tuple,
        span_mm: float,
    ):
        f.glViewport(0, 0, width_px, height_px)
        f.glClearColor(0.08, 0.11, 0.15, 1.0)
        f.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        # 1. Studio Gradient Backdrop
        f.glDisable(GL_DEPTH_TEST)
        self.bg_prog.bind()
        self.empty_vao.bind()
        f.glDrawArrays(GL_TRIANGLES, 0, 3)
        self.empty_vao.release()
        self.bg_prog.release()

        f.glEnable(GL_DEPTH_TEST)
        f.glDepthFunc(GL_LEQUAL)

        aspect = max(width_px / max(height_px, 1), 0.1)
        proj = QMatrix4x4()
        proj.perspective(34.0, aspect, 0.03, 45.0)

        eye, fwd, right, up = compute_orbit_camera(azim_deg, elev_deg, distance, target)
        view = QMatrix4x4()
        view.lookAt(eye, target, up)
        mvp = proj * view

        # 2. STL Mesh with 3-Point Studio Shader
        if self.vertex_count > 0:
            p = self.mesh_prog
            p.bind()
            p.setUniformValue(p.uniformLocation("u_mvp"), mvp)
            p.setUniformValue(p.uniformLocation("u_cam_pos"), eye)
            p.setUniformValue(p.uniformLocation("u_cam_right"), right)
            p.setUniformValue(p.uniformLocation("u_cam_up"), up)
            p.setUniformValue(p.uniformLocation("u_cam_fwd"), fwd)
            p.setUniformValue(
                p.uniformLocation("u_base_color"),
                QVector3D(base_color.redF(), base_color.greenF(), base_color.blueF()),
            )
            p.setUniformValue1f(p.uniformLocation("u_spec_strength"), float(spec_strength))
            p.setUniformValue1f(p.uniformLocation("u_shininess"), float(shininess))
            p.setUniformValue1i(p.uniformLocation("u_flat"), 1 if flat_shading else 0)
            p.setUniformValue1i(p.uniformLocation("u_wire"), 1 if wireframe else 0)

            self.mesh_vao.bind()
            f.glDrawArrays(GL_TRIANGLES, 0, self.vertex_count)
            self.mesh_vao.release()
            p.release()

        # 3. Anti-aliased Millimeter Build-Plate Floor Grid + Soft Contact Shadow
        if draw_shadow_floor:
            step_mm = choose_grid_step_mm(span_mm)
            minor_norm = float(step_mm / max(span_mm, 1e-5)) * 0.2
            extent = max(1.15, distance * 0.72)

            f.glEnable(GL_BLEND)
            f.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            fp = self.floor_prog
            fp.bind()
            fp.setUniformValue(fp.uniformLocation("u_mvp"), mvp)
            fp.setUniformValue1f(fp.uniformLocation("u_floor_z"), float(z_min_norm - 0.0015))
            fp.setUniformValue1f(fp.uniformLocation("u_extent"), float(extent))
            fp.setUniformValue1f(fp.uniformLocation("u_minor_step"), max(minor_norm, 0.008))
            fp.setUniformValue(
                fp.uniformLocation("u_shadow_half"),
                QVector2D(float(xy_half_norm[0]), float(xy_half_norm[1])),
            )
            fp.setUniformValue1i(fp.uniformLocation("u_show_grid"), 1 if show_grid else 0)

            self.floor_vao.bind()
            f.glDrawArrays(GL_TRIANGLES, 0, 6)
            self.floor_vao.release()
            fp.release()
            f.glDisable(GL_BLEND)


# =============================================================================
# INTERACTIVE 3D STUDIO VIEWPORT
# =============================================================================

class StudioGLViewport(QOpenGLWidget):
    """Hardware-accelerated 8x MSAA OpenGL 3.3 CAD/Studio 3D STL Viewer."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 360)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setMouseTracking(True)

        self.core = StudioGLCore()
        self.gl_supported = False
        self.current_mesh: PreparedMesh = None

        # Camera state (Z-up)
        self.azim = 42.0
        self.elev = 25.0
        self.distance = 1.92
        self.target = QVector3D(0.0, 0.0, 0.0)

        # Render toggles & material
        self.material_index = 0
        self.flat_shading = False
        self.wireframe = False
        self.show_grid = True
        self.auto_rotate = False

        # Multisampled FBOs for guaranteed crisp anti-aliasing on all GPU drivers
        self._msaa_fbo = None
        self._resolve_fbo = None
        self._fbo_size = (0, 0)

        # Mouse interaction state
        self._drag_mode = None
        self._last_pos = QPointF()

        # Smooth camera preset animation
        self._cam_anim = QVariantAnimation(self)
        self._cam_anim.setDuration(210)
        self._cam_anim.setEasingCurve(QEasingCurve.OutCubic)
        self._anim_start = (42.0, 25.0, 1.92, QVector3D(0, 0, 0))
        self._anim_end = (42.0, 25.0, 1.92, QVector3D(0, 0, 0))
        self._cam_anim.valueChanged.connect(self._on_anim_step)

        # 60 FPS Turntable timer
        self._turntable_timer = QTimer(self)
        self._turntable_timer.setInterval(16)
        self._turntable_timer.timeout.connect(self._on_turntable_tick)

    def initializeGL(self):
        ctx = self.context()
        self.gl_supported = bool(ctx and ctx.isValid() and self.core.init_gl(ctx))
        if self.gl_supported and self.current_mesh is not None:
            self.core.upload_mesh(self.current_mesh)

    def _ensure_fbos(self, w_px: int, h_px: int):
        if self._msaa_fbo is not None and self._fbo_size == (w_px, h_px):
            return
        self._msaa_fbo = None
        self._resolve_fbo = None

        fmt = QOpenGLFramebufferObjectFormat()
        fmt.setSamples(8)
        fmt.setAttachment(QOpenGLFramebufferObject.CombinedDepthStencil)
        msaa = QOpenGLFramebufferObject(w_px, h_px, fmt)
        if not msaa.isValid():
            fmt.setSamples(4)
            msaa = QOpenGLFramebufferObject(w_px, h_px, fmt)

        resolve = QOpenGLFramebufferObject(w_px, h_px)
        self._msaa_fbo = msaa
        self._resolve_fbo = resolve
        self._fbo_size = (w_px, h_px)

    def set_mesh(self, mesh_obj: PreparedMesh, reset_camera: bool = True):
        self.current_mesh = mesh_obj
        if self.gl_supported and self.context() is not None:
            self.makeCurrent()
            if mesh_obj is not None:
                self.core.upload_mesh(mesh_obj)
            else:
                self.core.clear_mesh()
            self.doneCurrent()
        if reset_camera:
            self.azim = 42.0
            self.elev = 25.0
            self.distance = 1.92
            self.target = QVector3D(0.0, 0.0, 0.0)
        self.update()

    def set_camera_preset(self, azim: float, elev: float, distance: float = 1.92):
        self._cam_anim.stop()
        # Shortest angular path for azimuth
        cur_az = self.azim
        diff = (azim - cur_az + 180.0) % 360.0 - 180.0
        target_az = cur_az + diff
        self._anim_start = (cur_az, self.elev, self.distance, QVector3D(self.target))
        self._anim_end = (target_az, elev, distance, QVector3D(0.0, 0.0, 0.0))
        self._cam_anim.setStartValue(0.0)
        self._cam_anim.setEndValue(1.0)
        self._cam_anim.start()

    def _on_anim_step(self, t_val):
        t = float(t_val)
        a0, e0, d0, p0 = self._anim_start
        a1, e1, d1, p1 = self._anim_end
        self.azim = a0 + (a1 - a0) * t
        self.elev = e0 + (e1 - e0) * t
        self.distance = d0 + (d1 - d0) * t
        self.target = p0 * (1.0 - t) + p1 * t
        self.update()

    def set_auto_rotate(self, enabled: bool):
        self.auto_rotate = enabled
        if enabled:
            self._turntable_timer.start()
        else:
            self._turntable_timer.stop()

    def _on_turntable_tick(self):
        if self.current_mesh is not None and self._drag_mode is None:
            self.azim = (self.azim + 0.45) % 360.0
            self.update()

    def set_material(self, index: int):
        self.material_index = max(0, min(index, len(MATERIALS) - 1))
        self.update()

    def paintGL(self):
        dpr = self.devicePixelRatioF()
        w_px = max(1, int(round(self.width() * dpr)))
        h_px = max(1, int(round(self.height() * dpr)))

        if self.gl_supported:
            f = self.context().functions()
            self._ensure_fbos(w_px, h_px)
            _, hex_col, spec_s, shininess = MATERIALS[self.material_index]
            z_min = self.current_mesh.z_min_norm if self.current_mesh else -0.25
            xy_half = self.current_mesh.xy_half_norm if self.current_mesh else (0.25, 0.25)
            span_mm = self.current_mesh.span_mm if self.current_mesh else 100.0

            self._msaa_fbo.bind()
            self.core.draw_scene(
                f=f,
                width_px=w_px,
                height_px=h_px,
                azim_deg=self.azim,
                elev_deg=self.elev,
                distance=self.distance,
                target=self.target,
                base_color=QColor(hex_col),
                spec_strength=spec_s,
                shininess=shininess,
                flat_shading=self.flat_shading,
                wireframe=self.wireframe,
                show_grid=self.show_grid,
                draw_shadow_floor=(self.current_mesh is not None or self.show_grid),
                z_min_norm=z_min,
                xy_half_norm=xy_half,
                span_mm=span_mm,
            )
            self._msaa_fbo.release()

            rect = QRect(0, 0, w_px, h_px)
            QOpenGLFramebufferObject.blitFramebuffer(self._resolve_fbo, rect, self._msaa_fbo, rect)

            f.glBindFramebuffer(GL_FRAMEBUFFER, self.defaultFramebufferObject())
            f.glViewport(0, 0, w_px, h_px)
            f.glDisable(GL_DEPTH_TEST)
            self.core.blit_prog.bind()
            f.glActiveTexture(GL_TEXTURE0)
            f.glBindTexture(GL_TEXTURE_2D, self._resolve_fbo.texture())
            self.core.blit_prog.setUniformValue1i(self.core.blit_prog.uniformLocation("u_tex"), 0)
            self.core.empty_vao.bind()
            f.glDrawArrays(GL_TRIANGLES, 0, 3)
            self.core.empty_vao.release()
            self.core.blit_prog.release()

        # Crisp 2D HUD overlay via QPainter
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        self._draw_hud(painter)
        painter.end()

    def _draw_hud(self, painter: QPainter):
        if not self.gl_supported and self.current_mesh is not None and self.current_mesh.fallback_tris is not None:
            _, hex_col, _, _ = MATERIALS[self.material_index]
            dpr = self.devicePixelRatioF()
            sw_img = render_software_preview(
                self.current_mesh.fallback_tris,
                max(100, int(self.width() * dpr)),
                max(100, int(self.height() * dpr)),
                azim_deg=self.azim,
                elev_deg=self.elev,
                base_hex=hex_col,
            )
            sw_img.setDevicePixelRatio(dpr)
            painter.drawImage(0, 0, sw_img)

        if self.current_mesh is None:
            # Modern empty-state card centered in viewport
            box_w, box_h = 310, 110
            rx = (self.width() - box_w) * 0.5
            ry = (self.height() - box_h) * 0.5
            rect = QRectF(rx, ry, box_w, box_h)
            painter.setPen(QPen(QColor(78, 166, 255, 65), 1.0))
            painter.setBrush(QColor(15, 22, 32, 185))
            painter.drawRoundedRect(rect, 12, 12)

            f_title = QFont("Segoe UI", 11, QFont.DemiBold)
            painter.setFont(f_title)
            painter.setPen(QColor("#e2ecf8"))
            painter.drawText(QRectF(rx, ry + 22, box_w, 28), Qt.AlignCenter, "Chọn một mô hình STL để xem 3D")

            f_sub = QFont("Segoe UI", 9)
            painter.setFont(f_sub)
            painter.setPen(QColor("#8ca0ba"))
            painter.drawText(
                QRectF(rx + 16, ry + 54, box_w - 32, 40),
                Qt.AlignCenter | Qt.TextWordWrap,
                "Hỗ trợ xoay 360° • Ánh sáng Studio 8x MSAA • Phóng to & kiểm tra lưới tam giác",
            )
            return

        # Bottom-left subtle HUD pill showing grid interval & shading mode
        step_mm = choose_grid_step_mm(self.current_mesh.span_mm)
        step_txt = f"{step_mm:g} mm"
        mode_txt = "Phẳng (Facets)" if self.flat_shading else "Mượt (Auto-Smooth)"
        if self.wireframe:
            mode_txt += " + Lưới"
        hud_text = f"Chế độ: {mode_txt}" + (f"  •  Ô lưới lớn: {step_txt}" if self.show_grid else "")

        font = QFont("Segoe UI", 8, QFont.Medium)
        painter.setFont(font)
        fm = QFontMetrics(font)
        tw = fm.horizontalAdvance(hud_text) + 22
        pill = QRectF(12, self.height() - 34, tw, 23)
        painter.setPen(QPen(QColor(255, 255, 255, 28), 1.0))
        painter.setBrush(QColor(13, 19, 28, 175))
        painter.drawRoundedRect(pill, 7, 7)
        painter.setPen(QColor("#b8cae0"))
        painter.drawText(pill, Qt.AlignCenter, hud_text)

    def export_high_res_png(self, out_path: Path, width: int = 1920, height: int = 1440) -> bool:
        if self.current_mesh is None:
            return False
        if not self.gl_supported:
            _, hex_col, _, _ = MATERIALS[self.material_index]
            tris = self.current_mesh.fallback_tris if self.current_mesh.fallback_tris is not None else np.zeros((0, 3, 3), dtype=np.float32)
            img = render_software_preview(tris, width, height, self.azim, self.elev, hex_col)
            return img.save(str(out_path), "PNG")

        self.makeCurrent()
        try:
            f = self.context().functions()
            fmt = QOpenGLFramebufferObjectFormat()
            fmt.setSamples(8)
            fmt.setAttachment(QOpenGLFramebufferObject.CombinedDepthStencil)
            msaa = QOpenGLFramebufferObject(width, height, fmt)
            if not msaa.isValid():
                fmt.setSamples(4)
                msaa = QOpenGLFramebufferObject(width, height, fmt)
            resolve = QOpenGLFramebufferObject(width, height)

            _, hex_col, spec_s, shininess = MATERIALS[self.material_index]
            msaa.bind()
            self.core.draw_scene(
                f=f,
                width_px=width,
                height_px=height,
                azim_deg=self.azim,
                elev_deg=self.elev,
                distance=self.distance,
                target=self.target,
                base_color=QColor(hex_col),
                spec_strength=spec_s,
                shininess=shininess,
                flat_shading=self.flat_shading,
                wireframe=self.wireframe,
                show_grid=self.show_grid,
                draw_shadow_floor=True,
                z_min_norm=self.current_mesh.z_min_norm,
                xy_half_norm=self.current_mesh.xy_half_norm,
                span_mm=self.current_mesh.span_mm,
            )
            msaa.release()
            rect = QRect(0, 0, width, height)
            QOpenGLFramebufferObject.blitFramebuffer(resolve, rect, msaa, rect)
            img = resolve.toImage()
            return img.save(str(out_path), "PNG")
        finally:
            self.doneCurrent()

    def mousePressEvent(self, event):
        self._cam_anim.stop()
        pos = event.position()
        self._last_pos = pos
        if event.button() == Qt.LeftButton:
            if event.modifiers() & Qt.ShiftModifier:
                self._drag_mode = "pan"
                self.setCursor(Qt.ClosedHandCursor)
            else:
                self._drag_mode = "orbit"
                self.setCursor(Qt.ClosedHandCursor)
        elif event.button() in (Qt.RightButton, Qt.MiddleButton):
            self._drag_mode = "pan"
            self.setCursor(Qt.SizeAllCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_mode is None:
            return
        pos = event.position()
        dx = float(pos.x() - self._last_pos.x())
        dy = float(pos.y() - self._last_pos.y())
        self._last_pos = pos

        if self._drag_mode == "orbit":
            self.azim = (self.azim - dx * 0.42) % 360.0
            self.elev = max(-89.0, min(89.0, self.elev + dy * 0.36))
            self.update()
        elif self._drag_mode == "pan":
            _, _, right, up = compute_orbit_camera(self.azim, self.elev, self.distance, self.target)
            pan_scale = self.distance * 0.0014
            self.target -= right * (dx * pan_scale)
            self.target += up * (dy * pan_scale)
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag_mode = None
        self.unsetCursor()
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.set_camera_preset(42.0, 25.0, 1.92)
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event):
        self._cam_anim.stop()
        delta = event.angleDelta().y()
        if delta != 0:
            factor = math.pow(0.88, delta / 120.0)
            self.distance = max(0.32, min(9.5, self.distance * factor))
            self.update()
        event.accept()


# =============================================================================
# NON-BLOCKING DIRECTORY SCANNER & VIEWPORT-PRIORITY GPU THUMBNAIL PIPELINE
# =============================================================================

class DirectoryScannerThread(QThread):
    """Fast iterative os.scandir walker streaming discovered .stl files in batches."""
    batch_found = Signal(int, list)   # (session_id, list of dicts)
    scan_finished = Signal(int, int)  # (session_id, total_found)

    def __init__(self, root_folder: Path, recursive: bool, session_id: int, parent=None):
        super().__init__(parent)
        self.root_folder = root_folder
        self.recursive = recursive
        self.session_id = session_id
        self._abort = False

    def abort(self):
        self._abort = True

    def run(self):
        root_str = str(self.root_folder)
        stack = [root_str]
        batch = []
        total = 0
        last_emit = time.perf_counter()

        while stack and not self._abort:
            current_dir = stack.pop()
            try:
                with os.scandir(current_dir) as it:
                    subdirs = []
                    files = []
                    for entry in it:
                        if self._abort:
                            return
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                if self.recursive:
                                    subdirs.append(entry.path)
                            elif entry.is_file(follow_symlinks=False) and entry.name.lower().endswith(".stl"):
                                st = entry.stat(follow_symlinks=False)
                                rel_dir = os.path.relpath(current_dir, root_str)
                                if rel_dir == ".":
                                    rel_dir = ""
                                files.append({
                                    "path": Path(entry.path),
                                    "name": entry.name,
                                    "name_lower": entry.name.lower(),
                                    "rel_dir": rel_dir,
                                    "rel_lower": rel_dir.lower(),
                                    "file_size": st.st_size,
                                    "mtime_ns": st.st_mtime_ns,
                                })
                        except OSError:
                            continue
                    # Sort subdirectories in reverse so pop() visits alphabetically
                    if subdirs:
                        subdirs.sort(key=lambda s: s.lower(), reverse=True)
                        stack.extend(subdirs)
                    if files:
                        files.sort(key=lambda d: d["name_lower"])
                        batch.extend(files)
                        total += len(files)
                        now = time.perf_counter()
                        if len(batch) >= 80 or (now - last_emit) >= 0.045:
                            self.batch_found.emit(self.session_id, batch)
                            batch = []
                            last_emit = now
            except OSError:
                continue

        if not self._abort:
            if batch:
                self.batch_found.emit(self.session_id, batch)
            self.scan_finished.emit(self.session_id, total)


class ThumbnailPipeline(QThread):
    """
    Coordinates multi-core STL parsing + persistent disk cache + dedicated Offscreen OpenGL 3.3
    4x-MSAA studio thumbnail rendering, dynamically prioritizing visible gallery cards!
    """
    results_ready = Signal(int, list)   # (session_id, list of (row, QImage, size_mm, tris, err_str))
    queue_idle = Signal(int)

    def __init__(self, offscreen_surface: QOffscreenSurface, surface_format: QSurfaceFormat, parent=None):
        super().__init__(parent)
        self._surface = offscreen_surface
        self._format = surface_format
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)

        self._stopping = False
        self._session_id = 0
        self._pending_jobs: OrderedDict[int, dict] = OrderedDict()
        self._priority_rows: list[int] = []

    def stop_pipeline(self):
        with self._cond:
            self._stopping = True
            self._pending_jobs.clear()
            self._cond.notify_all()
        self.wait(3000)

    def reset_session(self, session_id: int):
        with self._cond:
            self._session_id = session_id
            self._pending_jobs.clear()
            self._priority_rows.clear()
            self._cond.notify_all()

    def enqueue_jobs(self, session_id: int, jobs: list):
        with self._cond:
            if session_id != self._session_id or self._stopping:
                return
            for job in jobs:
                self._pending_jobs[job["row"]] = job
            self._cond.notify_all()

    def set_visible_priority(self, rows: list):
        with self._cond:
            self._priority_rows = list(rows)
            self._cond.notify_all()

    def _pop_next_batch(self, max_count: int = 8):
        """Pop up to max_count jobs, picking currently visible viewport rows first."""
        out = []
        # First pull any priority visible rows
        for r in self._priority_rows:
            if len(out) >= max_count:
                break
            job = self._pending_jobs.pop(r, None)
            if job is not None:
                out.append(job)
        # Fill remaining slots in order
        while len(out) < max_count and self._pending_jobs:
            _, job = self._pending_jobs.popitem(last=False)
            out.append(job)
        return out

    @staticmethod
    def _cpu_prepare_job(job: dict):
        """Executed across worker threads: checks disk cache or loads & prepares STL geometry."""
        path: Path = job["path"]
        key = make_cache_key(str(path), job["file_size"], job["mtime_ns"])
        png_path = CACHE_DIR / f"{key}.png"
        meta_path = CACHE_DIR / f"{key}.json"

        if png_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                img = QImage(str(png_path), "PNG")
                if not img.isNull():
                    return {
                        "row": job["row"],
                        "cached_img": img,
                        "size_mm": tuple(meta["size_mm"]),
                        "triangles": int(meta["triangles"]),
                        "error": None,
                        "cache_paths": None,
                    }
            except Exception:
                pass

        try:
            tris = load_stl_fast(path)
            # Use crease-angle smooth normals for crisp studio thumbnails on <= 45k tris,
            # and ultra-fast flat normals on very heavy STLs so batch scanning stays blazing fast.
            use_smooth = len(tris) <= 45_000
            prep = PreparedMesh(tris, smooth=use_smooth, keep_fallback=False)
            sw_tris = tris if len(tris) <= 6500 else tris[np.linspace(0, len(tris) - 1, 6500, dtype=np.int32)]
            return {
                "row": job["row"],
                "cached_img": None,
                "prepared": prep,
                "sw_tris": sw_tris,
                "size_mm": prep.size_mm,
                "triangles": prep.triangles,
                "error": None,
                "cache_paths": (png_path, meta_path),
            }
        except Exception as exc:
            return {
                "row": job["row"],
                "cached_img": None,
                "prepared": None,
                "sw_tris": None,
                "size_mm": (0.0, 0.0, 0.0),
                "triangles": 0,
                "error": str(exc),
                "cache_paths": None,
            }

    @staticmethod
    def _write_cache_async(png_path: Path, meta_path: Path, img: QImage, size_mm: tuple, triangles: int):
        try:
            tmp_png = png_path.with_suffix(".tmp.png")
            if img.save(str(tmp_png), "PNG", 85):
                os.replace(str(tmp_png), str(png_path))
            meta_payload = json.dumps({"size_mm": list(size_mm), "triangles": triangles})
            meta_path.write_text(meta_payload, encoding="utf-8")
        except Exception:
            pass

    def run(self):
        # Initialize dedicated Offscreen OpenGL 3.3 context on this render thread
        gl_ctx = None
        gl_core = None
        msaa_fbo = None
        resolve_fbo = None
        gl_ok = False

        if self._surface is not None:
            try:
                gl_ctx = QOpenGLContext()
                gl_ctx.setFormat(self._format)
                if gl_ctx.create() and gl_ctx.makeCurrent(self._surface):
                    core = StudioGLCore()
                    if core.init_gl(gl_ctx):
                        fmt = QOpenGLFramebufferObjectFormat()
                        fmt.setSamples(4)
                        fmt.setAttachment(QOpenGLFramebufferObject.CombinedDepthStencil)
                        msaa_fbo = QOpenGLFramebufferObject(THUMB_WIDTH, THUMB_HEIGHT, fmt)
                        resolve_fbo = QOpenGLFramebufferObject(THUMB_WIDTH, THUMB_HEIGHT)
                        if msaa_fbo.isValid() and resolve_fbo.isValid():
                            gl_core = core
                            gl_ok = True
                    gl_ctx.doneCurrent()
            except Exception:
                gl_ok = False

        cpu_workers = max(2, min(4, (os.cpu_count() or 4)))
        executor = ThreadPoolExecutor(max_workers=cpu_workers)
        cache_writer = ThreadPoolExecutor(max_workers=2)
        thumb_color = QColor(MATERIALS[0][1])

        try:
            while True:
                with self._cond:
                    while not self._stopping and not self._pending_jobs:
                        self._cond.wait()
                    if self._stopping:
                        break
                    session = self._session_id
                    batch_jobs = self._pop_next_batch(max_count=cpu_workers * 3)

                if not batch_jobs:
                    continue

                futures = [executor.submit(self._cpu_prepare_job, jb) for jb in batch_jobs]
                ui_batch = []

                for fut in futures:
                    with self._lock:
                        if self._stopping or self._session_id != session:
                            break
                    item = fut.result()
                    if item["error"] is not None:
                        ui_batch.append((item["row"], QImage(), (0.0, 0.0, 0.0), 0, item["error"]))
                        continue

                    if item["cached_img"] is not None:
                        ui_batch.append((
                            item["row"], item["cached_img"], item["size_mm"], item["triangles"], ""
                        ))
                        continue

                    prep: PreparedMesh = item["prepared"]
                    rendered_img = None

                    if gl_ok and gl_ctx.makeCurrent(self._surface):
                        try:
                            f = gl_ctx.functions()
                            gl_core.upload_mesh(prep)
                            msaa_fbo.bind()
                            gl_core.draw_scene(
                                f=f,
                                width_px=THUMB_WIDTH,
                                height_px=THUMB_HEIGHT,
                                azim_deg=42.0,
                                elev_deg=25.0,
                                distance=1.86,
                                target=QVector3D(0.0, 0.0, 0.0),
                                base_color=thumb_color,
                                spec_strength=0.42,
                                shininess=46.0,
                                flat_shading=False,
                                wireframe=False,
                                show_grid=False,
                                draw_shadow_floor=True,
                                z_min_norm=prep.z_min_norm,
                                xy_half_norm=prep.xy_half_norm,
                                span_mm=prep.span_mm,
                            )
                            msaa_fbo.release()
                            rect = QRect(0, 0, THUMB_WIDTH, THUMB_HEIGHT)
                            QOpenGLFramebufferObject.blitFramebuffer(resolve_fbo, rect, msaa_fbo, rect)
                            rendered_img = resolve_fbo.toImage()
                        finally:
                            gl_ctx.doneCurrent()

                    if rendered_img is None or rendered_img.isNull():
                        rendered_img = render_software_preview(item["sw_tris"], THUMB_WIDTH, THUMB_HEIGHT)

                    if item["cache_paths"] is not None:
                        png_p, meta_p = item["cache_paths"]
                        cache_writer.submit(
                            self._write_cache_async,
                            png_p, meta_p, rendered_img.copy(), item["size_mm"], item["triangles"]
                        )

                    ui_batch.append((
                        item["row"], rendered_img, item["size_mm"], item["triangles"], ""
                    ))

                with self._lock:
                    valid_session = (not self._stopping and self._session_id == session)
                    queue_empty = (len(self._pending_jobs) == 0)

                if valid_session and ui_batch:
                    self.results_ready.emit(session, ui_batch)
                if valid_session and queue_empty:
                    self.queue_idle.emit(session)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
            cache_writer.shutdown(wait=False)


# =============================================================================
# VIRTUALIZED GALLERY MODEL, PROXY FILTER & MODERN CARD DELEGATE
# =============================================================================

ROLE_RECORD = Qt.UserRole + 1
ROLE_ROW = Qt.UserRole + 2


class GalleryListModel(QAbstractListModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.records: list[dict] = []
        self._path_to_row: dict[str, int] = {}

    def rowCount(self, parent=QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self.records)

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole):
        if not index.isValid():
            return None
        row = index.row()
        if row < 0 or row >= len(self.records):
            return None
        rec = self.records[row]
        if role == Qt.DisplayRole:
            return rec["name"]
        if role == Qt.ToolTipRole:
            dims = rec["size_mm"]
            tip = f"{rec['path']}\nDung lượng: {format_file_size(rec['file_size'])}"
            if rec["status"] == "ready":
                tip += (
                    f"\nKích thước: {dims[0]:.2f} × {dims[1]:.2f} × {dims[2]:.2f} mm"
                    f"\nTam giác: {rec['triangles']:,}"
                )
            elif rec["status"] == "error":
                tip += f"\nLỗi: {rec['error']}"
            pc = rec.get("print_count", 0)
            tip += f"\nTrạng thái in: Đã in {pc} lần" if pc > 0 else "\nTrạng thái in: Chưa in"
            return tip
        if role == ROLE_RECORD:
            return rec
        if role == ROLE_ROW:
            return row
        return None

    def clear_all(self):
        self.beginResetModel()
        self.records.clear()
        self._path_to_row.clear()
        self.endResetModel()

    def find_row_by_path(self, path: Path | str) -> int:
        return self._path_to_row.get(normalize_file_key(path), -1)

    def set_print_count(self, row: int, count: int) -> bool:
        if row < 0 or row >= len(self.records):
            return False
        count = max(0, int(count))
        if self.records[row].get("print_count", 0) == count:
            return False
        self.records[row]["print_count"] = count
        idx = self.index(row, 0)
        self.dataChanged.emit(idx, idx, [ROLE_RECORD, Qt.ToolTipRole])
        return True

    def reset_all_print_counts(self) -> list[str]:
        reset_keys: list[str] = []
        min_r = None
        max_r = None
        for row, rec in enumerate(self.records):
            if rec.get("print_count", 0) > 0:
                rec["print_count"] = 0
                reset_keys.append(normalize_file_key(rec["path"]))
                min_r = row if min_r is None else min(min_r, row)
                max_r = row if max_r is None else max(max_r, row)
        if min_r is not None:
            self.dataChanged.emit(
                self.index(min_r, 0),
                self.index(max_r, 0),
                [ROLE_RECORD, Qt.ToolTipRole],
            )
        return reset_keys

    def printed_file_count(self) -> int:
        return sum(1 for rec in self.records if rec.get("print_count", 0) > 0)

    def append_batch(self, items: list, print_counts: dict[str, int] | None = None) -> list:
        if not items:
            return []
        start = len(self.records)
        end = start + len(items) - 1
        self.beginInsertRows(QModelIndex(), start, end)
        jobs = []
        for offset, info in enumerate(items):
            row = start + offset
            norm_key = normalize_file_key(info["path"])
            p_count = int(print_counts.get(norm_key, 0)) if print_counts else 0
            rec = {
                "row": row,
                "path": info["path"],
                "name": info["name"],
                "name_lower": info["name_lower"],
                "rel_dir": info["rel_dir"],
                "rel_lower": info["rel_lower"],
                "file_size": info["file_size"],
                "mtime_ns": info["mtime_ns"],
                "status": "pending",
                "pixmap": None,
                "size_mm": (0.0, 0.0, 0.0),
                "triangles": 0,
                "error": "",
                "print_count": p_count,
            }
            self.records.append(rec)
            self._path_to_row[norm_key] = row
            jobs.append({
                "row": row,
                "path": info["path"],
                "file_size": info["file_size"],
                "mtime_ns": info["mtime_ns"],
            })
        self.endInsertRows()
        return jobs

    def apply_thumbnails(self, updates: list):
        min_r = None
        max_r = None
        for row, qimg, size_mm, tris, err in updates:
            if row < 0 or row >= len(self.records):
                continue
            rec = self.records[row]
            if err:
                rec["status"] = "error"
                rec["error"] = err
            else:
                pix = QPixmap.fromImage(qimg)
                rec["pixmap"] = pix
                rec["size_mm"] = size_mm
                rec["triangles"] = tris
                rec["status"] = "ready"
            min_r = row if min_r is None else min(min_r, row)
            max_r = row if max_r is None else max(max_r, row)

        if min_r is not None:
            self.dataChanged.emit(
                self.index(min_r, 0),
                self.index(max_r, 0),
                [ROLE_RECORD, Qt.ToolTipRole],
            )


class GalleryFilterProxyModel(QSortFilterProxyModel):
    SORT_NAME_ASC = 0
    SORT_NAME_DESC = 1
    SORT_SIZE_DESC = 2
    SORT_TRIS_DESC = 3
    SORT_FOLDER_ASC = 4
    SORT_PRINT_DESC = 5

    FILTER_ALL = 0
    FILTER_UNPRINTED = 1
    FILTER_PRINTED = 2

    def __init__(self, parent=None):
        super().__init__(parent)
        self._query = ""
        self._sort_mode = self.SORT_NAME_ASC
        self._print_filter = self.FILTER_ALL
        self.setDynamicSortFilter(True)

    def set_query(self, text: str):
        q = text.strip().lower()
        if q != self._query:
            self._query = q
            self.invalidateFilter()

    def set_print_filter(self, mode: int):
        if mode != self._print_filter:
            self._print_filter = mode
            self.invalidateFilter()

    def set_sort_mode(self, mode: int):
        if mode != self._sort_mode:
            self._sort_mode = mode
            self.invalidate()
            self.sort(0, Qt.AscendingOrder)

    def filterAcceptsRow(self, source_row: int, source_parent: QModelIndex) -> bool:
        src = self.sourceModel()
        if not isinstance(src, GalleryListModel):
            return True
        rec = src.records[source_row]
        if self._print_filter == self.FILTER_PRINTED and rec.get("print_count", 0) <= 0:
            return False
        if self._print_filter == self.FILTER_UNPRINTED and rec.get("print_count", 0) > 0:
            return False
        if not self._query:
            return True
        return (self._query in rec["name_lower"]) or (self._query in rec["rel_lower"])

    def lessThan(self, left: QModelIndex, right: QModelIndex) -> bool:
        src = self.sourceModel()
        a = src.records[left.row()]
        b = src.records[right.row()]
        m = self._sort_mode
        if m == self.SORT_NAME_ASC:
            return a["name_lower"] < b["name_lower"]
        if m == self.SORT_NAME_DESC:
            return a["name_lower"] > b["name_lower"]
        if m == self.SORT_SIZE_DESC:
            return a["file_size"] > b["file_size"]
        if m == self.SORT_TRIS_DESC:
            if a["triangles"] != b["triangles"]:
                return a["triangles"] > b["triangles"]
            return a["file_size"] > b["file_size"]
        if m == self.SORT_FOLDER_ASC:
            if a["rel_lower"] != b["rel_lower"]:
                return a["rel_lower"] < b["rel_lower"]
            return a["name_lower"] < b["name_lower"]
        if m == self.SORT_PRINT_DESC:
            pa = a.get("print_count", 0)
            pb = b.get("print_count", 0)
            if pa != pb:
                return pa > pb
            return a["name_lower"] < b["name_lower"]
        return a["name_lower"] < b["name_lower"]


class ModelCardDelegate(QStyledItemDelegate):
    """HiDPI QPainter delegate rendering sleek modern 3D studio cards at 60 FPS."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.card_width = 228
        self.card_height = 226
        self._font_name = QFont("Segoe UI", 9, QFont.DemiBold)
        self._font_meta = QFont("Segoe UI", 8)
        self._font_badge = QFont("Segoe UI", 7, QFont.DemiBold)

    def set_card_width(self, width: int):
        self.card_width = max(170, min(320, int(width)))
        self.card_height = int(round(self.card_width * 0.96))

    def sizeHint(self, option, index) -> QSize:
        return QSize(self.card_width + 10, self.card_height + 10)

    def paint(self, painter: QPainter, option, index: QModelIndex):
        rec = index.data(ROLE_RECORD)
        if not rec:
            return

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

        outer = QRectF(option.rect).adjusted(5, 5, -5, -5)
        is_selected = bool(option.state & QStyle.State_Selected)
        is_hover = bool(option.state & QStyle.State_MouseOver)

        # Card surface & border
        print_count = rec.get("print_count", 0)
        if is_selected:
            bg_col = QColor("#1e2d42")
            border_col = QColor("#38bdf8")
            border_w = 1.8
        elif is_hover:
            bg_col = QColor("#1c2636")
            border_col = QColor("#4e8fd9")
            border_w = 1.2
        elif print_count > 0:
            bg_col = QColor("#152329")
            border_col = QColor("#21634c")
            border_w = 1.2
        else:
            bg_col = QColor("#161e2a")
            border_col = QColor("#273447")
            border_w = 1.0

        card_path = QPainterPath()
        card_path.addRoundedRect(outer, 12, 12)
        painter.fillPath(card_path, bg_col)
        painter.setPen(QPen(border_col, border_w))
        painter.drawPath(card_path)

        # Thumbnail preview frame
        pad = 9.0
        thumb_h = max(92.0, outer.height() - 68.0)
        thumb_rect = QRectF(outer.left() + pad, outer.top() + pad, outer.width() - pad * 2, thumb_h)

        thumb_path = QPainterPath()
        thumb_path.addRoundedRect(thumb_rect, 8, 8)
        t_grad = QLinearGradient(thumb_rect.topLeft(), thumb_rect.bottomLeft())
        t_grad.setColorAt(0.0, QColor("#1c2636"))
        t_grad.setColorAt(1.0, QColor("#0e131b"))
        painter.fillPath(thumb_path, t_grad)

        status = rec["status"]
        pix: QPixmap = rec["pixmap"]

        if status == "ready" and pix is not None and not pix.isNull():
            painter.save()
            painter.setClipPath(thumb_path)
            pw, ph = pix.width(), pix.height()
            scale = min(thumb_rect.width() / max(pw, 1), thumb_rect.height() / max(ph, 1)) * 1.02
            dw, dh = pw * scale, ph * scale
            target_r = QRectF(
                thumb_rect.center().x() - dw * 0.5,
                thumb_rect.center().y() - dh * 0.5,
                dw, dh
            )
            painter.drawPixmap(target_r, pix, QRectF(0, 0, pw, ph))
            painter.restore()
        elif status == "error":
            painter.setFont(self._font_meta)
            painter.setPen(QColor("#f87171"))
            painter.drawText(thumb_rect, Qt.AlignCenter, "Lỗi đọc STL")
        else:
            painter.setFont(self._font_meta)
            painter.setPen(QColor("#647894"))
            painter.drawText(thumb_rect, Qt.AlignCenter, "Đang dựng 3D...")

        # Subtle inner border around thumbnail
        painter.setPen(QPen(QColor(255, 255, 255, 16), 1.0))
        painter.drawPath(thumb_path)

        # Top-left subfolder badge (when inside nested folders)
        painter.setFont(self._font_badge)
        fm_badge = QFontMetrics(self._font_badge)
        rel_dir = rec["rel_dir"]
        if rel_dir:
            folder_label = Path(rel_dir).name
            elided_folder = fm_badge.elidedText(folder_label, Qt.ElideMiddle, int(thumb_rect.width() * 0.52))
            bw = fm_badge.horizontalAdvance(elided_folder) + 12
            b_rect = QRectF(thumb_rect.left() + 6, thumb_rect.top() + 6, bw, 18)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(15, 23, 36, 195))
            painter.drawRoundedRect(b_rect, 5, 5)
            painter.setPen(QColor("#93c5fd"))
            painter.drawText(b_rect, Qt.AlignCenter, elided_folder)

        # Top-right triangle count badge
        if status == "ready" and rec["triangles"] > 0:
            tri_txt = format_tri_short(rec["triangles"])
            tw = fm_badge.horizontalAdvance(tri_txt) + 12
            t_rect = QRectF(thumb_rect.right() - tw - 6, thumb_rect.top() + 6, tw, 18)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(13, 20, 30, 195))
            painter.drawRoundedRect(t_rect, 5, 5)
            painter.setPen(QColor("#cbd5e1"))
            painter.drawText(t_rect, Qt.AlignCenter, tri_txt)

        # Bottom-left printed status badge
        if print_count > 0:
            p_txt = f"✓ Đã in ×{print_count}"
            pw_b = fm_badge.horizontalAdvance(p_txt) + 14
            p_rect = QRectF(thumb_rect.left() + 6, thumb_rect.bottom() - 25, pw_b, 19)
            painter.setPen(QPen(QColor(52, 211, 153, 185), 1.0))
            painter.setBrush(QColor(6, 78, 59, 225))
            painter.drawRoundedRect(p_rect, 5, 5)
            painter.setPen(QColor("#6ee7b7"))
            painter.drawText(p_rect, Qt.AlignCenter, p_txt)

        # Filename title
        text_left = outer.left() + pad
        text_w = outer.width() - pad * 2
        name_rect = QRectF(text_left, thumb_rect.bottom() + 7, text_w, 22)
        painter.setFont(self._font_name)
        fm_name = QFontMetrics(self._font_name)
        painter.setPen(QColor("#f1f5f9") if is_selected else QColor("#e2e8f0"))
        painter.drawText(
            name_rect,
            Qt.AlignLeft | Qt.AlignVCenter,
            fm_name.elidedText(rec["name"], Qt.ElideMiddle, int(text_w)),
        )

        # Secondary dimensions + size row
        meta_rect = QRectF(text_left, name_rect.bottom() + 1, text_w, 19)
        painter.setFont(self._font_meta)
        fm_meta = QFontMetrics(self._font_meta)
        if status == "ready":
            sx, sy, sz = rec["size_mm"]
            meta_str = f"{sx:.1f}×{sy:.1f}×{sz:.1f} mm  •  {format_file_size(rec['file_size'])}"
            painter.setPen(QColor("#8ba1bc"))
        elif status == "error":
            meta_str = f"File không hợp lệ  •  {format_file_size(rec['file_size'])}"
            painter.setPen(QColor("#fca5a5"))
        else:
            meta_str = f"{format_file_size(rec['file_size'])}  •  Đang chờ..."
            painter.setPen(QColor("#6d829e"))

        painter.drawText(
            meta_rect,
            Qt.AlignLeft | Qt.AlignVCenter,
            fm_meta.elidedText(meta_str, Qt.ElideRight, int(text_w)),
        )

        painter.restore()


# =============================================================================
# MAIN APPLICATION WINDOW
# =============================================================================

class MetricChip(QFrame):
    """Compact modern metric card for model inspector."""
    def __init__(self, label_text: str, value_text: str = "—", parent=None):
        super().__init__(parent)
        self.setObjectName("metricChip")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(11, 8, 11, 8)
        lay.setSpacing(2)
        self.lbl = QLabel(label_text)
        self.lbl.setObjectName("metricLabel")
        self.val = QLabel(value_text)
        self.val.setObjectName("metricValue")
        self.val.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.lbl)
        lay.addWidget(self.val)

    def set_value(self, text: str):
        self.val.setText(text)


def create_app_icon() -> QIcon:
    """Create a clean, minimal flat CAD geometric hexagon/cube icon for title bar & taskbar."""
    size = 64
    pix = QPixmap(size, size)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing, True)

    # Clean flat dark-slate rounded tile (no neon outline)
    bg = QPainterPath()
    bg.addRoundedRect(QRectF(4, 4, 56, 56), 12, 12)
    p.fillPath(bg, QColor("#1b2432"))

    # Minimal precision wireframe + subtle solid CAD cube
    cx, cy = 32.0, 32.0
    dx, dy = 15.0, 8.5
    h = 16.5

    top = QPolygonF([
        QPointF(cx, cy - h),
        QPointF(cx + dx, cy - h + dy),
        QPointF(cx, cy - h + 2 * dy),
        QPointF(cx - dx, cy - h + dy),
    ])
    left = QPolygonF([
        QPointF(cx - dx, cy - h + dy),
        QPointF(cx, cy - h + 2 * dy),
        QPointF(cx, cy + 2 * dy),
        QPointF(cx - dx, cy + dy),
    ])
    right = QPolygonF([
        QPointF(cx + dx, cy - h + dy),
        QPointF(cx, cy - h + 2 * dy),
        QPointF(cx, cy + 2 * dy),
        QPointF(cx + dx, cy + dy),
    ])

    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#e2e8f0"))
    p.drawPolygon(top)
    p.setBrush(QColor("#64748b"))
    p.drawPolygon(left)
    p.setBrush(QColor("#94a3b8"))
    p.drawPolygon(right)

    # Crisp thin geometric edges
    p.setPen(QPen(QColor("#1b2432"), 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)
    p.drawPolygon(top)
    p.drawPolygon(left)
    p.drawPolygon(right)
    p.end()
    return QIcon(pix)


def make_line_icon(kind: str, color: str = "#cbd5e1") -> QIcon:
    """Minimal 16x16 native-style thin-stroke vector icons (no emojis)."""
    pix = QPixmap(16, 16)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing, True)
    pen = QPen(QColor(color), 1.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)

    if kind == "folder":
        path = QPainterPath()
        path.moveTo(2.0, 4.5)
        path.lineTo(2.0, 12.5)
        path.lineTo(14.0, 12.5)
        path.lineTo(14.0, 5.5)
        path.lineTo(7.8, 5.5)
        path.lineTo(6.4, 3.8)
        path.lineTo(2.5, 3.8)
        path.closeSubpath()
        p.drawPath(path)
    elif kind == "bookmark":
        poly = QPolygonF([
            QPointF(4.0, 2.5),
            QPointF(12.0, 2.5),
            QPointF(12.0, 13.5),
            QPointF(8.0, 10.6),
            QPointF(4.0, 13.5),
        ])
        p.drawPolygon(poly)
    elif kind == "manage":
        p.drawLine(QPointF(2.5, 4.5), QPointF(13.5, 4.5))
        p.drawLine(QPointF(2.5, 8.0), QPointF(13.5, 8.0))
        p.drawLine(QPointF(2.5, 11.5), QPointF(13.5, 11.5))
        p.setBrush(QColor("#131c28"))
        p.drawEllipse(QPointF(5.5, 4.5), 1.6, 1.6)
        p.drawEllipse(QPointF(10.5, 8.0), 1.6, 1.6)
        p.drawEllipse(QPointF(6.5, 11.5), 1.6, 1.6)
    elif kind == "plus":
        p.drawLine(QPointF(8.0, 3.0), QPointF(8.0, 13.0))
        p.drawLine(QPointF(3.0, 8.0), QPointF(13.0, 8.0))

    p.end()
    return QIcon(pix)


def apply_windows_dark_titlebar(hwnd: int):
    """Sync native Windows 10/11 title bar & border color with the dark Studio theme (#0d1219)."""
    if not sys.platform.startswith("win") or not hwnd:
        return
    try:
        import ctypes
        dwmapi = ctypes.windll.dwmapi
        dwmapi.DwmSetWindowAttribute.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint
        ]
        dwmapi.DwmSetWindowAttribute.restype = ctypes.c_long

        # 1. Enable immersive dark mode (Windows 11 & Windows 10 1903+)
        dark = ctypes.c_int(1)
        for attr in (20, 19):
            dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(hwnd), attr, ctypes.byref(dark), ctypes.sizeof(dark)
            )

        # 2. Match exact caption background (#0d1219), text (#f8fafc), border (#222e3f) on Win 11
        def _bgr(r: int, g: int, b: int) -> ctypes.c_uint:
            return ctypes.c_uint((b << 16) | (g << 8) | r)

        caption_col = _bgr(0x0D, 0x12, 0x19)
        text_col = _bgr(0xF8, 0xFA, 0xFC)
        border_col = _bgr(0x22, 0x2E, 0x3F)

        dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(hwnd), 35, ctypes.byref(caption_col), ctypes.sizeof(caption_col))
        dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(hwnd), 36, ctypes.byref(text_col), ctypes.sizeof(text_col))
        dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(hwnd), 34, ctypes.byref(border_col), ctypes.sizeof(border_col))
    except Exception:
        pass


class PrintCountDialog(QDialog):
    """Sleek Dark Studio dialog for setting a model's print count."""
    def __init__(self, filename: str, current_count: int = 0, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Đặt số lần đã in")
        self.setFixedWidth(400)
        self.result_value = max(0, int(current_count))

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(12)

        hdr = QLabel("SỐ LẦN ĐÃ IN")
        hdr.setObjectName("sectionTitle")
        lay.addWidget(hdr)

        file_lbl = QLabel()
        file_lbl.setStyleSheet(
            "color:#e2e8f0; font-size:9.5pt; font-weight:600; "
            "background:#131a24; border:1px solid #222e3f; border-radius:8px; padding:7px 10px;"
        )
        file_lbl.setText(QFontMetrics(QFont("Segoe UI", 9, QFont.DemiBold)).elidedText(filename, Qt.ElideMiddle, 336))
        file_lbl.setToolTip(filename)
        lay.addWidget(file_lbl)

        # Custom dark stepper box (no ugly white native spinbox arrows)
        stepper_frame = QFrame()
        stepper_frame.setStyleSheet(
            "QFrame { background:#0f1620; border:1px solid #263549; border-radius:10px; }"
        )
        s_lay = QHBoxLayout(stepper_frame)
        s_lay.setContentsMargins(8, 8, 8, 8)
        s_lay.setSpacing(8)

        btn_minus = QPushButton("−")
        btn_minus.setFixedSize(42, 42)
        btn_minus.setCursor(Qt.PointingHandCursor)
        btn_minus.setStyleSheet(
            "QPushButton { background:#182231; border:1px solid #2b3c52; border-radius:8px; "
            "font-size:15pt; font-weight:700; color:#cbd5e1; padding:0; }"
            "QPushButton:hover { background:#233246; border:1px solid #38bdf8; color:#ffffff; }"
        )
        btn_minus.clicked.connect(lambda: self._step(-1))

        self.val_edit = QLineEdit(str(self.result_value if self.result_value > 0 else 1))
        self.val_edit.setAlignment(Qt.AlignCenter)
        self.val_edit.setValidator(QIntValidator(0, 9999, self))
        self.val_edit.setFixedHeight(42)
        self.val_edit.setStyleSheet(
            "QLineEdit { background:#0b1017; border:1px solid #28364a; border-radius:8px; "
            "font-size:16pt; font-weight:700; color:#f8fafc; padding:0 10px; }"
            "QLineEdit:focus { border:1px solid #38bdf8; background:#0e1520; }"
        )
        self.val_edit.returnPressed.connect(self._on_accept)

        btn_plus = QPushButton("+")
        btn_plus.setFixedSize(42, 42)
        btn_plus.setCursor(Qt.PointingHandCursor)
        btn_plus.setStyleSheet(
            "QPushButton { background:rgba(5,150,105,0.28); border:1px solid #34d399; border-radius:8px; "
            "font-size:15pt; font-weight:700; color:#6ee7b7; padding:0; }"
            "QPushButton:hover { background:rgba(16,185,129,0.45); color:#ffffff; }"
        )
        btn_plus.clicked.connect(lambda: self._step(1))

        s_lay.addWidget(btn_minus)
        s_lay.addWidget(self.val_edit, 1)
        s_lay.addWidget(btn_plus)
        lay.addWidget(stepper_frame)

        # Quick preset pills
        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        preset_lbl = QLabel("Chọn nhanh:")
        preset_lbl.setObjectName("muted")
        preset_row.addWidget(preset_lbl)
        for label, val in (("0 (Reset)", 0), ("1", 1), ("2", 2), ("5", 5), ("10", 10)):
            b = QPushButton(label)
            b.setObjectName("printResetBtn" if val == 0 else "miniBtn")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, v=val: self._set_val(v))
            preset_row.addWidget(b)
        preset_row.addStretch()
        lay.addLayout(preset_row)

        # Action buttons
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.addStretch()
        btn_cancel = QPushButton("Hủy")
        btn_cancel.setCursor(Qt.PointingHandCursor)
        btn_cancel.clicked.connect(self.reject)

        btn_ok = QPushButton("Lưu số lần in")
        btn_ok.setObjectName("primaryBtn")
        btn_ok.setCursor(Qt.PointingHandCursor)
        btn_ok.setDefault(True)
        btn_ok.clicked.connect(self._on_accept)

        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_ok)
        lay.addSpacing(4)
        lay.addLayout(btn_row)

    def showEvent(self, event):
        super().showEvent(event)
        apply_windows_dark_titlebar(int(self.winId()))
        self.val_edit.setFocus()
        self.val_edit.selectAll()

    def _current_int(self) -> int:
        txt = self.val_edit.text().strip()
        try:
            return max(0, min(9999, int(txt)))
        except ValueError:
            return 0

    def _set_val(self, v: int):
        v = max(0, min(9999, int(v)))
        self.val_edit.setText(str(v))
        self.val_edit.setFocus()
        self.val_edit.selectAll()

    def _step(self, delta: int):
        self._set_val(self._current_int() + delta)

    def _on_accept(self):
        self.result_value = self._current_int()
        self.accept()


class SaveLibraryDialog(QDialog):
    """Dark Studio dialog to save a folder path with a custom memorable name."""
    def __init__(self, initial_path: str = "", initial_name: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Lưu thư viện gợi nhớ")
        self.setMinimumWidth(480)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(10)

        lbl_name = QLabel("Tên gợi nhớ:")
        lbl_name.setObjectName("sectionTitle")
        self.name_edit = QLineEdit(initial_name)
        self.name_edit.setPlaceholderText("VD: Voron 2.4, Phụ kiện máy in, Gundam...")
        self.name_edit.selectAll()

        lbl_path = QLabel("Đường dẫn thư mục STL:")
        lbl_path.setObjectName("sectionTitle")
        p_row = QHBoxLayout()
        p_row.setSpacing(8)
        self.path_edit = QLineEdit(initial_path)
        self.path_edit.setPlaceholderText(r"VD: D:\3D Models\Voron")
        btn_pick = QPushButton("Chọn...")
        btn_pick.setCursor(Qt.PointingHandCursor)
        btn_pick.clicked.connect(self._pick_folder)
        p_row.addWidget(self.path_edit, 1)
        p_row.addWidget(btn_pick)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_cancel = QPushButton("Hủy")
        btn_cancel.setCursor(Qt.PointingHandCursor)
        btn_cancel.clicked.connect(self.reject)
        btn_ok = QPushButton("Lưu lại")
        btn_ok.setObjectName("primaryBtn")
        btn_ok.setCursor(Qt.PointingHandCursor)
        btn_ok.setDefault(True)
        btn_ok.clicked.connect(self._on_accept)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_ok)

        lay.addWidget(lbl_name)
        lay.addWidget(self.name_edit)
        lay.addWidget(lbl_path)
        lay.addLayout(p_row)
        lay.addSpacing(4)
        lay.addLayout(btn_row)

    def showEvent(self, event):
        super().showEvent(event)
        apply_windows_dark_titlebar(int(self.winId()))
        self.name_edit.setFocus()

    def _pick_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Chọn thư mục STL", self.path_edit.text().strip())
        if folder:
            self.path_edit.setText(folder)
            if not self.name_edit.text().strip():
                self.name_edit.setText(Path(folder).name)

    def _on_accept(self):
        name = self.name_edit.text().strip()
        raw_path = self.path_edit.text().strip().strip('"')
        if not name:
            QMessageBox.warning(self, "Thiếu tên gợi nhớ", "Vui lòng nhập tên gợi nhớ cho thư mục này.")
            self.name_edit.setFocus()
            return
        folder = Path(os.path.expandvars(raw_path)).expanduser() if raw_path else None
        if not folder or not folder.exists() or not folder.is_dir():
            QMessageBox.warning(self, "Đường dẫn không hợp lệ", "Thư mục không tồn tại. Vui lòng chọn lại.")
            self.path_edit.setFocus()
            return
        self.result_name = name
        self.result_path = str(folder)
        self.accept()


class ManageLibrariesDialog(QDialog):
    """Dark Studio manager with live search for renaming, deleting, adding, or opening saved libraries."""
    def __init__(self, libraries: list[dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Quản lý thư viện gợi nhớ")
        self.resize(650, 440)
        self.libraries = [dict(item) for item in libraries]
        self.selected_open_path = None
        self._folder_icon = make_line_icon("folder", "#93c5fd")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        search_row = QHBoxLayout()
        search_row.setSpacing(8)
        self.search_edit = QLineEdit()
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setPlaceholderText("Tìm nhanh theo tên gợi nhớ hoặc đường dẫn thư mục...")
        self.search_edit.textChanged.connect(self._reload_list)
        self.search_edit.returnPressed.connect(self._open_first_or_selected)

        self.match_lbl = QLabel("")
        self.match_lbl.setObjectName("muted")
        search_row.addWidget(self.search_edit, 1)
        search_row.addWidget(self.match_lbl)
        lay.addLayout(search_row)

        self.list_widget = QListWidget()
        self.list_widget.setObjectName("bookmarkList")
        self.list_widget.itemDoubleClicked.connect(self._open_selected)
        lay.addWidget(self.list_widget, 1)

        hint = QLabel("Nhấp đúp vào một mục (hoặc nhấn Enter khi tìm) để mở ngay thư mục đó.")
        hint.setObjectName("muted")
        lay.addWidget(hint)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_add = QPushButton("Thêm mới")
        btn_add.setIcon(make_line_icon("plus", "#cbd5e1"))
        btn_add.setCursor(Qt.PointingHandCursor)
        btn_add.clicked.connect(self._add_new)

        btn_rename = QPushButton("Sửa / Đổi tên")
        btn_rename.setCursor(Qt.PointingHandCursor)
        btn_rename.clicked.connect(self._rename_selected)

        btn_del = QPushButton("Xóa")
        btn_del.setObjectName("dangerBtn")
        btn_del.setCursor(Qt.PointingHandCursor)
        btn_del.clicked.connect(self._delete_selected)

        btn_row.addWidget(btn_add)
        btn_row.addWidget(btn_rename)
        btn_row.addWidget(btn_del)
        btn_row.addStretch()

        btn_open = QPushButton("Mở thư mục")
        btn_open.setObjectName("primaryBtn")
        btn_open.setCursor(Qt.PointingHandCursor)
        btn_open.clicked.connect(self._open_selected)

        btn_close = QPushButton("Đóng")
        btn_close.setCursor(Qt.PointingHandCursor)
        btn_close.clicked.connect(self.accept)

        btn_row.addWidget(btn_open)
        btn_row.addWidget(btn_close)
        lay.addLayout(btn_row)

        self._reload_list()

    def showEvent(self, event):
        super().showEvent(event)
        apply_windows_dark_titlebar(int(self.winId()))
        self.search_edit.setFocus()

    def _selected_source_index(self) -> int:
        cur_item = self.list_widget.currentItem()
        if cur_item is None:
            return -1
        idx = cur_item.data(Qt.UserRole)
        return int(idx) if idx is not None else -1

    def _reload_list(self):
        query = self.search_edit.text().strip().lower()
        self.list_widget.clear()
        shown = 0
        for idx, item in enumerate(self.libraries):
            if query and (query not in item["name"].lower() and query not in item["path"].lower()):
                continue
            w_item = QListWidgetItem(self._folder_icon, f"{item['name']}   —   {item['path']}")
            w_item.setToolTip(item["path"])
            w_item.setData(Qt.UserRole, idx)
            self.list_widget.addItem(w_item)
            shown += 1

        total = len(self.libraries)
        if query:
            self.match_lbl.setText(f"{shown} / {total} mục")
        else:
            self.match_lbl.setText(f"{total} mục")
        if shown > 0:
            self.list_widget.setCurrentRow(0)

    def _add_new(self):
        dlg = SaveLibraryDialog(parent=self)
        if dlg.exec() == QDialog.Accepted:
            norm_new = os.path.normcase(os.path.normpath(dlg.result_path))
            self.libraries = [
                x for x in self.libraries
                if os.path.normcase(os.path.normpath(x["path"])) != norm_new
            ]
            self.libraries.append({"name": dlg.result_name, "path": dlg.result_path})
            save_saved_libraries(self.libraries)
            self._reload_list()

    def _rename_selected(self):
        idx = self._selected_source_index()
        if idx < 0 or idx >= len(self.libraries):
            return
        cur = self.libraries[idx]
        dlg = SaveLibraryDialog(initial_path=cur["path"], initial_name=cur["name"], parent=self)
        dlg.setWindowTitle("Sửa thư viện gợi nhớ")
        if dlg.exec() == QDialog.Accepted:
            self.libraries[idx] = {"name": dlg.result_name, "path": dlg.result_path}
            save_saved_libraries(self.libraries)
            self._reload_list()

    def _delete_selected(self):
        idx = self._selected_source_index()
        if idx < 0 or idx >= len(self.libraries):
            return
        del self.libraries[idx]
        save_saved_libraries(self.libraries)
        self._reload_list()

    def _open_selected(self):
        idx = self._selected_source_index()
        if idx < 0 or idx >= len(self.libraries):
            return
        self.selected_open_path = self.libraries[idx]["path"]
        self.accept()

    def _open_first_or_selected(self):
        if self.list_widget.count() == 0:
            return
        if self.list_widget.currentItem() is None:
            self.list_widget.setCurrentRow(0)
        self._open_selected()


class STLGallery(QMainWindow):
    def __init__(self, gl_format: QSurfaceFormat):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1520, 930)
        self.setMinimumSize(1080, 680)

        self._gl_format = gl_format
        self._offscreen_surface = QOffscreenSurface()
        self._offscreen_surface.setFormat(gl_format)
        self._offscreen_surface.create()

        self._session_id = 0
        self._scanner: DirectoryScannerThread = None
        self._mesh_cache = MeshLRUCache(max_items=10, max_bytes=180 * 1024 * 1024)
        self._current_path: Path = None
        self._total_discovered = 0
        self._total_rendered = 0
        self._error_files: list[str] = []
        self._scan_done = True
        self._print_counts: dict[str, int] = load_print_history()

        self._thumb_pipeline = ThumbnailPipeline(self._offscreen_surface, gl_format, self)
        self._thumb_pipeline.results_ready.connect(self._on_thumbnails_ready)
        self._thumb_pipeline.queue_idle.connect(self._on_pipeline_idle)
        self._thumb_pipeline.start()

        self._vis_timer = QTimer(self)
        self._vis_timer.setSingleShot(True)
        self._vis_timer.setInterval(45)
        self._vis_timer.timeout.connect(self._push_visible_priority)

        self._build_ui()
        self._apply_style()

    def _build_ui(self):
        root = QWidget()
        main = QVBoxLayout(root)
        main.setContentsMargins(16, 14, 16, 10)
        main.setSpacing(10)

        # 1. Top Header Bar
        header = QFrame()
        header.setObjectName("topBar")
        header_lay = QVBoxLayout(header)
        header_lay.setContentsMargins(16, 12, 16, 12)
        header_lay.setSpacing(10)

        title_row = QHBoxLayout()
        brand_col = QVBoxLayout()
        brand_col.setSpacing(1)
        title_line = QHBoxLayout()
        title_line.setSpacing(10)
        title = QLabel(APP_NAME)
        title.setObjectName("appTitle")
        badge = QLabel("GPU MSAA • v2.0")
        badge.setObjectName("studioBadge")
        title_line.addWidget(title)
        title_line.addWidget(badge)
        title_line.addStretch()
        subtitle = QLabel("Duyệt hàng nghìn mô hình STL siêu mượt với bộ nhớ đệm thông minh & ánh sáng Studio sắc nét")
        subtitle.setObjectName("muted")
        brand_col.addLayout(title_line)
        brand_col.addWidget(subtitle)
        title_row.addLayout(brand_col, 1)

        self.count_label = QLabel("Chưa tải thư mục")
        self.count_label.setObjectName("countPill")
        title_row.addWidget(self.count_label, 0, Qt.AlignRight | Qt.AlignVCenter)
        header_lay.addLayout(title_row)

        # Path input row + Saved Library Bookmarks
        path_row = QHBoxLayout()
        path_row.setSpacing(8)

        self.btn_libraries = QPushButton("Thư viện ▾")
        self.btn_libraries.setIcon(make_line_icon("folder", "#93c5fd"))
        self.btn_libraries.setObjectName("libraryBtn")
        self.btn_libraries.setCursor(Qt.PointingHandCursor)
        self.btn_libraries.setToolTip("Mở danh sách các thư mục đã lưu theo tên gợi nhớ")
        self.btn_libraries.clicked.connect(self._show_libraries_menu)

        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText(r"Dán đường dẫn thư mục chứa STL (VD: D:\3D Models\Voron) rồi nhấn Enter...")
        self.path_edit.returnPressed.connect(self.load_folder)

        self.btn_save_lib = QPushButton("Lưu gợi nhớ")
        self.btn_save_lib.setIcon(make_line_icon("bookmark", "#e2e8f0"))
        self.btn_save_lib.setObjectName("bookmarkBtn")
        self.btn_save_lib.setCursor(Qt.PointingHandCursor)
        self.btn_save_lib.setToolTip("Lưu đường dẫn hiện tại kèm tên gợi nhớ để mở nhanh lần sau")
        self.btn_save_lib.clicked.connect(self._save_current_library)

        self.btn_browse = QPushButton("Chọn thư mục...")
        self.btn_browse.setCursor(Qt.PointingHandCursor)
        self.btn_browse.clicked.connect(self.browse_folder)

        self.btn_load = QPushButton("Tải thư viện")
        self.btn_load.setObjectName("primaryBtn")
        self.btn_load.setCursor(Qt.PointingHandCursor)
        self.btn_load.clicked.connect(self.load_folder)

        self.btn_cancel = QPushButton("Dừng")
        self.btn_cancel.setObjectName("dangerBtn")
        self.btn_cancel.setCursor(Qt.PointingHandCursor)
        self.btn_cancel.setVisible(False)
        self.btn_cancel.clicked.connect(self.cancel_loading)

        path_row.addWidget(self.btn_libraries)
        path_row.addWidget(self.path_edit, 1)
        path_row.addWidget(self.btn_save_lib)
        path_row.addWidget(self.btn_browse)
        path_row.addWidget(self.btn_load)
        path_row.addWidget(self.btn_cancel)
        header_lay.addLayout(path_row)
        self._refresh_libraries_button()

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(4)
        header_lay.addWidget(self.progress)

        main.addWidget(header)

        # 2. Main Splitter: Virtualized Gallery (Left) | 3D Studio Inspector (Right)
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        # --- LEFT: GALLERY PANEL ---
        gallery_card = QFrame()
        gallery_card.setObjectName("panelCard")
        g_lay = QVBoxLayout(gallery_card)
        g_lay.setContentsMargins(12, 12, 12, 10)
        g_lay.setSpacing(9)

        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)

        self.search_edit = QLineEdit()
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setPlaceholderText("Tìm nhanh theo tên file hoặc thư mục con...")
        self.search_edit.textChanged.connect(self._on_search_changed)

        self.sort_combo = QComboBox()
        self.sort_combo.addItems([
            "Sắp xếp: Tên (A → Z)",
            "Sắp xếp: Tên (Z → A)",
            "Sắp xếp: Dung lượng ↓",
            "Sắp xếp: Số tam giác ↓",
            "Sắp xếp: Thư mục con",
            "Sắp xếp: Số lần in ↓",
        ])
        self.sort_combo.currentIndexChanged.connect(self._on_sort_changed)

        self.recursive_check = QCheckBox("Thư mục con")
        self.recursive_check.setChecked(True)
        self.recursive_check.setToolTip("Quét đệ quy tất cả các thư mục con")

        filter_row.addWidget(self.search_edit, 1)
        filter_row.addWidget(self.sort_combo)
        filter_row.addWidget(self.recursive_check)
        g_lay.addLayout(filter_row)

        sub_bar = QHBoxLayout()
        sub_bar.setSpacing(6)
        self.gallery_section_lbl = QLabel("THƯ VIỆN MÔ HÌNH")
        self.gallery_section_lbl.setObjectName("sectionTitle")
        sub_bar.addWidget(self.gallery_section_lbl)

        self._print_filter_group = QButtonGroup(self)
        self._print_filter_group.setExclusive(True)
        self.btn_filter_all = QPushButton("Tất cả")
        self.btn_filter_unprinted = QPushButton("Chưa in")
        self.btn_filter_printed = QPushButton("Đã in")
        for btn_f, mode_id in (
            (self.btn_filter_all, GalleryFilterProxyModel.FILTER_ALL),
            (self.btn_filter_unprinted, GalleryFilterProxyModel.FILTER_UNPRINTED),
            (self.btn_filter_printed, GalleryFilterProxyModel.FILTER_PRINTED),
        ):
            btn_f.setObjectName("miniToggle")
            btn_f.setCheckable(True)
            btn_f.setCursor(Qt.PointingHandCursor)
            self._print_filter_group.addButton(btn_f, mode_id)
            sub_bar.addWidget(btn_f)
        self.btn_filter_all.setChecked(True)
        self._print_filter_group.idClicked.connect(self._on_print_filter_changed)

        sub_bar.addStretch()

        zoom_lbl = QLabel("Cỡ thẻ:")
        zoom_lbl.setObjectName("muted")
        self.card_slider = QSlider(Qt.Horizontal)
        self.card_slider.setRange(175, 300)
        self.card_slider.setValue(224)
        self.card_slider.setFixedWidth(105)
        self.card_slider.setToolTip("Điều chỉnh kích thước thẻ xem trước")
        self.card_slider.valueChanged.connect(self._on_card_size_changed)
        sub_bar.addWidget(zoom_lbl)
        sub_bar.addWidget(self.card_slider)
        g_lay.addLayout(sub_bar)

        # Virtualized QListView
        self.list_model = GalleryListModel(self)
        self.proxy_model = GalleryFilterProxyModel(self)
        self.proxy_model.setSourceModel(self.list_model)
        self.proxy_model.sort(0, Qt.AscendingOrder)

        self.card_delegate = ModelCardDelegate(self)
        self.card_delegate.set_card_width(self.card_slider.value())

        self.list_view = QListView()
        self.list_view.setObjectName("galleryList")
        self.list_view.setModel(self.proxy_model)
        self.list_view.setItemDelegate(self.card_delegate)
        self.list_view.setViewMode(QListView.IconMode)
        self.list_view.setResizeMode(QListView.Adjust)
        self.list_view.setMovement(QListView.Static)
        self.list_view.setWrapping(True)
        self.list_view.setUniformItemSizes(True)
        self.list_view.setVerticalScrollMode(QListView.ScrollPerPixel)
        self.list_view.verticalScrollBar().setSingleStep(22)
        self.list_view.setSpacing(2)
        self.list_view.setSelectionMode(QListView.SingleSelection)
        self.list_view.selectionModel().currentChanged.connect(self._on_selection_changed)
        self.list_view.clicked.connect(self._on_card_clicked)
        self.list_view.verticalScrollBar().valueChanged.connect(self._schedule_visible_priority)
        self.list_view.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list_view.customContextMenuRequested.connect(self._show_card_context_menu)

        g_lay.addWidget(self.list_view, 1)

        # Empty state label inside gallery panel
        self.empty_gallery_lbl = QLabel(
            "Chưa có mô hình nào hiển thị.\nHãy chọn thư mục chứa file .STL ở thanh phía trên để bắt đầu."
        )
        self.empty_gallery_lbl.setAlignment(Qt.AlignCenter)
        self.empty_gallery_lbl.setObjectName("emptyHint")
        self.empty_gallery_lbl.setVisible(True)
        g_lay.addWidget(self.empty_gallery_lbl)
        self.list_view.setVisible(False)

        # --- RIGHT: 3D STUDIO VIEWER PANEL ---
        viewer_card = QFrame()
        viewer_card.setObjectName("panelCard")
        v_lay = QVBoxLayout(viewer_card)
        v_lay.setContentsMargins(14, 12, 14, 12)
        v_lay.setSpacing(9)

        # Model header + quick file actions
        v_head = QHBoxLayout()
        v_head.setSpacing(8)
        title_stack = QVBoxLayout()
        title_stack.setSpacing(1)
        self.model_title = QLabel("Chưa chọn mô hình")
        self.model_title.setObjectName("viewerTitle")
        self.model_subpath = QLabel("Chọn một thẻ bên trái để xoay và kiểm tra chi tiết 3D")
        self.model_subpath.setObjectName("muted")
        title_stack.addWidget(self.model_title)
        title_stack.addWidget(self.model_subpath)
        v_head.addLayout(title_stack, 1)

        self.btn_orca = QPushButton("Mở OrcaSlicer")
        self.btn_orca.setObjectName("orcaBtn")
        self.btn_orca.setCursor(Qt.PointingHandCursor)
        self.btn_orca.setEnabled(False)
        self.btn_orca.setToolTip("Đẩy file STL đang xem sang phần mềm OrcaSlicer (Chuột phải để đổi đường dẫn .exe)")
        self.btn_orca.clicked.connect(self._send_to_orcaslicer)
        self.btn_orca.setContextMenuPolicy(Qt.CustomContextMenu)
        self.btn_orca.customContextMenuRequested.connect(lambda _pos: self._configure_orcaslicer_path())

        self.btn_open_dir = QPushButton("Mở vị trí")
        self.btn_open_dir.setObjectName("toolBtn")
        self.btn_open_dir.setCursor(Qt.PointingHandCursor)
        self.btn_open_dir.setEnabled(False)
        self.btn_open_dir.setToolTip("Mở Windows Explorer và trỏ tới file STL đang chọn")
        self.btn_open_dir.clicked.connect(self._open_in_explorer)

        self.btn_copy_path = QPushButton("Chép đường dẫn")
        self.btn_copy_path.setObjectName("toolBtn")
        self.btn_copy_path.setCursor(Qt.PointingHandCursor)
        self.btn_copy_path.setEnabled(False)
        self.btn_copy_path.clicked.connect(self._copy_current_path)

        self.btn_save_png = QPushButton("Chụp PNG 2K")
        self.btn_save_png.setObjectName("toolBtn")
        self.btn_save_png.setCursor(Qt.PointingHandCursor)
        self.btn_save_png.setEnabled(False)
        self.btn_save_png.setToolTip("Xuất ảnh kết xuất 3D độ phân giải cao 1920×1440")
        self.btn_save_png.clicked.connect(self._export_png_dialog)

        v_head.addWidget(self.btn_orca)
        v_head.addWidget(self.btn_open_dir)
        v_head.addWidget(self.btn_copy_path)
        v_head.addWidget(self.btn_save_png)
        v_lay.addLayout(v_head)

        # Studio Controls Toolbar (Camera Angles | Shading Modes | Material Swatches)
        ctrl_frame = QFrame()
        ctrl_frame.setObjectName("viewerToolbar")
        ctrl_lay = QHBoxLayout(ctrl_frame)
        ctrl_lay.setContentsMargins(8, 6, 8, 6)
        ctrl_lay.setSpacing(5)

        cam_presets = [
            ("Iso", 42.0, 25.0),
            ("Trước", -90.0, 0.0),
            ("Phải", 0.0, 0.0),
            ("Trên", -90.0, 89.0),
            ("Đặt lại", 42.0, 25.0),
        ]
        for label, az, el in cam_presets:
            b = QPushButton(label)
            b.setObjectName("miniBtn")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, a=az, e=el: self.viewport.set_camera_preset(a, e, 1.92))
            ctrl_lay.addWidget(b)

        sep1 = QFrame()
        sep1.setFrameShape(QFrame.VLine)
        sep1.setObjectName("toolbarSep")
        ctrl_lay.addWidget(sep1)

        self.btn_smooth = QPushButton("Mượt")
        self.btn_smooth.setObjectName("miniToggle")
        self.btn_smooth.setCheckable(True)
        self.btn_smooth.setChecked(True)
        self.btn_smooth.setCursor(Qt.PointingHandCursor)
        self.btn_smooth.setToolTip("Đổ bóng mượt tự động giữ cạnh sắc CAD (Auto-Smooth 38°)")
        self.btn_smooth.clicked.connect(lambda: self._set_flat_mode(False))

        self.btn_flat = QPushButton("Phẳng")
        self.btn_flat.setObjectName("miniToggle")
        self.btn_flat.setCheckable(True)
        self.btn_flat.setCursor(Qt.PointingHandCursor)
        self.btn_flat.setToolTip("Hiển thị từng mặt tam giác phẳng nguyên bản của STL")
        self.btn_flat.clicked.connect(lambda: self._set_flat_mode(True))

        self.btn_wire = QPushButton("Lưới cạnh")
        self.btn_wire.setObjectName("miniToggle")
        self.btn_wire.setCheckable(True)
        self.btn_wire.setCursor(Qt.PointingHandCursor)
        self.btn_wire.setToolTip("Bật/tắt đường viền lưới tam giác khử răng cưa")
        self.btn_wire.toggled.connect(self._on_wire_toggled)

        self.btn_grid = QPushButton("Sàn lưới")
        self.btn_grid.setObjectName("miniToggle")
        self.btn_grid.setCheckable(True)
        self.btn_grid.setChecked(True)
        self.btn_grid.setCursor(Qt.PointingHandCursor)
        self.btn_grid.setToolTip("Bật/tắt mặt phẳng bàn in chia vạch milimet")
        self.btn_grid.toggled.connect(self._on_grid_toggled)

        self.btn_spin = QPushButton("Tự xoay")
        self.btn_spin.setObjectName("miniToggle")
        self.btn_spin.setCheckable(True)
        self.btn_spin.setCursor(Qt.PointingHandCursor)
        self.btn_spin.toggled.connect(self._on_spin_toggled)

        ctrl_lay.addWidget(self.btn_smooth)
        ctrl_lay.addWidget(self.btn_flat)
        ctrl_lay.addWidget(self.btn_wire)
        ctrl_lay.addWidget(self.btn_grid)
        ctrl_lay.addWidget(self.btn_spin)

        ctrl_lay.addStretch()

        # Material color swatches
        self._swatch_buttons = []
        for idx, (m_name, m_hex, _, _) in enumerate(MATERIALS):
            sw = QToolButton()
            sw.setFixedSize(20, 20)
            sw.setCursor(Qt.PointingHandCursor)
            sw.setToolTip(f"Vật liệu: {m_name}")
            sw.setCheckable(True)
            sw.setChecked(idx == 0)
            sw.clicked.connect(lambda _=False, i=idx: self._select_material(i))
            self._swatch_buttons.append((sw, m_hex))
            ctrl_lay.addWidget(sw)
        self._refresh_swatch_styles(0)

        v_lay.addWidget(ctrl_frame)

        # OpenGL 3D Studio Viewport
        self.viewport = StudioGLViewport(self)
        v_lay.addWidget(self.viewport, 1)

        # Print Tracking Bar (Mark Printed / Count / Reset)
        print_bar = QFrame()
        print_bar.setObjectName("printBar")
        p_lay = QHBoxLayout(print_bar)
        p_lay.setContentsMargins(10, 7, 10, 7)
        p_lay.setSpacing(7)

        p_lbl = QLabel("TRẠNG THÁI IN:")
        p_lbl.setObjectName("metricLabel")
        self.print_status_pill = QLabel("Chưa chọn file")
        self.print_status_pill.setObjectName("printPillIdle")

        self.btn_print_inc = QPushButton("+1 Đã in")
        self.btn_print_inc.setObjectName("printIncBtn")
        self.btn_print_inc.setCursor(Qt.PointingHandCursor)
        self.btn_print_inc.setEnabled(False)
        self.btn_print_inc.setToolTip("Đánh dấu đã in thêm 1 lần cho file đang xem")
        self.btn_print_inc.clicked.connect(lambda: self._adjust_current_print_count(1))

        self.btn_print_dec = QPushButton("-1")
        self.btn_print_dec.setObjectName("miniBtn")
        self.btn_print_dec.setCursor(Qt.PointingHandCursor)
        self.btn_print_dec.setEnabled(False)
        self.btn_print_dec.setToolTip("Giảm số lần đã in đi 1")
        self.btn_print_dec.clicked.connect(lambda: self._adjust_current_print_count(-1))

        self.btn_print_set = QPushButton("Đặt số lần in")
        self.btn_print_set.setObjectName("miniBtn")
        self.btn_print_set.setCursor(Qt.PointingHandCursor)
        self.btn_print_set.setEnabled(False)
        self.btn_print_set.setToolTip("Nhập trực tiếp số lần đã in cho file đang chọn")
        self.btn_print_set.clicked.connect(self._prompt_current_print_count)

        self.btn_print_reset = QPushButton("Reset")
        self.btn_print_reset.setObjectName("printResetBtn")
        self.btn_print_reset.setCursor(Qt.PointingHandCursor)
        self.btn_print_reset.setEnabled(False)
        self.btn_print_reset.setToolTip("Đưa số lần in của file này về 0 (Chưa in)")
        self.btn_print_reset.clicked.connect(self._reset_current_print_count)

        p_lay.addWidget(p_lbl)
        p_lay.addWidget(self.print_status_pill)
        p_lay.addStretch()
        p_lay.addWidget(self.btn_print_inc)
        p_lay.addWidget(self.btn_print_dec)
        p_lay.addWidget(self.btn_print_set)
        p_lay.addWidget(self.btn_print_reset)
        v_lay.addWidget(print_bar)

        # Bottom Metric Chips + Mouse Hint
        metrics_row = QHBoxLayout()
        metrics_row.setSpacing(8)
        self.chip_dims = MetricChip("KÍCH THƯỚC (X × Y × Z)", "—")
        self.chip_tris = MetricChip("SỐ TAM GIÁC", "—")
        self.chip_size = MetricChip("DUNG LƯỢNG FILE", "—")
        metrics_row.addWidget(self.chip_dims, 2)
        metrics_row.addWidget(self.chip_tris, 1)
        metrics_row.addWidget(self.chip_size, 1)
        v_lay.addLayout(metrics_row)

        hint = QLabel(
            "Chuột trái: Xoay 3D  •  Chuột phải / Shift+Kéo: Di chuyển (Pan)  •  Con lăn: Thu phóng  •  Nhấp đúp: Đặt lại góc nhìn"
        )
        hint.setObjectName("hintBar")
        v_lay.addWidget(hint)

        splitter.addWidget(gallery_card)
        splitter.addWidget(viewer_card)
        splitter.setSizes([790, 690])
        main.addWidget(splitter, 1)

        self.setCentralWidget(root)
        status = QStatusBar()
        self.setStatusBar(status)
        self.statusBar().showMessage("Sẵn sàng  •  Bộ dựng OpenGL 3.3 Studio MSAA + Cache Thumbnail thông minh")

    def _refresh_swatch_styles(self, active_idx: int):
        for i, (btn, hex_col) in enumerate(self._swatch_buttons):
            btn.blockSignals(True)
            btn.setChecked(i == active_idx)
            btn.blockSignals(False)
            ring = "2px solid #f8fafc" if i == active_idx else "1px solid #334155"
            btn.setStyleSheet(
                f"QToolButton {{ background:{hex_col}; border:{ring}; border-radius:10px; }}"
                f"QToolButton:hover {{ border:2px solid #93c5fd; }}"
            )

    def _apply_style(self):
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background: #0d1219;
                color: #e6edf7;
                font-family: 'Segoe UI';
                font-size: 9.5pt;
            }
            QFrame#topBar, QFrame#panelCard {
                background: #131a24;
                border: 1px solid #222e3f;
                border-radius: 13px;
            }
            QFrame#viewerToolbar {
                background: #0f151e;
                border: 1px solid #1f2b3c;
                border-radius: 9px;
            }
            QFrame#toolbarSep {
                color: #263449;
                background: #263449;
                max-width: 1px;
                margin: 2px 3px;
            }
            QLabel {
                background: transparent;
            }
            QLabel#appTitle {
                font-size: 18pt;
                font-weight: 700;
                color: #f8fafc;
            }
            QLabel#studioBadge {
                font-size: 7.5pt;
                font-weight: 700;
                color: #38bdf8;
                background: rgba(56, 189, 248, 0.13);
                border: 1px solid rgba(56, 189, 248, 0.32);
                border-radius: 6px;
                padding: 3px 8px;
            }
            QLabel#viewerTitle {
                font-size: 13pt;
                font-weight: 700;
                color: #f1f5f9;
            }
            QLabel#sectionTitle {
                font-size: 8.5pt;
                font-weight: 700;
                letter-spacing: 0.6px;
                color: #7dd3fc;
            }
            QLabel#muted {
                color: #8b9eb7;
                font-size: 8.8pt;
            }
            QLabel#emptyHint {
                color: #7488a3;
                font-size: 10pt;
                padding: 48px 20px;
            }
            QLabel#hintBar {
                color: #7c90aa;
                font-size: 8.4pt;
                padding-top: 1px;
            }
            QLabel#countPill {
                color: #bae6fd;
                font-weight: 600;
                padding: 7px 14px;
                background: #182434;
                border: 1px solid #293c54;
                border-radius: 9px;
            }
            QLineEdit {
                background: #0e141d;
                border: 1px solid #28364a;
                border-radius: 8px;
                padding: 8px 12px;
                color: #f1f5f9;
                selection-background-color: #0284c7;
            }
            QLineEdit:focus {
                border: 1px solid #38bdf8;
                background: #101823;
            }
            QComboBox {
                background: #0e141d;
                border: 1px solid #28364a;
                border-radius: 8px;
                padding: 7px 11px;
                color: #dce6f4;
                min-width: 165px;
            }
            QComboBox:hover {
                border: 1px solid #3b82f6;
            }
            QComboBox::drop-down {
                border: none;
                width: 22px;
            }
            QComboBox QAbstractItemView {
                background: #16202e;
                border: 1px solid #2f4259;
                selection-background-color: #0284c7;
                color: #f1f5f9;
            }
            QPushButton {
                background: #1b2534;
                border: 1px solid #2c3c52;
                border-radius: 8px;
                padding: 8px 14px;
                font-weight: 600;
                color: #e2e8f0;
            }
            QPushButton:hover {
                background: #243246;
                border: 1px solid #3f5775;
            }
            QPushButton:disabled {
                color: #55667d;
                background: #141c27;
                border: 1px solid #1e2938;
            }
            QPushButton#primaryBtn {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0284c7, stop:1 #2563eb);
                border: 1px solid #38bdf8;
                color: #ffffff;
                padding: 8px 18px;
            }
            QPushButton#primaryBtn:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0ea5e9, stop:1 #3b82f6);
            }
            QPushButton#dangerBtn {
                background: #3b1c24;
                border: 1px solid #7f1d1d;
                color: #fca5a5;
            }
            QPushButton#dangerBtn:hover {
                background: #4c222d;
            }
            QPushButton#toolBtn {
                padding: 6px 11px;
                font-size: 8.8pt;
                border-radius: 7px;
            }
            QPushButton#libraryBtn {
                background: #172436;
                border: 1px solid #2c4361;
                color: #bae6fd;
                padding: 8px 13px;
                font-weight: 700;
            }
            QPushButton#libraryBtn:hover {
                background: #1f3149;
                border: 1px solid #38bdf8;
                color: #f0f9ff;
            }
            QPushButton#bookmarkBtn {
                background: #1b2534;
                border: 1px solid #2c3c52;
                color: #e2e8f0;
                padding: 8px 12px;
            }
            QPushButton#bookmarkBtn:hover {
                background: #243246;
                border: 1px solid #3f5775;
                color: #f8fafc;
            }
            QMenu {
                background: #131c28;
                border: 1px solid #2b3d54;
                border-radius: 10px;
                padding: 6px;
                color: #e6edf7;
            }
            QMenu::item {
                padding: 8px 16px;
                border-radius: 6px;
            }
            QMenu::item:selected {
                background: #1e324a;
                color: #7dd3fc;
            }
            QMenu::item:disabled {
                color: #6b7f99;
            }
            QMenu::separator {
                height: 1px;
                background: #233144;
                margin: 5px 8px;
            }
            QListWidget#bookmarkList {
                background: #0f1620;
                border: 1px solid #243347;
                border-radius: 9px;
                padding: 5px;
                outline: 0;
            }
            QListWidget#bookmarkList::item {
                padding: 9px 10px;
                border-radius: 6px;
                color: #e2e8f0;
            }
            QListWidget#bookmarkList::item:selected {
                background: #1e334d;
                color: #7dd3fc;
            }
            QListWidget#bookmarkList::item:hover {
                background: #182638;
            }
            QPushButton#orcaBtn {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #059669, stop:1 #0d9488);
                border: 1px solid #34d399;
                color: #ffffff;
                padding: 6px 12px;
                font-size: 8.8pt;
                font-weight: 700;
                border-radius: 7px;
            }
            QPushButton#orcaBtn:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #10b981, stop:1 #14b8a6);
            }
            QPushButton#orcaBtn:disabled {
                background: #141c27;
                border: 1px solid #1e2938;
                color: #55667d;
            }
            QPushButton#miniBtn, QPushButton#miniToggle {
                background: #172130;
                border: 1px solid #263549;
                border-radius: 6px;
                padding: 4px 9px;
                font-size: 8.5pt;
                font-weight: 600;
                color: #cbd5e1;
            }
            QPushButton#miniBtn:hover, QPushButton#miniToggle:hover {
                background: #213044;
                border: 1px solid #3b82f6;
            }
            QPushButton#miniToggle:checked {
                background: rgba(14, 165, 233, 0.22);
                border: 1px solid #38bdf8;
                color: #f0f9ff;
            }
            QCheckBox {
                color: #cbd5e1;
                spacing: 6px;
            }
            QListView#galleryList {
                background: transparent;
                border: none;
                outline: 0;
            }
            QScrollBar:vertical {
                background: transparent;
                width: 9px;
                margin: 2px 1px;
            }
            QScrollBar::handle:vertical {
                background: #2a394e;
                min-height: 32px;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical:hover {
                background: #3d5473;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QSlider::groove:horizontal {
                height: 4px;
                background: #243245;
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #38bdf8;
                width: 14px;
                height: 14px;
                margin: -5px 0;
                border-radius: 7px;
            }
            QFrame#metricChip {
                background: #0f1620;
                border: 1px solid #1f2c3e;
                border-radius: 9px;
            }
            QFrame#printBar {
                background: #0f1620;
                border: 1px solid #1f2c3e;
                border-radius: 9px;
            }
            QLabel#printPillIdle {
                color: #94a3b8;
                background: #172130;
                border: 1px solid #27364a;
                border-radius: 6px;
                padding: 3px 10px;
                font-size: 8.6pt;
                font-weight: 600;
            }
            QLabel#printPillDone {
                color: #6ee7b7;
                background: rgba(6, 78, 59, 0.72);
                border: 1px solid rgba(52, 211, 153, 0.6);
                border-radius: 6px;
                padding: 3px 10px;
                font-size: 8.6pt;
                font-weight: 700;
            }
            QPushButton#printIncBtn {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #059669, stop:1 #10b981);
                border: 1px solid #34d399;
                color: #ffffff;
                padding: 4px 12px;
                font-size: 8.5pt;
                font-weight: 700;
                border-radius: 6px;
            }
            QPushButton#printIncBtn:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #10b981, stop:1 #34d399);
            }
            QPushButton#printIncBtn:disabled {
                background: #141c27;
                border: 1px solid #1e2938;
                color: #55667d;
            }
            QPushButton#printResetBtn {
                background: #2f1820;
                border: 1px solid #6b2131;
                color: #fca5a5;
                padding: 4px 10px;
                font-size: 8.5pt;
                font-weight: 600;
                border-radius: 6px;
            }
            QPushButton#printResetBtn:hover {
                background: #421f2b;
                border: 1px solid #f87171;
                color: #fecaca;
            }
            QPushButton#printResetBtn:disabled {
                background: #141c27;
                border: 1px solid #1e2938;
                color: #55667d;
            }
            QLabel#metricLabel {
                font-size: 7.5pt;
                font-weight: 700;
                color: #6f85a1;
                letter-spacing: 0.4px;
            }
            QLabel#metricValue {
                font-size: 9.8pt;
                font-weight: 700;
                color: #e2ecf8;
            }
            QSplitter::handle {
                background: transparent;
                width: 8px;
            }
            QProgressBar {
                background: #1b2636;
                border: none;
                border-radius: 2px;
            }
            QProgressBar::chunk {
                background: #38bdf8;
                border-radius: 2px;
            }
            QStatusBar {
                background: #0d1219;
                color: #7e93ad;
                font-size: 8.8pt;
            }
            QToolTip {
                background: #16202e;
                color: #e6edf7;
                border: 1px solid #2f4259;
                border-radius: 6px;
                padding: 5px 9px;
                font-size: 8.8pt;
            }
        """)

    # =========================================================================
    # VIEWER CONTROLS
    # =========================================================================

    def _set_flat_mode(self, flat: bool):
        self.btn_flat.setChecked(flat)
        self.btn_smooth.setChecked(not flat)
        self.viewport.flat_shading = flat
        self.viewport.update()

    def _on_wire_toggled(self, checked: bool):
        self.viewport.wireframe = checked
        self.viewport.update()

    def _on_grid_toggled(self, checked: bool):
        self.viewport.show_grid = checked
        self.viewport.update()

    def _on_spin_toggled(self, checked: bool):
        self.viewport.set_auto_rotate(checked)

    def _select_material(self, index: int):
        self._refresh_swatch_styles(index)
        self.viewport.set_material(index)

    def _on_card_size_changed(self, width: int):
        self.card_delegate.set_card_width(width)
        self.list_view.doItemsLayout()
        self._schedule_visible_priority()

    def _on_search_changed(self, text: str):
        self.proxy_model.set_query(text)
        self._update_gallery_visibility()
        self._schedule_visible_priority()

    def _on_sort_changed(self, idx: int):
        self.proxy_model.set_sort_mode(idx)
        self._schedule_visible_priority()

    def _on_print_filter_changed(self, mode_id: int):
        self.proxy_model.set_print_filter(mode_id)
        self._update_gallery_visibility()
        self._schedule_visible_priority()

    # =========================================================================
    # PRINT TRACKING (MARK PRINTED / COUNT / RESET)
    # =========================================================================

    def _get_print_count(self, path: Path | None) -> int:
        if path is None:
            return 0
        return int(self._print_counts.get(normalize_file_key(path), 0))

    def _set_file_print_count(self, path: Path, new_count: int):
        new_count = max(0, int(new_count))
        key = normalize_file_key(path)
        old_count = int(self._print_counts.get(key, 0))
        if new_count == old_count:
            return
        if new_count > 0:
            self._print_counts[key] = new_count
        else:
            self._print_counts.pop(key, None)
        save_print_history(self._print_counts)

        row = self.list_model.find_row_by_path(path)
        if row >= 0:
            self.list_model.set_print_count(row, new_count)

        if self._current_path is not None and normalize_file_key(self._current_path) == key:
            self._refresh_print_bar()

        self._update_gallery_visibility()
        if new_count == 0:
            self.statusBar().showMessage(f"Đã reset trạng thái in của: {path.name}")
        else:
            self.statusBar().showMessage(f"Đã đánh dấu in {new_count} lần: {path.name}")

    def _refresh_print_bar(self):
        has_file = self._current_path is not None
        count = self._get_print_count(self._current_path)
        self.btn_print_inc.setEnabled(has_file)
        self.btn_print_set.setEnabled(has_file)
        self.btn_print_dec.setEnabled(has_file and count > 0)
        self.btn_print_reset.setEnabled(has_file and count > 0)

        if not has_file:
            self.print_status_pill.setText("Chưa chọn file")
            self.print_status_pill.setObjectName("printPillIdle")
        elif count > 0:
            self.print_status_pill.setText(f"✓ Đã in: {count} lần")
            self.print_status_pill.setObjectName("printPillDone")
        else:
            self.print_status_pill.setText("Chưa in")
            self.print_status_pill.setObjectName("printPillIdle")

        self.print_status_pill.style().unpolish(self.print_status_pill)
        self.print_status_pill.style().polish(self.print_status_pill)

    def _adjust_current_print_count(self, delta: int):
        if self._current_path is None:
            return
        cur = self._get_print_count(self._current_path)
        self._set_file_print_count(self._current_path, max(0, cur + delta))

    def _prompt_print_count_for_path(self, path: Path):
        cur = self._get_print_count(path)
        dlg = PrintCountDialog(path.name, current_count=cur, parent=self)
        if dlg.exec() == QDialog.Accepted:
            self._set_file_print_count(path, dlg.result_value)

    def _prompt_current_print_count(self):
        if self._current_path is not None:
            self._prompt_print_count_for_path(self._current_path)

    def _reset_current_print_count(self):
        if self._current_path is not None:
            self._set_file_print_count(self._current_path, 0)

    def _reset_all_folder_print_counts(self):
        printed_total = self.list_model.printed_file_count()
        if printed_total <= 0:
            return
        reply = QMessageBox.question(
            self,
            "Reset tất cả lượt in",
            f"Bạn có chắc muốn reset trạng thái in của toàn bộ {printed_total:,} file đã in trong thư mục đang mở về 0 không?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        reset_keys = self.list_model.reset_all_print_counts()
        for k in reset_keys:
            self._print_counts.pop(k, None)
        save_print_history(self._print_counts)
        self._refresh_print_bar()
        self._update_gallery_visibility()
        self.statusBar().showMessage(f"Đã reset trạng thái in của {len(reset_keys):,} file trong thư mục hiện tại.")

    def _show_card_context_menu(self, pos: QPoint):
        proxy_idx = self.list_view.indexAt(pos)
        if not proxy_idx.isValid():
            return
        rec = proxy_idx.data(ROLE_RECORD)
        if not rec:
            return
        path: Path = rec["path"]
        count = rec.get("print_count", 0)

        menu = QMenu(self)
        act_inc = menu.addAction(
            f"✓ Đã in thêm 1 lần (hiện tại: {count})" if count > 0 else "✓ Đánh dấu đã in (+1)"
        )
        act_inc.triggered.connect(lambda _=False, p=path, c=count: self._set_file_print_count(p, c + 1))

        act_dec = menu.addAction("− Giảm số lần in (-1)")
        act_dec.setEnabled(count > 0)
        act_dec.triggered.connect(lambda _=False, p=path, c=count: self._set_file_print_count(p, max(0, c - 1)))

        act_set = menu.addAction("Đặt số lần đã in...")
        act_set.triggered.connect(lambda _=False, p=path: self._prompt_print_count_for_path(p))

        act_reset = menu.addAction("↺ Reset trạng thái in (về 0)")
        act_reset.setEnabled(count > 0)
        act_reset.triggered.connect(lambda _=False, p=path: self._set_file_print_count(p, 0))

        menu.addSeparator()
        act_orca = menu.addAction("Mở bằng OrcaSlicer")
        act_orca.triggered.connect(lambda _=False, idx=proxy_idx: (self._load_selected_proxy_index(idx), self._send_to_orcaslicer()))

        act_exp = menu.addAction("Mở vị trí file trong Explorer")
        act_exp.triggered.connect(lambda _=False, idx=proxy_idx: (self._load_selected_proxy_index(idx), self._open_in_explorer()))

        act_copy = menu.addAction("Chép đường dẫn")
        act_copy.triggered.connect(lambda _=False, p=path: (QGuiApplication.clipboard().setText(str(p)), self.statusBar().showMessage(f"Đã sao chép đường dẫn: {p}")))

        printed_total = self.list_model.printed_file_count()
        if printed_total > 0:
            menu.addSeparator()
            act_reset_all = menu.addAction(f"↺ Reset tất cả trong thư mục này ({printed_total} file)...")
            act_reset_all.triggered.connect(self._reset_all_folder_print_counts)

        menu.exec(self.list_view.viewport().mapToGlobal(pos))

    # =========================================================================
    # SAVED LIBRARY BOOKMARKS
    # =========================================================================

    def _refresh_libraries_button(self):
        libs = load_saved_libraries()
        if libs:
            self.btn_libraries.setText(f"Thư viện ({len(libs)}) ▾")
        else:
            self.btn_libraries.setText("Thư viện ▾")

    def _save_current_library(self):
        raw = self.path_edit.text().strip().strip('"')
        initial_path = ""
        initial_name = ""
        if raw:
            p = Path(os.path.expandvars(raw)).expanduser()
            if p.exists() and p.is_dir():
                initial_path = str(p)
                initial_name = p.name
        if not initial_path:
            folder = QFileDialog.getExistingDirectory(self, "Chọn thư mục STL để lưu gợi nhớ")
            if not folder:
                return
            initial_path = folder
            initial_name = Path(folder).name

        dlg = SaveLibraryDialog(initial_path=initial_path, initial_name=initial_name, parent=self)
        if dlg.exec() == QDialog.Accepted:
            libs = load_saved_libraries()
            norm_new = os.path.normcase(os.path.normpath(dlg.result_path))
            updated = False
            for item in libs:
                if os.path.normcase(os.path.normpath(item["path"])) == norm_new:
                    item["name"] = dlg.result_name
                    item["path"] = dlg.result_path
                    updated = True
                    break
            if not updated:
                libs.append({"name": dlg.result_name, "path": dlg.result_path})
            save_saved_libraries(libs)
            self._refresh_libraries_button()
            self.statusBar().showMessage(f"Đã lưu thư viện gợi nhớ: {dlg.result_name} ({dlg.result_path})")

    def _open_saved_library(self, folder_path: str):
        p = Path(folder_path)
        if not p.exists() or not p.is_dir():
            QMessageBox.warning(
                self,
                "Thư mục không còn tồn tại",
                f"Không tìm thấy đường dẫn đã lưu:\n{folder_path}\n\nBạn có thể vào mục Quản lý để sửa hoặc xóa.",
            )
            return
        self.path_edit.setText(folder_path)
        self.load_folder()

    def _manage_saved_libraries(self):
        libs = load_saved_libraries()
        dlg = ManageLibrariesDialog(libs, parent=self)
        dlg.exec()
        self._refresh_libraries_button()
        if dlg.selected_open_path:
            self._open_saved_library(dlg.selected_open_path)

    def _show_libraries_menu(self):
        libs = load_saved_libraries()
        menu = QMenu(self)
        menu.setMinimumWidth(300)
        folder_ico = make_line_icon("folder", "#93c5fd")

        if libs:
            for item in libs:
                name = item["name"]
                path = item["path"]
                act = menu.addAction(folder_ico, name)
                act.setToolTip(path)
                act.triggered.connect(lambda _=False, p=path: self._open_saved_library(p))
        else:
            empty_act = menu.addAction("Chưa có thư mục gợi nhớ nào")
            empty_act.setEnabled(False)

        menu.addSeparator()
        act_save = menu.addAction(make_line_icon("bookmark", "#cbd5e1"), "Lưu đường dẫn hiện tại...")
        act_save.triggered.connect(self._save_current_library)

        act_manage = menu.addAction(make_line_icon("manage", "#cbd5e1"), "Quản lý / Tìm kiếm / Xóa...")
        act_manage.triggered.connect(self._manage_saved_libraries)

        pos = self.btn_libraries.mapToGlobal(QPoint(0, self.btn_libraries.height() + 4))
        menu.exec(pos)

    # =========================================================================
    # DIRECTORY SCANNING & PROGRESSIVE STREAMING
    # =========================================================================

    def browse_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Chọn thư mục chứa file STL")
        if folder:
            self.path_edit.setText(folder)
            self.load_folder()

    def cancel_loading(self):
        self._session_id += 1
        if self._scanner is not None:
            self._scanner.abort()
            self._scanner.wait(500)
            self._scanner = None
        self._thumb_pipeline.reset_session(self._session_id)
        self.progress.setVisible(False)
        self.btn_cancel.setVisible(False)
        self.statusBar().showMessage("Đã dừng quá trình tải theo yêu cầu.")
        self._refresh_counters()

    def load_folder(self):
        raw = self.path_edit.text().strip().strip('"')
        if not raw:
            self.browse_folder()
            return
        folder = Path(os.path.expandvars(raw)).expanduser()
        if not folder.exists() or not folder.is_dir():
            QMessageBox.warning(
                self, "Không tìm thấy thư mục",
                "Đường dẫn không tồn tại hoặc không phải là thư mục hợp lệ."
            )
            return

        # Cancel any previous session cleanly
        self._session_id += 1
        session = self._session_id
        if self._scanner is not None:
            self._scanner.abort()
            self._scanner.wait(400)
            self._scanner = None

        self._thumb_pipeline.reset_session(session)
        self.list_model.clear_all()
        self._mesh_cache.clear()
        self._current_path = None
        self._total_discovered = 0
        self._total_rendered = 0
        self._error_files.clear()
        self._scan_done = False

        self.viewport.set_mesh(None)
        self.model_title.setText("Chưa chọn mô hình")
        self.model_subpath.setText("Chọn một thẻ bên trái để xoay và kiểm tra chi tiết 3D")
        self.chip_dims.set_value("—")
        self.chip_tris.set_value("—")
        self.chip_size.set_value("—")
        self.btn_orca.setEnabled(False)
        self.btn_open_dir.setEnabled(False)
        self.btn_copy_path.setEnabled(False)
        self.btn_save_png.setEnabled(False)
        self._refresh_print_bar()

        self.empty_gallery_lbl.setText("Đang quét thư mục cực nhanh...")
        self.empty_gallery_lbl.setVisible(True)
        self.list_view.setVisible(False)

        self.count_label.setText("Đang quét...")
        self.progress.setRange(0, 0)  # Indeterminate pulse until scan completes
        self.progress.setVisible(True)
        self.btn_cancel.setVisible(True)
        self.statusBar().showMessage(f"Đang quét file STL trong: {folder}")

        self._scanner = DirectoryScannerThread(folder, self.recursive_check.isChecked(), session, self)
        self._scanner.batch_found.connect(self._on_scan_batch)
        self._scanner.scan_finished.connect(self._on_scan_finished)
        self._scanner.start()

    def _on_scan_batch(self, session: int, items: list):
        if session != self._session_id:
            return
        jobs = self.list_model.append_batch(items, self._print_counts)
        self._total_discovered += len(items)
        self._update_gallery_visibility()
        self._thumb_pipeline.enqueue_jobs(session, jobs)
        self._schedule_visible_priority()
        self._refresh_counters()

    def _on_scan_finished(self, session: int, total: int):
        if session != self._session_id:
            return
        self._scan_done = True
        if total == 0:
            self.progress.setVisible(False)
            self.btn_cancel.setVisible(False)
            self.empty_gallery_lbl.setText("Không tìm thấy file .STL nào trong thư mục này.")
            self.empty_gallery_lbl.setVisible(True)
            self.list_view.setVisible(False)
            self.count_label.setText("0 mô hình")
            self.statusBar().showMessage("Không tìm thấy file STL hợp lệ.")
        else:
            self.progress.setRange(0, total)
            self.progress.setValue(min(self._total_rendered, total))
            self._schedule_visible_priority()
            self._refresh_counters()
            if self._total_rendered >= total:
                self._on_pipeline_idle(session)

    def _on_thumbnails_ready(self, session: int, updates: list):
        if session != self._session_id:
            return
        self.list_model.apply_thumbnails(updates)
        self._total_rendered += len(updates)
        for row, _, _, _, err in updates:
            if err and 0 <= row < len(self.list_model.records):
                rec = self.list_model.records[row]
                self._error_files.append(f"{rec['name']}: {err}")
            # If user already clicked this model before its metadata finished, refresh inspector chips
            if not err and 0 <= row < len(self.list_model.records):
                rec = self.list_model.records[row]
                if self._current_path == rec["path"]:
                    sx, sy, sz = rec["size_mm"]
                    self.chip_dims.set_value(f"{sx:.2f} × {sy:.2f} × {sz:.2f} mm")
                    self.chip_tris.set_value(f"{rec['triangles']:,}")

        if self._scan_done and self._total_discovered > 0:
            self.progress.setRange(0, self._total_discovered)
            self.progress.setValue(min(self._total_rendered, self._total_discovered))
        self._refresh_counters()

    def _on_pipeline_idle(self, session: int):
        if session != self._session_id or not self._scan_done:
            return
        self.progress.setVisible(False)
        self.btn_cancel.setVisible(False)
        err_note = f"  •  Bỏ qua {len(self._error_files)} file lỗi" if self._error_files else ""
        self.statusBar().showMessage(
            f"Hoàn tất: Đã sẵn sàng {self._total_discovered - len(self._error_files):,} mô hình STL{err_note}"
        )
        self._refresh_counters()

    def _refresh_counters(self):
        vis = self.proxy_model.rowCount()
        tot = self._total_discovered
        if tot == 0:
            return
        printed = self.list_model.printed_file_count()
        printed_suffix = f"  •  Đã in: {printed:,}" if printed > 0 else ""
        is_filtered = bool(self.search_edit.text().strip()) or (
            self.proxy_model._print_filter != GalleryFilterProxyModel.FILTER_ALL
        )
        if is_filtered:
            self.count_label.setText(f"{vis:,} / {tot:,} mô hình{printed_suffix}")
        elif not self._scan_done or self._total_rendered < tot:
            self.count_label.setText(f"{self._total_rendered:,} / {tot:,} đã dựng{printed_suffix}")
        else:
            self.count_label.setText(f"{tot:,} mô hình{printed_suffix}")

    def _update_gallery_visibility(self):
        has_visible = self.proxy_model.rowCount() > 0
        self.list_view.setVisible(has_visible)
        if not has_visible:
            if self._total_discovered > 0:
                if self.proxy_model._print_filter == GalleryFilterProxyModel.FILTER_PRINTED:
                    self.empty_gallery_lbl.setText("Chưa có mô hình nào được đánh dấu Đã in.")
                elif self.proxy_model._print_filter == GalleryFilterProxyModel.FILTER_UNPRINTED:
                    self.empty_gallery_lbl.setText("Tất cả mô hình phù hợp đều đã được đánh dấu Đã in!")
                else:
                    self.empty_gallery_lbl.setText("Không có mô hình nào khớp với từ khóa tìm kiếm.")
            self.empty_gallery_lbl.setVisible(True)
        else:
            self.empty_gallery_lbl.setVisible(False)
        self._refresh_counters()

    def _schedule_visible_priority(self):
        if not self._vis_timer.isActive():
            self._vis_timer.start()

    def _push_visible_priority(self):
        if not self.list_view.isVisible() or self.proxy_model.rowCount() == 0:
            return
        vp_rect = self.list_view.viewport().rect()
        top_idx = self.list_view.indexAt(QPoint(16, 16))
        start_row = top_idx.row() if top_idx.isValid() else 0
        visible_source_rows = []
        max_probe = min(self.proxy_model.rowCount(), start_row + 48)
        for r in range(max(0, start_row - 4), max_probe):
            p_idx = self.proxy_model.index(r, 0)
            rect = self.list_view.visualRect(p_idx)
            if rect.intersects(vp_rect):
                src_row = p_idx.data(ROLE_ROW)
                if src_row is not None:
                    rec = self.list_model.records[src_row]
                    if rec["status"] == "pending":
                        visible_source_rows.append(src_row)
        if visible_source_rows:
            self._thumb_pipeline.set_visible_priority(visible_source_rows)

    # =========================================================================
    # MODEL SELECTION & ON-DEMAND 3D LOADING (WITH LRU CACHE)
    # =========================================================================

    def _on_card_clicked(self, proxy_index: QModelIndex):
        if proxy_index.isValid():
            self._load_selected_proxy_index(proxy_index)

    def _on_selection_changed(self, current: QModelIndex, _previous: QModelIndex):
        if current.isValid():
            self._load_selected_proxy_index(current)

    def _load_selected_proxy_index(self, proxy_index: QModelIndex):
        rec = proxy_index.data(ROLE_RECORD)
        if not rec:
            return
        path: Path = rec["path"]
        if path == self._current_path:
            return

        self._current_path = path
        self.model_title.setText(rec["name"])
        sub = rec["rel_dir"] if rec["rel_dir"] else str(path.parent)
        self.model_subpath.setText(sub)
        self.model_subpath.setToolTip(str(path))
        self.chip_size.set_value(format_file_size(rec["file_size"]))
        self.btn_orca.setEnabled(True)
        self.btn_open_dir.setEnabled(True)
        self.btn_copy_path.setEnabled(True)
        self._refresh_print_bar()

        cache_key = f"{path}|{rec['file_size']}|{rec['mtime_ns']}"
        cached_mesh = self._mesh_cache.get(cache_key)
        if cached_mesh is not None:
            self._display_prepared_mesh(cached_mesh, path)
            return

        self.statusBar().showMessage(f"Đang nạp mô hình 3D độ chi tiết cao: {path.name}...")
        QApplication.setOverrideCursor(Qt.BusyCursor)
        try:
            tris = load_stl_fast(path)
            keep_fb = not self.viewport.gl_supported
            prep = PreparedMesh(tris, smooth=True, keep_fallback=keep_fb)
            self._mesh_cache.put(cache_key, prep)
            self._display_prepared_mesh(prep, path)
        except Exception as exc:
            self.viewport.set_mesh(None)
            self.chip_dims.set_value("Lỗi đọc file")
            self.chip_tris.set_value("—")
            self.btn_save_png.setEnabled(False)
            self.statusBar().showMessage(f"Không thể đọc file {path.name}: {exc}")
        finally:
            QApplication.restoreOverrideCursor()

    def _display_prepared_mesh(self, prep: PreparedMesh, path: Path):
        self.viewport.set_mesh(prep, reset_camera=True)
        sx, sy, sz = prep.size_mm
        self.chip_dims.set_value(f"{sx:.2f} × {sy:.2f} × {sz:.2f} mm")
        self.chip_tris.set_value(f"{prep.triangles:,}")
        self.btn_save_png.setEnabled(True)
        self.statusBar().showMessage(
            f"Đang xem: {path.name}  •  {prep.triangles:,} mặt tam giác  •  "
            f"{sx:.2f} × {sy:.2f} × {sz:.2f} mm"
        )

    # =========================================================================
    # QUICK ACTIONS (EXPLORER, CLIPBOARD, 2K SCREENSHOT)
    # =========================================================================

    def _configure_orcaslicer_path(self) -> Path | None:
        current = find_orcaslicer_exe()
        start_dir = str(current.parent) if current else os.environ.get("ProgramFiles", "")
        exe_str, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn file thực thi OrcaSlicer (orca-slicer.exe)",
            start_dir,
            "Executable (*.exe);;All Files (*)" if sys.platform.startswith("win") else "All Files (*)",
        )
        if not exe_str:
            return None
        exe_path = Path(exe_str)
        if exe_path.is_file():
            cfg = load_app_settings()
            cfg["orcaslicer_path"] = str(exe_path)
            save_app_settings(cfg)
            self.statusBar().showMessage(f"Đã lưu đường dẫn OrcaSlicer: {exe_path}")
            return exe_path
        return None

    def _send_to_orcaslicer(self):
        if not (self._current_path and self._current_path.exists()):
            return
        exe_path = find_orcaslicer_exe()
        if exe_path is None:
            reply = QMessageBox.question(
                self,
                "Chưa tìm thấy OrcaSlicer",
                "Không tự động tìm thấy OrcaSlicer trên máy.\nBạn có muốn chọn thủ công file orca-slicer.exe không?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if reply == QMessageBox.Yes:
                exe_path = self._configure_orcaslicer_path()
            if exe_path is None:
                return

        target_stl = os.path.normpath(str(self._current_path.resolve()))
        try:
            subprocess.Popen([str(exe_path), target_stl])
            self.statusBar().showMessage(f"Đã đẩy sang OrcaSlicer: {self._current_path.name}")
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Không thể mở OrcaSlicer",
                f"Lỗi khi khởi chạy OrcaSlicer:\n{exc}\n\nĐường dẫn hiện tại: {exe_path}",
            )

    def _open_in_explorer(self):
        if not (self._current_path and self._current_path.exists()):
            return
        target = os.path.normpath(str(self._current_path.resolve()))
        if sys.platform.startswith("win"):
            opened = False
            try:
                import ctypes
                ole32 = ctypes.windll.ole32
                shell32 = ctypes.windll.shell32
                ole32.CoInitialize.argtypes = [ctypes.c_void_p]
                ole32.CoInitialize.restype = ctypes.c_long
                shell32.ILCreateFromPathW.argtypes = [ctypes.c_wchar_p]
                shell32.ILCreateFromPathW.restype = ctypes.c_void_p
                shell32.SHOpenFolderAndSelectItems.argtypes = [
                    ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_ulong
                ]
                shell32.SHOpenFolderAndSelectItems.restype = ctypes.c_long
                shell32.ILFree.argtypes = [ctypes.c_void_p]
                shell32.ILFree.restype = None

                ole32.CoInitialize(None)
                pidl = shell32.ILCreateFromPathW(target)
                if pidl:
                    try:
                        hr = shell32.SHOpenFolderAndSelectItems(pidl, 0, None, 0)
                        opened = (hr == 0)
                    finally:
                        shell32.ILFree(pidl)
            except Exception:
                opened = False
            if not opened:
                subprocess.Popen(f'explorer.exe /select,"{target}"')
        else:
            from PySide6.QtGui import QDesktopServices
            from PySide6.QtCore import QUrl
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._current_path.parent)))

    def _copy_current_path(self):
        if self._current_path:
            QGuiApplication.clipboard().setText(str(self._current_path))
            self.statusBar().showMessage(f"Đã sao chép đường dẫn: {self._current_path}")

    def _export_png_dialog(self):
        if not self._current_path or self.viewport.current_mesh is None:
            return
        default_name = self._current_path.with_suffix(".png").name
        save_path, _ = QFileDialog.getSaveFileName(
            self, "Lưu ảnh chụp 3D chất lượng cao (1920×1440)", default_name, "PNG Image (*.png)"
        )
        if save_path:
            ok = self.viewport.export_high_res_png(Path(save_path), 1920, 1440)
            if ok:
                self.statusBar().showMessage(f"Đã lưu ảnh 3D 2K tại: {save_path}")
            else:
                QMessageBox.warning(self, "Lỗi xuất ảnh", "Không thể xuất ảnh PNG.")

    def showEvent(self, event):
        super().showEvent(event)
        apply_windows_dark_titlebar(int(self.winId()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._schedule_visible_priority()

    def closeEvent(self, event):
        self._session_id += 1
        if self._scanner is not None:
            self._scanner.abort()
            self._scanner.wait(800)
        self._thumb_pipeline.stop_pipeline()
        event.accept()


def main():
    # Request OpenGL 3.3 Core Profile globally before QApplication initialization
    gl_fmt = QSurfaceFormat()
    gl_fmt.setVersion(3, 3)
    gl_fmt.setProfile(QSurfaceFormat.CoreProfile)
    gl_fmt.setDepthBufferSize(24)
    gl_fmt.setStencilBufferSize(8)
    gl_fmt.setSwapBehavior(QSurfaceFormat.DoubleBuffer)
    QSurfaceFormat.setDefaultFormat(gl_fmt)

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app_icon = create_app_icon()
    app.setWindowIcon(app_icon)
    window = STLGallery(gl_fmt)
    window.setWindowIcon(app_icon)
    window.showMaximized()
    apply_windows_dark_titlebar(int(window.winId()))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
