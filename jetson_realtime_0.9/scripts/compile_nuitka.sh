#!/usr/bin/env bash
# 将 capture / pipeline 编成 Nuitka 包 .so。cwd 必须在项目根之外。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${NUITKA_OUT:-$ROOT/build/nuitka}"
PY="${PYTHON:-python3}"
NUITKA_CWD="${NUITKA_CWD:-/tmp}"
JOBS="${NUITKA_JOBS:-$(nproc 2>/dev/null || echo 2)}"

echo "源: $ROOT"
echo "输出: $OUT"
echo "Nuitka cwd: $NUITKA_CWD"

if ! (cd "$NUITKA_CWD" && env -u PYTHONPATH "$PY" -m nuitka --version >/dev/null 2>&1); then
  echo "ERROR: 干净环境下 python3 -m nuitka 不可用" >&2
  exit 1
fi

NUITKA_VER="$(cd "$NUITKA_CWD" && env -u PYTHONPATH "$PY" -m nuitka --version 2>/dev/null | head -1 || echo unknown)"
echo "Nuitka: $NUITKA_VER"

if [[ "${NUITKA_REBUILD:-0}" == "1" ]]; then
  rm -rf "$OUT"
fi

MARKER="$OUT/.compile_ok"
if [[ -f "$MARKER" && "${NUITKA_REBUILD:-0}" != "1" ]]; then
  echo "复用已有编译产物: $OUT（强制重编: NUITKA_REBUILD=1）"
  exit 0
fi

rm -rf "$OUT"
mkdir -p "$OUT" "$NUITKA_CWD"

compile_package() {
  local pkg_dir="$1"
  local pkg_name="$2"
  shift 2
  local extra=("$@")
  local tmp_out
  tmp_out="$(mktemp -d "$NUITKA_CWD/jr_nuitka_${pkg_name}.XXXXXX")"
  echo "=== 编译包 $pkg_name ==="
  if ! (
    cd "$NUITKA_CWD"
    PYTHONPATH="$ROOT" "$PY" -m nuitka \
      --mode=package \
      --include-package="$pkg_name" \
      --no-pyi-file \
      --assume-yes-for-downloads \
      --output-dir="$tmp_out" \
      --remove-output \
      --jobs="$JOBS" \
      "${extra[@]}" \
      "$pkg_dir"
  ); then
    echo "ERROR: 编译失败 $pkg_name" >&2
    rm -rf "$tmp_out"
    exit 1
  fi
  local so
  so="$(find "$tmp_out" -maxdepth 1 -name "${pkg_name}.cpython-*.so" -print -quit)"
  if [[ -z "$so" ]]; then
    echo "ERROR: 缺少 ${pkg_name}.cpython-*.so" >&2
    find "$tmp_out" | head -40 >&2
    rm -rf "$tmp_out"
    exit 1
  fi
  cp -a "$so" "$OUT/"
  rm -rf "$tmp_out"
  echo "=== 完成 $pkg_name ==="
}

compile_package "$ROOT/capture" "capture"
compile_package "$ROOT/pipeline" "pipeline" \
  --nofollow-import-to=capture \
  --nofollow-import-to=capture.repo

echo "=== 编译产物 ==="
find "$OUT" -name '*.so' | sort
SO_COUNT="$(find "$OUT" -name '*.so' | wc -l)"
echo "so_count=$SO_COUNT"
if [[ "$SO_COUNT" -lt 2 ]]; then
  echo "ERROR: 编译产物过少" >&2
  exit 1
fi

STAGE="$(mktemp -d "$NUITKA_CWD/jr_nuitka_stage.XXXXXX")"
cleanup_stage() { rm -rf "$STAGE"; }
trap cleanup_stage EXIT
mkdir -p "$STAGE/build" "$STAGE/models" "$STAGE/calib"
cp -a "$OUT"/capture.cpython-*.so "$OUT"/pipeline.cpython-*.so "$STAGE/"
cp -a "$ROOT"/build/lib*.so "$STAGE/build/"
# staging 只做 import，不加载引擎
touch "$STAGE/models/.keep" "$STAGE/calib/.keep"

echo "=== staging import 校验 ==="
if ! (
  cd "$NUITKA_CWD"
  env -u PYTHONPATH PYTHONPATH="$STAGE" "$PY" -c "from capture.flow import CaptureFlow; from pipeline.flow import FullFlow, DEFAULT_ENGINE; print('import_ok', CaptureFlow, FullFlow, DEFAULT_ENGINE.name)"
); then
  echo "ERROR: staging import 失败" >&2
  exit 1
fi

cat > "$MARKER" <<EOF
compiled_at=$(date -Iseconds)
nuitka=$NUITKA_VER
so_count=$SO_COUNT
EOF

trap - EXIT
cleanup_stage
echo "完成: $OUT"
cat "$MARKER"
