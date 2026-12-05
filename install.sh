#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR="${VENV_DIR:-.venv}"
INSTALL_DEV=true
INSTALL_ESP32=false
RUN_TESTS=false

usage() {
    cat <<EOF
Usage: ./install.sh [OPTIONS]

Set up a Python virtual environment and install Daisy with its dependencies.

Options:
  --no-dev    Install runtime dependencies only (skip pytest)
  --esp32     Also install PlatformIO CLI for building/flashing ESP32-CAM firmware
  --test      Run the pytest suite after installation
  -h, --help  Show this help message
EOF
}

for arg in "$@"; do
    case "$arg" in
        --no-dev)
            INSTALL_DEV=false
            ;;
        --esp32|--pio)
            INSTALL_ESP32=true
            ;;
        --test)
            RUN_TESTS=true
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if ! command -v python3 >/dev/null 2>&1; then
    echo "Error: python3 is required but was not found in PATH." >&2
    exit 1
fi

if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)'; then
    echo "Error: Python 3.9+ is required (found $(python3 --version))." >&2
    exit 1
fi

if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment in $VENV_DIR..."
    python3 -m venv "$VENV_DIR"
else
    echo "Using existing virtual environment in $VENV_DIR..."
fi

PYTHON="$VENV_DIR/bin/python"

if ! "$PYTHON" -m pip --version >/dev/null 2>&1; then
    echo "Bootstrapping pip in $VENV_DIR..."
    "$PYTHON" -m ensurepip --upgrade
fi

echo "Upgrading pip..."
"$PYTHON" -m pip install --upgrade pip

if [ "$INSTALL_DEV" = true ]; then
    echo "Installing Daisy with dev dependencies..."
    "$PYTHON" -m pip install -e ".[dev]"
else
    echo "Installing Daisy..."
    "$PYTHON" -m pip install -e .
fi

if [ "$INSTALL_ESP32" = true ]; then
    echo "Installing PlatformIO CLI..."
    "$PYTHON" -m pip install platformio
fi

if [ "$RUN_TESTS" = true ]; then
    if [ "$INSTALL_DEV" = false ]; then
        echo "Warning: --test requested with --no-dev; skipping pytest." >&2
    else
        echo "Running test suite..."
        "$VENV_DIR/bin/pytest" -v
    fi
fi

echo ""
echo "Setup complete! Activate the environment with:"
echo "  source $VENV_DIR/bin/activate"
echo ""
echo "Then run Daisy with:"
echo "  daisy"
