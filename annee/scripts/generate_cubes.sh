#!/bin/bash
# Recursively process directories containing ORCA .gbw.zstd0 files
# Usage: ./process_orca_interactive.sh /path/to/top/level/directory

set -euo pipefail

# --- CONFIGURATION ---
TOP_DIR="${1:-.}"          # Root directory (default current)
ORCA_PLOT_CMD="orca_plot"  # Command for orca_plot (must be in PATH)
GRID_SIZE="80"             # Grid size for cube file (e.g., 80)
DELETE_UNWANTED=true      # Set to false if you don’t want to delete other files

echo "TOP_DIR is: $TOP_DIR"

# --- MAIN LOOP ---
find "$TOP_DIR" -type f -name "*orca.gbw.zstd0" | while read -r COMPRESSED_FILE; do
    DIR="$(dirname "$COMPRESSED_FILE")"
    BASENAME="$(basename "$COMPRESSED_FILE" .zstd0)"
    GBW_FILE="$DIR/$BASENAME"
    CUBE_FILE="$DIR/orca.cube"

    echo "----------------------------------------------------"
    echo "Processing directory: $DIR"

    # Step 1: Decompress
    echo " Decompressing $COMPRESSED_FILE → $GBW_FILE"
    zstd -d --force "$COMPRESSED_FILE" -o "$GBW_FILE"

    # Step 2: Optionally delete unwanted files
    if [ "$DELETE_UNWANTED" = true ]; then
        echo " Removing unwanted files..."
        find "$DIR" -maxdepth 1 -type f ! -name "$(basename "$GBW_FILE")" -delete
    fi

    # Step 3: Run orca_plot interactively (simulate user input)
    echo " Running orca_plot on $GBW_FILE to produce $CUBE_FILE"
    # Feed interactive responses:
    # 1. plot type
    # 2. grid size
    # 3. cube filename
    "$ORCA_PLOT_CMD" "$GBW_FILE" -i <<EOF
4
$GRID_SIZE
11
12
EOF

    echo " Finished processing: $DIR"
done

echo "✅ All done!"

