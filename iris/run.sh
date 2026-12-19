#!/usr/bin/env bash
# Run the iris recognition project.
#
#   ./run.sh [database_folder]      (default: ../MMU-Iris-Database)
#
# 1. creates the conda environment (first time only) and activates it
# 2. compares four example pairs (main.py): same image, same eye,
#    same person other eye, different persons
# 3. evaluates the whole database (evaluate.py)
# Results are written to output/.
set -e
cd "$(dirname "$0")"
DB="${1:-./MMU-Iris-Database}"
ENV=iris-recognition

if [ ! -d "$DB" ]; then
    echo "Database not found: $DB (usage: ./run.sh <database_folder>)"
    exit 1
fi

# Conda environment
eval "$(conda shell.bash hook)"
conda env list | grep -q "^$ENV " || conda env create -f environment.yml
conda activate "$ENV"

echo "=== Same image (person 1, left eye, image 1 against itself) ==="
python main.py "$DB/1/left/aeval1.bmp" "$DB/1/left/aeval1.bmp" --out output/same_image

echo
echo "=== Same eye (person 1, left eye, images 1 and 2) ==="
python main.py "$DB/1/left/aeval1.bmp" "$DB/1/left/aeval2.bmp" --out output/same_eye

echo
echo "=== Same person, other eye (person 1 left eye vs person 1 right eye) ==="
python main.py "$DB/1/left/aeval1.bmp" "$DB/1/right/aevar1.bmp" --out output/other_eye

echo
echo "=== Different persons (person 1 left eye vs person 6 left eye) ==="
python main.py "$DB/1/left/aeval1.bmp" "$DB/6/left/christinel1.bmp" --out output/different

echo
echo "=== Evaluation on the whole database ==="
python evaluate.py "$DB" --out output --overlays
