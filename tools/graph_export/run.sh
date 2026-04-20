set -euo pipefail

INPUT="${1:-configs/base_graph.dot}"
OUTPUT="${2:-outputs/graph.json}"
SEED="${3:-42}"

echo "[graph_export] input=$INPUT output=$OUTPUT seed=$SEED"
python tools/graph_export/enrich.py --input "$INPUT" --output "$OUTPUT" --seed "$SEED"
echo "[graph_export] Done: $OUTPUT"
