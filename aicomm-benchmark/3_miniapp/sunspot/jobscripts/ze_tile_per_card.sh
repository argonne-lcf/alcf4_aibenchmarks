#!/bin/bash
# One tile from each distinct physical PVC card, not adjacent tiles of one card.
set -euo pipefail
export ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE
export ZE_AFFINITY_MASK="${PALS_LOCAL_RANKID:?PALS local rank required}.0"
exec "$@"
