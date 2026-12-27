#!/bin/sh
set -eu
mkdir -p prof
exec hipprof -d ./prof --hip-trace "$@"
