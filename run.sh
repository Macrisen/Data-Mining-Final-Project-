#!/bin/sh
set -eu
PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
JAR="$PROJECT_DIR/target/heart-disease-mining-1.0.0.jar"
if [ ! -f "$JAR" ]; then
  echo 'Build first: ./mvnw clean package' >&2
  exit 1
fi
exec java -jar "$JAR" "$@"
