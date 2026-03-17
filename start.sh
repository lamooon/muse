#!/bin/bash
echo "Starting Muse..."
docker compose up --build -d
echo "Waiting for frontend to be ready..."
until curl -s http://localhost:3000 > /dev/null 2>&1; do sleep 1; done
open http://localhost:3000
echo "Muse is running at http://localhost:3000"
echo "To stop: docker compose down"
