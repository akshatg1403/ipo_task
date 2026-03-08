#!/bin/bash

mkdir -p /logs/verifier

apt-get update
apt-get install -y curl

curl -LsSf https://astral.sh/uv/0.9.7/install.sh | sh

source $HOME/.local/bin/env

echo "Running tests..."
echo "Working directory: $(pwd)"
echo "Contents of /workdir:"
ls -la /workdir/
echo ""

if [ -f /workdir/solution.py ]; then
    echo "Found solution file: /workdir/solution.py"
    echo "Solution contents:"
    cat /workdir/solution.py
    echo ""
else
    echo "WARNING: Solution file /workdir/solution.py not found!"
fi

uvx \
  --with pytest==8.4.1 \
  --with pytest-json-ctrf==0.3.5 \
  --with pandas \
  --with numpy \
  --with scipy \
  pytest --ctrf /logs/verifier/ctrf.json /tests/test_state.py -rA -v

TEST_EXIT_CODE=$?

echo ""
echo "Test exit code: $TEST_EXIT_CODE"

if [ $TEST_EXIT_CODE -eq 0 ]; then
  echo "All tests PASSED!"
  echo 1 > /logs/verifier/reward.txt
else
  echo "Some tests FAILED."
  echo 0 > /logs/verifier/reward.txt
fi

echo "Reward written to /logs/verifier/reward.txt: $(cat /logs/verifier/reward.txt)"
