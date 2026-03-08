#!/bin/bash

echo "Running IPO Listing Prediction Grader..."

cd /workdir

python -m pytest /tests/test_state.py -v -s --tb=short 2>&1
TEST_EXIT=$?

if [ $TEST_EXIT -eq 0 ]; then
    # Use actual accuracy as reward (written by test_state.py)
    if [ -f /logs/verifier/accuracy.txt ]; then
        cp /logs/verifier/accuracy.txt /logs/verifier/reward.txt
    else
        echo "1.0" > /logs/verifier/reward.txt
    fi
    echo "ALL TESTS PASSED"
else
    echo "0.0" > /logs/verifier/reward.txt
    echo "TESTS FAILED"
fi

exit $TEST_EXIT
